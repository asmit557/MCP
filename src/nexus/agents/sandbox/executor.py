"""High-level code execution API.

Owns per-session workdirs and exposes a small task-oriented surface:

* :meth:`CodeExecutor.create_session` — allocate a fresh workdir under
  the sandbox root and return a :class:`SessionInfo` handle.
* :meth:`CodeExecutor.write_file` / :meth:`read_file` — put inputs in
  and pull outputs back.
* :meth:`CodeExecutor.install_packages` — pip install into a
  workdir-local prefix; subsequent executions pick it up on PYTHONPATH.
* :meth:`CodeExecutor.execute` — write a script into the workdir and
  run it with the current backend, returning an :class:`ExecResult`.
* :meth:`CodeExecutor.destroy_session` — nuke the workdir.

Sessions are kept in memory.  If the process restarts, workdirs on disk
are orphaned (harmless; user can rm the root manually).  Persistent
session tracking lands in M4+.
"""

from __future__ import annotations

import asyncio
import shutil
import sys
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

import structlog

from nexus.agents.sandbox.backends import (
    RunOutcome,
    SandboxBackend,
    SandboxBackendError,
    build_default_backend,
)
from nexus.observability.tracing import utcnow

_log = structlog.get_logger(__name__)


class Language(str, Enum):
    """Supported script languages."""

    PYTHON = "python"
    SHELL = "shell"

    @classmethod
    def from_str(cls, value: str) -> "Language":
        v = value.lower()
        if v in ("python", "py", "python3"):
            return cls.PYTHON
        if v in ("shell", "sh", "bash"):
            return cls.SHELL
        raise SandboxError(f"unsupported language {value!r}")


class SandboxError(Exception):
    """Raised on session / execution / backend failures."""


@dataclass(frozen=True, slots=True)
class SessionInfo:
    id: str
    name: str
    workdir: str
    backend: str
    created_at: datetime
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ExecResult:
    session_id: str
    language: str
    stdout: str
    stderr: str
    exit_code: int
    timed_out: bool
    duration_ms: int
    workdir: str


class CodeExecutor:
    """Session-scoped sandbox around a :class:`SandboxBackend`."""

    def __init__(
        self,
        backend: SandboxBackend | None = None,
        *,
        root_dir: Path | str | None = None,
        default_timeout_s: float = 30.0,
        max_output_bytes: int = 5 * 1024 * 1024,
    ) -> None:
        self._backend = backend or build_default_backend()
        self._root = (
            Path(root_dir).expanduser()
            if root_dir is not None
            else Path.home() / ".nexus" / "sandboxes"
        )
        self._root.mkdir(parents=True, exist_ok=True)
        self._sessions: dict[str, SessionInfo] = {}
        self._exec_lock = asyncio.Lock()
        self._default_timeout = default_timeout_s
        self._max_output_bytes = max_output_bytes

    # ------------------------------------------------------------------
    # Session lifecycle
    # ------------------------------------------------------------------

    def create_session(
        self,
        name: str | None = None,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> SessionInfo:
        """Allocate a fresh workdir + return the session handle."""
        session_id = uuid.uuid4().hex[:12]
        session_name = name or f"session-{session_id}"
        workdir = self._root / session_id
        workdir.mkdir(parents=True, exist_ok=True)
        info = SessionInfo(
            id=session_id,
            name=session_name,
            workdir=str(workdir),
            backend=self._backend.name,
            created_at=utcnow(),
            metadata=metadata or {},
        )
        self._sessions[session_id] = info
        _log.info(
            "sandbox.session_created",
            id=session_id,
            name=session_name,
            backend=self._backend.name,
        )
        return info

    def destroy_session(self, session_id: str) -> bool:
        """Remove the workdir and forget the session.  Idempotent."""
        info = self._sessions.pop(session_id, None)
        if info is None:
            return False
        try:
            shutil.rmtree(info.workdir, ignore_errors=True)
        except Exception as exc:  # noqa: BLE001
            _log.warning(
                "sandbox.destroy_failed", id=session_id, error=str(exc)[:200]
            )
        _log.info("sandbox.session_destroyed", id=session_id)
        return True

    def list_sessions(self) -> list[SessionInfo]:
        return list(self._sessions.values())

    def get_session(self, session_id: str) -> SessionInfo:
        info = self._sessions.get(session_id)
        if info is None:
            raise SandboxError(f"unknown session {session_id!r}")
        return info

    # ------------------------------------------------------------------
    # Files
    # ------------------------------------------------------------------

    def write_file(
        self,
        session_id: str,
        relative_path: str,
        content: str | bytes,
    ) -> str:
        """Write a file into the session workdir.  Returns the absolute path."""
        info = self.get_session(session_id)
        target = _resolve_safe(info.workdir, relative_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, str):
            target.write_text(content, encoding="utf-8")
        else:
            target.write_bytes(content)
        return str(target)

    def read_file(
        self, session_id: str, relative_path: str, *, as_bytes: bool = False
    ) -> str | bytes:
        info = self.get_session(session_id)
        target = _resolve_safe(info.workdir, relative_path)
        if not target.exists():
            raise SandboxError(f"no such file in session: {relative_path!r}")
        return target.read_bytes() if as_bytes else target.read_text(
            encoding="utf-8", errors="replace"
        )

    def list_files(self, session_id: str) -> list[str]:
        """Enumerate files under the workdir (relative paths, sorted)."""
        info = self.get_session(session_id)
        root = Path(info.workdir)
        out: list[str] = []
        for p in root.rglob("*"):
            if p.is_file():
                out.append(str(p.relative_to(root)).replace("\\", "/"))
        out.sort()
        return out

    # ------------------------------------------------------------------
    # Package install
    # ------------------------------------------------------------------

    async def install_packages(
        self,
        session_id: str,
        packages: list[str],
        *,
        timeout_s: float = 180.0,
    ) -> ExecResult:
        """pip install into ``<workdir>/.pip``.  Later executes pick it up."""
        if not packages:
            raise SandboxError("no packages requested")
        info = self.get_session(session_id)
        async with self._exec_lock:
            try:
                outcome = await asyncio.to_thread(
                    self._backend.install_packages,
                    Path(info.workdir),
                    packages,
                    timeout_s=timeout_s,
                )
            except SandboxBackendError as exc:
                raise SandboxError(str(exc)) from exc
        return _to_result(info, "pip", outcome)

    # ------------------------------------------------------------------
    # Execute
    # ------------------------------------------------------------------

    async def execute(
        self,
        session_id: str,
        code: str,
        *,
        language: Language | str = Language.PYTHON,
        timeout_s: float | None = None,
        stdin: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        """Write ``code`` to a script file and run it.

        Python: script is ``main.py`` in the workdir; ``PYTHONPATH``
        includes ``.pip`` so packages installed via
        :meth:`install_packages` are importable.
        Shell: script is ``main.sh`` (POSIX) or ``main.ps1`` (Windows).
        """
        info = self.get_session(session_id)
        lang = Language.from_str(language) if isinstance(language, str) else language
        timeout = timeout_s or self._default_timeout

        workdir = Path(info.workdir)
        script_name, argv, extra_env = _prepare_script(workdir, lang, code)
        merged_env = {**(env or {}), **extra_env}

        async with self._exec_lock:
            try:
                outcome = await asyncio.to_thread(
                    self._backend.run_session,
                    workdir,
                    argv,
                    timeout_s=timeout,
                    env=merged_env,
                    stdin=stdin,
                    max_output_bytes=self._max_output_bytes,
                )
            except SandboxBackendError as exc:
                raise SandboxError(str(exc)) from exc

        _log.info(
            "sandbox.executed",
            session=session_id,
            language=lang.value,
            exit_code=outcome.exit_code,
            timed_out=outcome.timed_out,
            duration_ms=outcome.duration_ms,
        )
        return _to_result(info, lang.value, outcome)

    def close(self) -> None:
        """Destroy every active session's workdir.  Non-destructive on disk root."""
        for sid in list(self._sessions):
            self.destroy_session(sid)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _resolve_safe(workdir: str, relative_path: str) -> Path:
    """Reject traversal — ``../etc/passwd`` etc.  Returns absolute path."""
    root = Path(workdir).resolve()
    candidate = (root / relative_path).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise SandboxError(
            f"path {relative_path!r} escapes the session workdir"
        ) from exc
    return candidate


def _prepare_script(
    workdir: Path, language: Language, code: str
) -> tuple[str, list[str], dict[str, str]]:
    """Write the script into ``workdir`` and return (name, argv, env)."""
    if language is Language.PYTHON:
        script = workdir / "main.py"
        script.write_text(code, encoding="utf-8")
        # Prefer the current interpreter; ``PYTHONPATH`` includes the
        # per-session pip prefix so users can import their installs.
        pip_target = workdir / ".pip"
        env = {}
        if pip_target.exists():
            env["PYTHONPATH"] = str(pip_target) + os.pathsep + os.environ.get(
                "PYTHONPATH", ""
            )
        return script.name, [sys.executable, str(script)], env

    # Shell
    if sys.platform == "win32":
        script = workdir / "main.ps1"
        script.write_text(code, encoding="utf-8")
        return (
            script.name,
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(script),
            ],
            {},
        )
    script = workdir / "main.sh"
    script.write_text(code, encoding="utf-8")
    script.chmod(0o755)
    return script.name, ["/bin/sh", str(script)], {}


def _to_result(
    info: SessionInfo, language: str, outcome: RunOutcome
) -> ExecResult:
    return ExecResult(
        session_id=info.id,
        language=language,
        stdout=outcome.stdout,
        stderr=outcome.stderr,
        exit_code=outcome.exit_code,
        timed_out=outcome.timed_out,
        duration_ms=outcome.duration_ms,
        workdir=info.workdir,
    )


# Late import (only used by _prepare_script) — keep module import
# lightweight since we may run inside cold-start-sensitive contexts.
import os  # noqa: E402
