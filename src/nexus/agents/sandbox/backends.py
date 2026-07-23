"""Sandbox execution backends.

Two backends, same interface:

* :class:`SubprocessBackend` — always available.  Spawns a fresh Python /
  shell process in an isolated temp workdir with a wall-clock timeout
  and stdout/stderr size caps.  No filesystem isolation beyond the
  workdir, no network isolation — the process runs as the current user.
  Suitable for LLM code you can afford to trust *approximately*.
* :class:`DockerBackend` — opt-in.  Runs the code inside a container
  with ``network_mode='none'``, ``mem_limit``, and a bind mount to the
  workdir.  Suitable for LLM code you should not trust at all.

Both expose ``run_session(workdir, argv, ...)`` and
``install_packages(workdir, packages)``.  The higher-level
:class:`CodeExecutor` owns session workdirs and picks the backend.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


class SandboxBackendError(Exception):
    """Backend-level failure — Docker not running, subprocess spawn error, etc."""


@dataclass(frozen=True, slots=True)
class RunOutcome:
    """Raw result of one ``run_session`` invocation."""

    stdout: str
    stderr: str
    exit_code: int
    timed_out: bool
    duration_ms: int


class SandboxBackend(Protocol):
    """The interface :class:`CodeExecutor` relies on."""

    name: str

    def run_session(
        self,
        workdir: Path,
        argv: list[str],
        *,
        timeout_s: float,
        env: dict[str, str] | None = None,
        stdin: str | None = None,
        max_output_bytes: int = 5 * 1024 * 1024,
    ) -> RunOutcome: ...

    def install_packages(
        self,
        workdir: Path,
        packages: list[str],
        *,
        timeout_s: float = 120.0,
    ) -> RunOutcome: ...


def build_default_backend(
    *,
    prefer_docker: bool = False,
    docker_image: str | None = None,
) -> SandboxBackend:
    """Pick the best backend the environment supports.

    Falls back to subprocess silently when Docker is unavailable — the
    caller can call ``backend.name`` to check what they got.
    """
    if prefer_docker:
        try:
            return DockerBackend(image=docker_image or "python:3.11-slim")
        except SandboxBackendError:
            pass
    return SubprocessBackend()


# ---------------------------------------------------------------------------
# Subprocess backend
# ---------------------------------------------------------------------------


class SubprocessBackend:
    """Spawns processes on the host with a wall-clock timeout.

    No filesystem isolation beyond the workdir passed in.  On Windows
    the process tree is killed via ``taskkill /T /F``; on POSIX we send
    ``SIGKILL`` to the process group.
    """

    name = "subprocess"

    def run_session(
        self,
        workdir: Path,
        argv: list[str],
        *,
        timeout_s: float,
        env: dict[str, str] | None = None,
        stdin: str | None = None,
        max_output_bytes: int = 5 * 1024 * 1024,
    ) -> RunOutcome:
        proc_env = os.environ.copy()
        if env:
            proc_env.update(env)

        # New process group so we can kill the whole tree on timeout
        # (child processes spawned by the user's code).
        popen_kwargs: dict[str, object] = {
            "cwd": str(workdir),
            "env": proc_env,
            "stdin": subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
        }
        if sys.platform == "win32":
            popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP  # type: ignore[attr-defined]
        else:
            popen_kwargs["start_new_session"] = True

        import time as _time

        start = _time.time()
        timed_out = False
        try:
            proc = subprocess.Popen(argv, **popen_kwargs)  # noqa: S603
        except (OSError, FileNotFoundError) as exc:
            raise SandboxBackendError(
                f"failed to spawn {argv[0]!r}: {exc}"
            ) from exc

        try:
            stdout_bytes, stderr_bytes = proc.communicate(
                input=stdin.encode("utf-8") if stdin else None,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            _kill_tree(proc)
            # Drain whatever was buffered before we killed it.
            stdout_bytes, stderr_bytes = proc.communicate()
            timed_out = True

        duration_ms = int((_time.time() - start) * 1000)
        return RunOutcome(
            stdout=_truncate(stdout_bytes, max_output_bytes),
            stderr=_truncate(stderr_bytes, max_output_bytes),
            exit_code=proc.returncode if proc.returncode is not None else -1,
            timed_out=timed_out,
            duration_ms=duration_ms,
        )

    def install_packages(
        self,
        workdir: Path,
        packages: list[str],
        *,
        timeout_s: float = 120.0,
    ) -> RunOutcome:
        """``pip install`` into a workdir-local ``.pip`` prefix.

        Keeps user code from polluting the host environment.  The prefix
        is added to ``PYTHONPATH`` by :meth:`CodeExecutor.execute` when
        the session runs.
        """
        target = workdir / ".pip"
        target.mkdir(exist_ok=True)
        argv = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-input",
            "--quiet",
            "--target",
            str(target),
            *packages,
        ]
        return self.run_session(
            workdir, argv, timeout_s=timeout_s
        )


def _kill_tree(proc: subprocess.Popen) -> None:
    """Kill a process + all its descendants on both Windows and POSIX."""
    try:
        if sys.platform == "win32":
            # ``taskkill /T`` walks the process tree; ``/F`` = force.
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                check=False,
                capture_output=True,
                timeout=10,
            )
        else:
            import signal

            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except Exception:  # noqa: BLE001
        try:
            proc.kill()
        except Exception:  # noqa: BLE001
            pass


def _truncate(data: bytes | None, limit: int) -> str:
    """Decode + trim to ``limit`` bytes, marking the cut so callers see it."""
    if not data:
        return ""
    if len(data) <= limit:
        return data.decode("utf-8", errors="replace")
    head = data[:limit].decode("utf-8", errors="replace")
    return head + f"\n... [truncated at {limit} bytes]"


# ---------------------------------------------------------------------------
# Docker backend (opt-in)
# ---------------------------------------------------------------------------


class DockerBackend:
    """Runs code in a network-isolated container with a wall-clock timeout.

    Requires the ``docker`` Python SDK + a running Docker daemon.  Each
    ``run_session`` spawns a fresh container; state persists on the host
    via the workdir bind mount, not the container filesystem.

    Defaults: ``network_mode='none'`` (no internet — install_packages
    temporarily flips to ``bridge``), ``mem_limit='512m'``,
    ``pids_limit=256``, container runs as ``nobody`` when the image
    supports it.
    """

    name = "docker"

    def __init__(
        self,
        image: str = "python:3.11-slim",
        *,
        mem_limit: str = "512m",
        cpu_quota: int | None = 50000,
        pids_limit: int = 256,
    ) -> None:
        try:
            import docker  # type: ignore[import-not-found]
        except ImportError as exc:
            raise SandboxBackendError(
                "docker SDK not installed.  "
                'install with `pip install "nexus-mcp[agents]"`.'
            ) from exc
        try:
            self._client = docker.from_env()
            self._client.ping()
        except Exception as exc:  # noqa: BLE001
            raise SandboxBackendError(
                f"docker daemon not reachable: {exc}"
            ) from exc
        self._image = image
        self._mem_limit = mem_limit
        self._cpu_quota = cpu_quota
        self._pids_limit = pids_limit

    def run_session(
        self,
        workdir: Path,
        argv: list[str],
        *,
        timeout_s: float,
        env: dict[str, str] | None = None,
        stdin: str | None = None,
        max_output_bytes: int = 5 * 1024 * 1024,
        network: str = "none",
    ) -> RunOutcome:
        import time as _time

        start = _time.time()
        # ``run(detach=True)`` so we can enforce a wall-clock timeout that
        # the container respects even if the process ignores signals.
        container = self._client.containers.run(
            self._image,
            argv,
            detach=True,
            stdin_open=stdin is not None,
            working_dir="/workspace",
            volumes={str(workdir): {"bind": "/workspace", "mode": "rw"}},
            environment=env or {},
            network_mode=network,
            mem_limit=self._mem_limit,
            cpu_quota=self._cpu_quota,
            pids_limit=self._pids_limit,
            user="nobody" if network == "none" else None,
        )
        timed_out = False
        try:
            if stdin is not None:
                sock = container.attach_socket(
                    params={"stdin": 1, "stream": 1}
                )
                sock._sock.sendall(stdin.encode("utf-8"))  # type: ignore[attr-defined]
                sock.close()
            try:
                container.wait(timeout=timeout_s)
            except Exception:  # noqa: BLE001
                container.kill()
                timed_out = True
            stdout_bytes = container.logs(stdout=True, stderr=False)
            stderr_bytes = container.logs(stdout=False, stderr=True)
            info = container.attrs
            exit_code = int(info.get("State", {}).get("ExitCode", -1))
        finally:
            try:
                container.remove(force=True)
            except Exception:  # noqa: BLE001
                pass

        return RunOutcome(
            stdout=_truncate(stdout_bytes, max_output_bytes),
            stderr=_truncate(stderr_bytes, max_output_bytes),
            exit_code=exit_code,
            timed_out=timed_out,
            duration_ms=int((_time.time() - start) * 1000),
        )

    def install_packages(
        self,
        workdir: Path,
        packages: list[str],
        *,
        timeout_s: float = 300.0,
    ) -> RunOutcome:
        """Pip install into ``/workspace/.pip`` inside the container.

        Temporarily allows network access — pip can't fetch offline.
        """
        argv = [
            "pip",
            "install",
            "--no-input",
            "--quiet",
            "--target",
            "/workspace/.pip",
            *packages,
        ]
        return self.run_session(
            workdir, argv, timeout_s=timeout_s, network="bridge"
        )
