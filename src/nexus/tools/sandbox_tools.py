"""Sandboxed code executor MCP tools (F28).

Session-scoped workspaces, file inputs/outputs, timed Python + shell
execution, per-session pip installs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from nexus.agents.sandbox import Language, SandboxError
from nexus.observability import trace

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from nexus.server import NexusApp


def register(mcp: "FastMCP", app: "NexusApp") -> None:
    """Register sandbox tools."""

    @mcp.tool()
    async def sandbox_create_session(
        name: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Allocate a fresh sandbox workdir and return the session handle."""
        async with trace("sandbox_create_session", {"name": name}) as tr:
            if app.sandbox is None:
                out: dict[str, Any] = {"error": "sandbox disabled"}
                tr.output = out
                return out
            info = app.sandbox.create_session(name, metadata=metadata)
            out = {
                "session_id": info.id,
                "name": info.name,
                "workdir": info.workdir,
                "backend": info.backend,
                "created_at": info.created_at.isoformat(),
            }
            tr.output = out
            return out

    @mcp.tool()
    async def sandbox_list_sessions() -> dict[str, Any]:
        """Enumerate active sandbox sessions."""
        async with trace("sandbox_list_sessions", {}) as tr:
            if app.sandbox is None:
                out: dict[str, Any] = {"error": "sandbox disabled"}
                tr.output = out
                return out
            sessions = app.sandbox.list_sessions()
            out = {
                "sessions": [
                    {
                        "id": s.id,
                        "name": s.name,
                        "workdir": s.workdir,
                        "backend": s.backend,
                        "created_at": s.created_at.isoformat(),
                    }
                    for s in sessions
                ]
            }
            tr.output = out
            return out

    @mcp.tool()
    async def sandbox_destroy_session(session_id: str) -> dict[str, Any]:
        """Delete the session's workdir and forget the handle."""
        async with trace(
            "sandbox_destroy_session", {"session_id": session_id}
        ) as tr:
            if app.sandbox is None:
                out: dict[str, Any] = {"error": "sandbox disabled"}
                tr.output = out
                return out
            ok = app.sandbox.destroy_session(session_id)
            out = {"deleted": ok, "session_id": session_id}
            tr.output = out
            return out

    @mcp.tool()
    async def sandbox_execute(
        session_id: str,
        code: str,
        language: str = "python",
        timeout_s: float = 30.0,
        stdin: str | None = None,
        env: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Write ``code`` to a script and run it under a wall-clock timeout.

        ``language``: ``python`` or ``shell``.  Python execution picks up
        packages previously installed via ``sandbox_install_packages``.
        """
        async with trace(
            "sandbox_execute",
            {"session_id": session_id, "language": language, "timeout_s": timeout_s},
        ) as tr:
            if app.sandbox is None:
                out: dict[str, Any] = {"error": "sandbox disabled"}
                tr.output = out
                return out
            try:
                result = await app.sandbox.execute(
                    session_id,
                    code,
                    language=language,
                    timeout_s=timeout_s,
                    stdin=stdin,
                    env=env,
                )
            except SandboxError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = _exec_result_dict(result)
            tr.output = out
            return out

    @mcp.tool()
    async def sandbox_install_packages(
        session_id: str,
        packages: list[str],
        timeout_s: float = 180.0,
    ) -> dict[str, Any]:
        """``pip install`` into the session's local prefix (no host pollution)."""
        async with trace(
            "sandbox_install_packages",
            {"session_id": session_id, "packages": packages},
        ) as tr:
            if app.sandbox is None:
                out: dict[str, Any] = {"error": "sandbox disabled"}
                tr.output = out
                return out
            try:
                result = await app.sandbox.install_packages(
                    session_id, packages, timeout_s=timeout_s
                )
            except SandboxError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = _exec_result_dict(result)
            tr.output = out
            return out

    @mcp.tool()
    async def sandbox_write_file(
        session_id: str, relative_path: str, content: str
    ) -> dict[str, Any]:
        """Write a file into the session workdir.  Path traversal is blocked."""
        async with trace(
            "sandbox_write_file",
            {"session_id": session_id, "path": relative_path, "bytes": len(content)},
        ) as tr:
            if app.sandbox is None:
                out: dict[str, Any] = {"error": "sandbox disabled"}
                tr.output = out
                return out
            try:
                path = app.sandbox.write_file(session_id, relative_path, content)
            except SandboxError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = {"path": path}
            tr.output = out
            return out

    @mcp.tool()
    async def sandbox_read_file(
        session_id: str, relative_path: str
    ) -> dict[str, Any]:
        """Read a file from the session workdir."""
        async with trace(
            "sandbox_read_file",
            {"session_id": session_id, "path": relative_path},
        ) as tr:
            if app.sandbox is None:
                out: dict[str, Any] = {"error": "sandbox disabled"}
                tr.output = out
                return out
            try:
                content = app.sandbox.read_file(session_id, relative_path)
            except SandboxError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = {"content": content}
            tr.output = out
            return out

    @mcp.tool()
    async def sandbox_list_files(session_id: str) -> dict[str, Any]:
        """List files under the session workdir (relative paths, sorted)."""
        async with trace(
            "sandbox_list_files", {"session_id": session_id}
        ) as tr:
            if app.sandbox is None:
                out: dict[str, Any] = {"error": "sandbox disabled"}
                tr.output = out
                return out
            try:
                files = app.sandbox.list_files(session_id)
            except SandboxError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = {"files": files}
            tr.output = out
            return out


def _exec_result_dict(result: Any) -> dict[str, Any]:
    return {
        "session_id": result.session_id,
        "language": result.language,
        "stdout": result.stdout,
        "stderr": result.stderr,
        "exit_code": result.exit_code,
        "timed_out": result.timed_out,
        "duration_ms": result.duration_ms,
        "workdir": result.workdir,
    }
