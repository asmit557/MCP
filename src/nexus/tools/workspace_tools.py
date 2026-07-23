"""Workspaces MCP tools — point Nexus at a folder, search + read files.

Every tool defensively checks ``app.workspaces``.  When the subsystem is
disabled (``config.workspaces.enabled: False``) or failed to start, calls
return ``{"error": "workspaces disabled"}`` rather than crashing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from nexus.observability import trace
from nexus.workspaces import WorkspaceError

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from nexus.server import NexusApp


def register(mcp: "FastMCP", app: "NexusApp") -> None:
    """Register the six workspace MCP tools."""

    @mcp.tool()
    async def workspace_register(
        name: str,
        root_path: str,
        watch: bool | None = None,
    ) -> dict[str, Any]:
        """Register a folder as a searchable workspace.

        Walks the directory, indexes every text file (skipping binaries,
        VCS metadata, and files > ``config.workspaces.max_file_size_kb``),
        creates a dedicated RAG collection, and — if ``watch`` is left
        default — attaches a filesystem observer for incremental updates.

        Args:
            name: Short identifier used in later tool calls
                  (e.g. ``"my-app"``, ``"docs"``).
            root_path: Absolute or ``~``-prefixed path to the folder.
            watch: ``None`` → follow global ``config.workspaces.watch``.
                   ``True`` / ``False`` overrides per-workspace.

        Returns:
            ``{workspace, files_scanned, files_indexed, duplicates_skipped,
                errors, latency_ms}``.
        """
        async with trace(
            "workspace_register", {"name": name, "root_path": root_path}
        ) as tr:
            if app.workspaces is None:
                out: dict[str, Any] = {"error": "workspaces disabled"}
                tr.output = out
                return out
            try:
                ws, report = await app.workspaces.register(
                    name, root_path, watch=watch
                )
            except WorkspaceError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = {
                "workspace": ws.name,
                "collection": ws.collection_name,
                "root_path": ws.root_path,
                "files_scanned": report.files_scanned,
                "files_indexed": report.files_indexed,
                "duplicates_skipped": report.duplicates_skipped,
                "errors": report.errors,
                "latency_ms": report.latency_ms,
            }
            tr.output = out
            return out

    @mcp.tool()
    async def workspace_list() -> dict[str, Any]:
        """List every registered workspace with file counts."""
        async with trace("workspace_list", {}) as tr:
            if app.workspaces is None:
                out: dict[str, Any] = {"error": "workspaces disabled"}
                tr.output = out
                return out
            workspaces = await app.workspaces.list()
            out = {
                "workspaces": [
                    {
                        "name": w.name,
                        "root_path": w.root_path,
                        "collection": w.collection_name,
                        "watch": w.watch,
                        "file_count": w.file_count,
                        "added_at": w.added_at.isoformat(),
                        "last_indexed_at": (
                            w.last_indexed_at.isoformat()
                            if w.last_indexed_at
                            else None
                        ),
                    }
                    for w in workspaces
                ]
            }
            tr.output = out
            return out

    @mcp.tool()
    async def workspace_search(
        name: str, query: str, k: int = 10
    ) -> dict[str, Any]:
        """Retrieve top-``k`` chunks from a workspace matching ``query``.

        Uses the same hybrid BM25 + dense retrieval as :func:`rag_query`;
        results include ``source`` (relative path) so the caller can then
        ``workspace_read_file`` to grab the full text.
        """
        async with trace(
            "workspace_search", {"name": name, "query": query[:200], "k": k}
        ) as tr:
            if app.workspaces is None:
                out: dict[str, Any] = {"error": "workspaces disabled"}
                tr.output = out
                return out
            try:
                out = await app.workspaces.search(name, query, k=k)
            except WorkspaceError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            tr.output = out
            return out

    @mcp.tool()
    async def workspace_read_file(
        name: str, relative_path: str
    ) -> dict[str, Any]:
        """Read the full text of one file inside a workspace.

        The path is validated against the workspace root — any attempt to
        escape via ``..`` or an absolute path is rejected.
        """
        async with trace(
            "workspace_read_file",
            {"name": name, "relative_path": relative_path},
        ) as tr:
            if app.workspaces is None:
                out: dict[str, Any] = {"error": "workspaces disabled"}
                tr.output = out
                return out
            try:
                text = await app.workspaces.read_file(name, relative_path)
            except WorkspaceError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = {"workspace": name, "relative_path": relative_path, "text": text}
            tr.output = out
            return out

    @mcp.tool()
    async def workspace_reindex(name: str) -> dict[str, Any]:
        """Drop and rebuild the RAG collection for a workspace.

        Cheaper than surgical delete when a lot changed at once (rebase,
        branch switch, mass rename).  For single-file edits the watcher
        handles it automatically.
        """
        async with trace("workspace_reindex", {"name": name}) as tr:
            if app.workspaces is None:
                out: dict[str, Any] = {"error": "workspaces disabled"}
                tr.output = out
                return out
            try:
                report = await app.workspaces.reindex(name)
            except WorkspaceError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = {
                "workspace": name,
                "files_scanned": report.files_scanned,
                "files_indexed": report.files_indexed,
                "duplicates_skipped": report.duplicates_skipped,
                "errors": report.errors,
                "latency_ms": report.latency_ms,
            }
            tr.output = out
            return out

    @mcp.tool()
    async def workspace_unregister(
        name: str, delete_collection: bool = True
    ) -> dict[str, Any]:
        """Remove a workspace.  ``delete_collection`` also drops the RAG data."""
        async with trace(
            "workspace_unregister",
            {"name": name, "delete_collection": delete_collection},
        ) as tr:
            if app.workspaces is None:
                out: dict[str, Any] = {"error": "workspaces disabled"}
                tr.output = out
                return out
            removed = await app.workspaces.unregister(
                name, delete_collection=delete_collection
            )
            out = {"removed": removed, "workspace": name}
            tr.output = out
            return out


__all__ = ["register"]
