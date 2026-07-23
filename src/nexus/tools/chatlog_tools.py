"""Cross-conversation recall MCP tools.

Every tool defensively checks ``app.chatlog``.  When the subsystem is
disabled (``config.chatlog.enabled: False``), calls return
``{"error": "chatlog disabled"}`` rather than raising.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from nexus.chatlog import ChatLogError
from nexus.observability import trace

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from nexus.server import NexusApp


def register(mcp: "FastMCP", app: "NexusApp") -> None:
    """Register the three chatlog MCP tools."""

    @mcp.tool()
    async def recall(
        query: str,
        k: int = 10,
        days: int | None = None,
    ) -> dict[str, Any]:
        """Search across every previously indexed chat conversation.

        Use this when the user asks something like
        *"what did we decide about the migration last week?"*.
        Retrieval is hybrid BM25 + dense over the reserved
        ``_claude_chats`` collection.

        Args:
            query: Natural-language question or keyword phrase.
            k: Number of ranked results to return (default 10).
            days: Optional recency filter — only return conversations
                  whose stored ``created_at`` is within the last N days.
                  Conversations without a timestamp are always included.

        Returns:
            ``{collection, query, hits: [{chunk_id, text, score, rank,
              title, source, conversation_id, conversation_source,
              created_at}]}``.
        """
        async with trace(
            "recall", {"query": query[:200], "k": k, "days": days}
        ) as tr:
            if app.chatlog is None:
                out: dict[str, Any] = {"error": "chatlog disabled"}
                tr.output = out
                return out
            try:
                out = await app.chatlog.recall(query, k=k, days=days)
            except ChatLogError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            tr.output = out
            return out

    @mcp.tool()
    async def chatlog_import(path: str | None = None) -> dict[str, Any]:
        """Scan a folder of exported chat JSONs and index new / changed ones.

        Args:
            path: Directory to scan.  ``None`` uses the configured
                  ``config.chatlog.claude_data_path`` or the default
                  ``~/.nexus/chatlog-imports/`` folder.

        Returns:
            ``{files_scanned, conversations_found, conversations_indexed,
              conversations_updated, conversations_skipped, latency_ms}``.
        """
        async with trace("chatlog_import", {"path": path}) as tr:
            if app.chatlog is None:
                out: dict[str, Any] = {"error": "chatlog disabled"}
                tr.output = out
                return out
            try:
                report = await app.chatlog.import_folder(path)
            except ChatLogError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = {
                "files_scanned": report.files_scanned,
                "conversations_found": report.conversations_found,
                "conversations_indexed": report.conversations_indexed,
                "conversations_updated": report.conversations_updated,
                "conversations_skipped": report.conversations_skipped,
                "latency_ms": report.latency_ms,
            }
            tr.output = out
            return out

    @mcp.tool()
    async def chatlog_stats() -> dict[str, Any]:
        """Summary of indexed chat state — totals + by-provider breakdown."""
        async with trace("chatlog_stats", {}) as tr:
            if app.chatlog is None:
                out: dict[str, Any] = {"error": "chatlog disabled"}
                tr.output = out
                return out
            out = await app.chatlog.stats()
            tr.output = out
            return out


__all__ = ["register"]
