"""Personal knowledge inbox MCP tools — save + search URLs, PDFs, snippets.

Every tool defensively checks ``app.inbox``.  When the subsystem is
disabled (``config.inbox.enabled: False``), calls return
``{"error": "inbox disabled"}`` rather than raising.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from nexus.inbox import InboxError
from nexus.observability import trace

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from nexus.server import NexusApp


def register(mcp: "FastMCP", app: "NexusApp") -> None:
    """Register the five inbox MCP tools."""

    @mcp.tool()
    async def inbox_save_url(url: str) -> dict[str, Any]:
        """Fetch a URL, extract its main content, and add it to the inbox.

        Idempotent — re-saving the same URL is a no-op that reports
        ``duplicate: True``.

        Args:
            url: An ``http`` or ``https`` URL.

        Returns:
            ``{item_id, kind, source, title, duplicate, chunks_added, latency_ms}``.
        """
        async with trace("inbox_save_url", {"url": url[:200]}) as tr:
            if app.inbox is None:
                out: dict[str, Any] = {"error": "inbox disabled"}
                tr.output = out
                return out
            try:
                r = await app.inbox.save_url(url)
            except InboxError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = _result_dict(r)
            tr.output = out
            return out

    @mcp.tool()
    async def inbox_save_text(
        content: str,
        title: str | None = None,
        source: str | None = None,
    ) -> dict[str, Any]:
        """Save a plain-text snippet to the inbox.

        Args:
            content: The text body.
            title: Optional headline.  When omitted, the first line is used.
            source: Optional origin tag (e.g. ``"slack:general"``).
        """
        async with trace(
            "inbox_save_text",
            {"length": len(content or ""), "title": title, "source": source},
        ) as tr:
            if app.inbox is None:
                out: dict[str, Any] = {"error": "inbox disabled"}
                tr.output = out
                return out
            try:
                r = await app.inbox.save_text(content, title=title, source=source)
            except InboxError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = _result_dict(r)
            tr.output = out
            return out

    @mcp.tool()
    async def inbox_save_file(
        path: str, title: str | None = None
    ) -> dict[str, Any]:
        """Save a local file — PDF, image, code, CSV, or plain text.

        PDFs are chunked by page; images go through OCR (Tesseract or
        vision-LLM); everything else is dispatched by the RAG file parser.
        """
        async with trace(
            "inbox_save_file", {"path": path, "title": title}
        ) as tr:
            if app.inbox is None:
                out: dict[str, Any] = {"error": "inbox disabled"}
                tr.output = out
                return out
            try:
                r = await app.inbox.save_file(path, title=title)
            except InboxError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = _result_dict(r)
            tr.output = out
            return out

    @mcp.tool()
    async def inbox_search(query: str, k: int = 10) -> dict[str, Any]:
        """Retrieve the top-``k`` most relevant chunks across the whole inbox."""
        async with trace(
            "inbox_search", {"query": query[:200], "k": k}
        ) as tr:
            if app.inbox is None:
                out: dict[str, Any] = {"error": "inbox disabled"}
                tr.output = out
                return out
            try:
                out = await app.inbox.search(query, k=k)
            except InboxError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            tr.output = out
            return out

    @mcp.tool()
    async def inbox_list_recent(limit: int = 50) -> dict[str, Any]:
        """List the most recently added inbox items, newest first."""
        async with trace("inbox_list_recent", {"limit": limit}) as tr:
            if app.inbox is None:
                out: dict[str, Any] = {"error": "inbox disabled"}
                tr.output = out
                return out
            items = await app.inbox.list_recent(limit=limit)
            stats = await app.inbox.stats()
            out = {
                "total": stats["total"],
                "by_kind": stats["by_kind"],
                "items": [
                    {
                        "id": i.id,
                        "kind": i.kind,
                        "source": i.source,
                        "title": i.title,
                        "added_at": i.added_at.isoformat(),
                    }
                    for i in items
                ],
            }
            tr.output = out
            return out

    @mcp.tool()
    async def screenshot_search(query: str, k: int = 10) -> dict[str, Any]:
        """Search only screenshots that Nexus has OCR'd into the inbox.

        Handy for questions like "find the screenshot of that error I
        copied yesterday" — filters the inbox to ``kind IN (image,
        screenshot)`` before ranking.
        """
        async with trace(
            "screenshot_search", {"query": query[:200], "k": k}
        ) as tr:
            if app.inbox is None:
                out: dict[str, Any] = {"error": "inbox disabled"}
                tr.output = out
                return out
            try:
                out = await app.inbox.search_kinds(
                    query, ["image", "screenshot"], k=k
                )
            except InboxError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            tr.output = out
            return out

    @mcp.tool()
    async def clipboard_search(query: str, k: int = 10) -> dict[str, Any]:
        """Search only clipboard-captured text from the inbox."""
        async with trace(
            "clipboard_search", {"query": query[:200], "k": k}
        ) as tr:
            if app.inbox is None:
                out: dict[str, Any] = {"error": "inbox disabled"}
                tr.output = out
                return out
            try:
                out = await app.inbox.search_kinds(
                    query, ["clipboard"], k=k
                )
            except InboxError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            tr.output = out
            return out

    @mcp.tool()
    async def clipboard_history(limit: int = 50) -> dict[str, Any]:
        """Return the most recent clipboard captures, newest first."""
        async with trace("clipboard_history", {"limit": limit}) as tr:
            if app.inbox is None:
                out: dict[str, Any] = {"error": "inbox disabled"}
                tr.output = out
                return out
            items = await app.inbox.list_recent(limit=limit, kinds=["clipboard"])
            out = {
                "count": len(items),
                "items": [
                    {
                        "id": i.id,
                        "title": i.title,
                        "added_at": i.added_at.isoformat(),
                    }
                    for i in items
                ],
            }
            tr.output = out
            return out


def _result_dict(r: Any) -> dict[str, Any]:
    return {
        "item_id": r.item_id,
        "kind": r.kind,
        "source": r.source,
        "title": r.title,
        "duplicate": r.duplicate,
        "chunks_added": r.chunks_added,
        "latency_ms": r.latency_ms,
    }


__all__ = ["register"]
