"""Cache-management MCP tools.

* ``cache_stats``  — entry count, hits, expired count, distinct models.
* ``clear_cache``  — nuke everything, only expired, or one model's entries.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from nexus.observability import trace

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from nexus.server import NexusApp


def register(mcp: "FastMCP", app: "NexusApp") -> None:
    """Register the cache tools."""

    @mcp.tool()
    async def cache_stats() -> dict[str, Any]:
        """Return aggregate statistics for every enabled cache layer.

        For the exact layer: entries, total hits, tokens cached, expired
        count, distinct models represented.
        """
        async with trace("cache_stats", {}) as tr:
            if app.cache is None:
                result: dict[str, Any] = {"error": "cache not enabled"}
                tr.output = result
                return result
            stats = await app.cache.stats()
            result = {"layers": stats}
            tr.output = result
            return result

    @mcp.tool()
    async def clear_cache(scope: str = "all") -> dict[str, Any]:
        """Delete cache entries matching ``scope`` and return the count.

        Args:
            scope: One of:

                * ``"all"``       — nuke every layer's entries.
                * ``"expired"``   — delete rows past their TTL.
                * A qualified model string like ``"ollama/llama3.1:8b"`` —
                  delete only entries for that model.

        Returns:
            ``{"cleared": {"exact": N, ...}, "scope": scope}``.
        """
        input_data = {"scope": scope}
        async with trace("clear_cache", input_data) as tr:
            if app.cache is None:
                result: dict[str, Any] = {"error": "cache not enabled"}
                tr.output = result
                return result
            cleared = await app.cache.clear(scope=scope)
            result = {"cleared": cleared, "scope": scope}
            tr.output = result
            return result
