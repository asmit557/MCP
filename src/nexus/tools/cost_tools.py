"""Cost-ledger MCP tools.

Every tool defensively checks ``app.costs``.  When the subsystem is
disabled (``config.costs.enabled: False``), calls return
``{"error": "costs disabled"}`` rather than raising.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from nexus.costs import CostError
from nexus.observability import trace

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from nexus.server import NexusApp


def register(mcp: "FastMCP", app: "NexusApp") -> None:
    """Register the three cost MCP tools."""

    @mcp.tool()
    async def cost_summary(period: str = "month") -> dict[str, Any]:
        """Total spend over a trailing period.

        Combines Nexus-internal cost (from ``backend_calls``) with
        externally-imported usage (Claude Pro CSVs, Anthropic /
        OpenAI admin API exports).

        Args:
            period: ``day`` / ``week`` / ``month`` / ``year`` / ``all``.

        Returns:
            ``{period_start, period_end, internal_cost_usd,
            external_cost_usd, total_cost_usd, internal_call_count,
            external_row_count, by_source}``.
        """
        async with trace("cost_summary", {"period": period}) as tr:
            if app.costs is None:
                out: dict[str, Any] = {"error": "costs disabled"}
                tr.output = out
                return out
            try:
                s = await app.costs.summary(period=period)
            except CostError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = {
                "period_start": s.period_start,
                "period_end": s.period_end,
                "internal_cost_usd": s.internal_cost_usd,
                "external_cost_usd": s.external_cost_usd,
                "total_cost_usd": s.total_cost_usd,
                "internal_call_count": s.internal_call_count,
                "external_row_count": s.external_row_count,
                "by_source": s.by_source,
            }
            tr.output = out
            return out

    @mcp.tool()
    async def cost_by_backend(period: str = "month") -> dict[str, Any]:
        """Per-backend / per-model breakdown for the same trailing period."""
        async with trace("cost_by_backend", {"period": period}) as tr:
            if app.costs is None:
                out: dict[str, Any] = {"error": "costs disabled"}
                tr.output = out
                return out
            try:
                rows = await app.costs.by_backend(period=period)
            except CostError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = {"period": period, "rows": rows}
            tr.output = out
            return out

    @mcp.tool()
    async def cost_import(
        source: str,
        path: str | None = None,
        days: int = 30,
    ) -> dict[str, Any]:
        """Import external usage from a provider.

        Args:
            source: ``anthropic`` / ``openai`` / ``claude_pro_csv`` /
                    ``generic``.
            path:   CSV path for CSV imports.  Ignored for API imports.
            days:   Only used by API imports.  Defaults to 30.

        Returns:
            ``{source, rows_read, rows_inserted, duplicates_skipped, latency_ms}``.
        """
        async with trace(
            "cost_import", {"source": source, "path": path, "days": days}
        ) as tr:
            if app.costs is None:
                out: dict[str, Any] = {"error": "costs disabled"}
                tr.output = out
                return out
            try:
                if path is not None:
                    r = await app.costs.import_csv(source, path)
                elif source == "anthropic":
                    r = await app.costs.import_anthropic(days=days)
                elif source == "openai":
                    r = await app.costs.import_openai(days=days)
                else:
                    raise CostError(
                        f"source {source!r} needs a ``path`` (no API importer)"
                    )
            except CostError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = {
                "source": r.source,
                "rows_read": r.rows_read,
                "rows_inserted": r.rows_inserted,
                "duplicates_skipped": r.duplicates_skipped,
                "latency_ms": r.latency_ms,
            }
            tr.output = out
            return out


__all__ = ["register"]
