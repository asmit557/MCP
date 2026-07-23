"""Observability MCP tools — aggregate stats, trace inspection, feedback.

Every one of these reads from the SQLite backing store.  They don't touch
backends and don't invalidate the cache.

Tools:

* ``stats``       — aggregate counts, cost, tokens, latency for a window.
* ``list_traces`` — recent trace headers (no child records for speed).
* ``get_trace``   — full trace including backend calls + guardrail results.
* ``feedback``    — record thumb-up / thumb-down on a completed trace.
"""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING, Any

from nexus.observability import trace, utcnow

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from nexus.server import NexusApp


def register(mcp: "FastMCP", app: "NexusApp") -> None:
    """Register the observability tools."""

    @mcp.tool()
    async def stats(hours: int = 24) -> dict[str, Any]:
        """Aggregate Nexus activity over the last ``hours`` hours.

        Args:
            hours: Time window (default 24).  Use ``0`` for lifetime totals.

        Returns:
            Trace count (total / success / error), token counts,
            total cost USD, average latency.  For per-model and per-tool
            breakdowns, browse the dashboard at ``localhost:8765``.
        """
        input_data = {"hours": hours}
        async with trace("stats", input_data) as tr:
            if app.traces_db is None:
                result: dict[str, Any] = {"error": "database not initialised"}
                tr.output = result
                return result

            since = utcnow() - timedelta(hours=hours) if hours > 0 else None
            raw = await app.traces_db.stats(since=since)

            # Normalise nulls that COALESCE / SUM emit when the window is empty.
            result = {
                "window_hours": hours if hours > 0 else "lifetime",
                "total_traces": int(raw.get("total_traces") or 0),
                "successful": int(raw.get("successful") or 0),
                "errored": int(raw.get("errored") or 0),
                "tokens_in": int(raw.get("tokens_in") or 0),
                "tokens_out": int(raw.get("tokens_out") or 0),
                "cost_usd": float(raw.get("cost_usd") or 0.0),
                "avg_latency_ms": float(raw.get("avg_latency_ms") or 0.0),
            }
            tr.output = result
            return result

    @mcp.tool()
    async def list_traces(
        limit: int = 20,
        tool: str | None = None,
        status: str | None = None,
        since_hours: int | None = None,
    ) -> dict[str, Any]:
        """Return recent traces, most-recent first.

        Args:
            limit:       Max rows (default 20, hard cap 200 to keep output small).
            tool:        Filter by tool name (``"route_task"``, ``"ping"``, ...).
            status:      ``"success"`` | ``"error"`` | ``"cancelled"`` | ``"running"``.
            since_hours: Only traces started within the last N hours.

        Child records (backend calls, guardrail results) are NOT loaded.
        Call ``get_trace(trace_id)`` for a specific trace's full detail.
        """
        limit = max(1, min(limit, 200))
        input_data = {
            "limit": limit,
            "tool": tool,
            "status": status,
            "since_hours": since_hours,
        }
        async with trace("list_traces", input_data) as tr:
            if app.traces_db is None:
                result: dict[str, Any] = {"traces": [], "error": "database not initialised"}
                tr.output = result
                return result

            since = utcnow() - timedelta(hours=since_hours) if since_hours else None
            rows = await app.traces_db.list_traces(
                limit=limit,
                tool=tool,
                status=status,
                since=since,
            )

            result = {
                "traces": [
                    {
                        "trace_id": t.trace_id,
                        "tool": t.tool,
                        "status": t.status,
                        "started_at": t.started_at.isoformat(),
                        "ended_at": t.ended_at.isoformat() if t.ended_at else None,
                        "latency_ms": t.total_latency_ms,
                        "tokens_in": t.total_tokens_in,
                        "tokens_out": t.total_tokens_out,
                        "cost_usd": float(t.total_cost_usd),
                        "user_feedback": t.user_feedback,
                        "error": t.error,
                    }
                    for t in rows
                ],
                "returned": len(rows),
                "filters": {"tool": tool, "status": status, "since_hours": since_hours},
            }
            tr.output = result
            return result

    @mcp.tool()
    async def get_trace(trace_id: str) -> dict[str, Any]:
        """Return full detail for one trace, including backend calls + guardrails.

        Args:
            trace_id: The trace's 16-hex-character ID (visible on
                ``list_traces`` output or in the dashboard).

        Returns:
            ``{"trace": {...}, "backend_calls": [...], "guardrail_results": [...]}``
            or ``{"error": "not found"}`` if the ID doesn't exist.
        """
        input_data = {"trace_id": trace_id}
        async with trace("get_trace", input_data) as tr:
            if app.traces_db is None:
                result: dict[str, Any] = {"error": "database not initialised"}
                tr.output = result
                return result

            t = await app.traces_db.get_trace(trace_id)
            if t is None:
                result = {"error": "not found", "trace_id": trace_id}
                tr.output = result
                return result

            result = {
                "trace": {
                    "trace_id": t.trace_id,
                    "parent_trace_id": t.parent_trace_id,
                    "tool": t.tool,
                    "status": t.status,
                    "started_at": t.started_at.isoformat(),
                    "ended_at": t.ended_at.isoformat() if t.ended_at else None,
                    "latency_ms": t.total_latency_ms,
                    "tokens_in": t.total_tokens_in,
                    "tokens_out": t.total_tokens_out,
                    "cost_usd": float(t.total_cost_usd),
                    "user_feedback": t.user_feedback,
                    "tags": t.tags,
                    "input": t.input,
                    "output": t.output,
                    "error": t.error,
                    "route_decision": t.route_decision,
                    "cache_lookup": t.cache_lookup.model_dump(mode="json")
                    if t.cache_lookup
                    else None,
                },
                "backend_calls": [
                    {
                        "call_id": bc.call_id,
                        "backend": bc.backend,
                        "model": bc.model,
                        "started_at": bc.started_at.isoformat(),
                        "ended_at": bc.ended_at.isoformat() if bc.ended_at else None,
                        "latency_ms": bc.latency_ms,
                        "tokens_in": bc.tokens_in,
                        "tokens_out": bc.tokens_out,
                        "cost_usd": float(bc.cost_usd),
                        "cached": bc.cached,
                        "status": bc.status,
                        "error": bc.error,
                    }
                    for bc in t.backend_calls
                ],
                "guardrail_results": [
                    {
                        "guardrail": gr.guardrail_name,
                        "stage": gr.stage,
                        "passed": gr.passed,
                        "action": gr.action,
                        "reason": gr.reason,
                    }
                    for gr in t.guardrail_results
                ],
            }
            tr.output = result
            return result

    @mcp.tool()
    async def feedback(trace_id: str, rating: str) -> dict[str, Any]:
        """Attach ``rating`` (``"up"`` or ``"down"``) to a completed trace.

        Args:
            trace_id: The trace being rated.
            rating:   ``"up"`` or ``"down"``.

        Returns:
            ``{"trace_id": ..., "rating": ..., "recorded": bool}``.
        """
        input_data = {"trace_id": trace_id, "rating": rating}
        async with trace("feedback", input_data) as tr:
            if app.traces_db is None:
                result: dict[str, Any] = {"error": "database not initialised"}
                tr.output = result
                return result

            if rating not in ("up", "down"):
                result = {"error": "rating must be 'up' or 'down'", "got": rating}
                tr.output = result
                return result

            recorded = await app.traces_db.set_feedback(trace_id, rating)
            result = {
                "trace_id": trace_id,
                "rating": rating,
                "recorded": recorded,
            }
            tr.output = result
            return result
