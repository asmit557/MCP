"""MCP bridge control tools — inspect and reload upstream connections.

The actual bridged tools are registered dynamically by
:class:`BridgeManager` at startup — one Nexus tool per upstream tool,
named ``bridge_<upstream>_<tool>``.  These meta-tools just report and
control the manager itself.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from nexus.observability import trace

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from nexus.server import NexusApp


def register(mcp: "FastMCP", app: "NexusApp") -> None:
    """Register the three bridge control tools."""

    @mcp.tool()
    async def bridge_list() -> dict[str, Any]:
        """List every configured upstream MCP bridge + its live status.

        Returns:
            ``{count, bridges: [{name, command, args, connected,
              tool_count, tools, error}]}``.
        """
        async with trace("bridge_list", {}) as tr:
            if app.bridges is None:
                out: dict[str, Any] = {"error": "bridges disabled"}
                tr.output = out
                return out
            statuses = app.bridges.list_status()
            out = {
                "count": len(statuses),
                "bridges": [
                    {
                        "name": s.name,
                        "command": s.command,
                        "args": s.args,
                        "connected": s.connected,
                        "tool_count": s.tool_count,
                        "tools": s.tools,
                        "error": s.error,
                    }
                    for s in statuses
                ],
            }
            tr.output = out
            return out

    @mcp.tool()
    async def bridge_reload() -> dict[str, Any]:
        """Reconcile bridges against current config (add / remove differences)."""
        async with trace("bridge_reload", {}) as tr:
            if app.bridges is None:
                out: dict[str, Any] = {"error": "bridges disabled"}
                tr.output = out
                return out
            report = await app.bridges.reload()
            out = {
                "added": report.get("added", []),
                "removed": report.get("removed", []),
            }
            tr.output = out
            return out

    @mcp.tool()
    async def bridge_disable(name: str) -> dict[str, Any]:
        """Tear down one upstream bridge.  Returns ``disabled: false`` if unknown."""
        async with trace("bridge_disable", {"name": name}) as tr:
            if app.bridges is None:
                out: dict[str, Any] = {"error": "bridges disabled"}
                tr.output = out
                return out
            disabled = await app.bridges.disable(name)
            out = {"name": name, "disabled": disabled}
            tr.output = out
            return out


__all__ = ["register"]
