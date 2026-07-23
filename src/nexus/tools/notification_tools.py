"""Reminder / notification MCP tools.

Uses the existing :class:`nexus.scheduler.Scheduler` under the hood so a
reminder set here shows up in ``scheduler_list`` too — one persistent
job queue, two entry points.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from nexus.notifications import NotificationError
from nexus.observability import trace

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from nexus.server import NexusApp


def register(mcp: "FastMCP", app: "NexusApp") -> None:
    """Register the ``remind`` MCP tool."""

    @mcp.tool()
    async def remind(
        when: str, message: str, title: str = "Nexus reminder"
    ) -> dict[str, Any]:
        """Schedule an OS notification for a future time.

        Args:
            when: When to fire.  Accepts ISO-8601 (``"2026-08-01T15:00:00Z"``)
                  or natural language (``"tomorrow 9am"``, ``"in 2 hours"``,
                  ``"next Monday 10am"``).  Natural language needs the
                  ``[personal]`` extras installed.
            message: Body of the notification.
            title: Optional headline (default: ``"Nexus reminder"``).

        Returns:
            ``{job_id, run_at, channel, title, message}`` — the ``job_id``
            can be passed to ``scheduler_cancel`` to remove the reminder.
        """
        async with trace(
            "remind", {"when": when, "title": title, "length": len(message or "")}
        ) as tr:
            if app.notifications is None:
                out: dict[str, Any] = {"error": "notifications disabled"}
                tr.output = out
                return out
            try:
                out = await app.notifications.remind(
                    when, message, title=title
                )
            except NotificationError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            tr.output = out
            return out


__all__ = ["register"]
