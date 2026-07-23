"""Firewall MCP tools (M5).

Rule CRUD, event browsing, evaluation testing.  Every tool no-ops
with ``{"error": "firewall disabled"}`` when the service isn't
wired.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from nexus.firewall import FirewallError
from nexus.observability import trace

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from nexus.server import NexusApp


def register(mcp: "FastMCP", app: "NexusApp") -> None:
    """Register firewall tools."""

    @mcp.tool()
    async def firewall_add_rule(
        name: str,
        kind: str,
        action: str,
        pattern: str,
        scope: str | None = None,
        window_s: int | None = None,
        max_count: int | None = None,
        priority: int = 100,
        description: str | None = None,
        enabled: bool = True,
    ) -> dict[str, Any]:
        """Create a new firewall rule.

        ``kind``: ``domain`` (URL host allow/deny) / ``backend`` (LLM
        provider allow/deny) / ``content`` (regex on prompt content) /
        ``rate_limit`` (max ``max_count`` per ``window_s`` seconds for
        the pattern's scope).
        ``action``: ``allow`` / ``deny`` / ``log``.  Lower ``priority``
        evaluates first.
        """
        async with trace(
            "firewall_add_rule",
            {"name": name, "kind": kind, "action": action, "priority": priority},
        ) as tr:
            if app.firewall is None:
                out: dict[str, Any] = {"error": "firewall disabled"}
                tr.output = out
                return out
            try:
                rule = await app.firewall.add_rule(
                    name=name,
                    kind=kind,
                    action=action,
                    pattern=pattern,
                    scope=scope,
                    window_s=window_s,
                    max_count=max_count,
                    priority=priority,
                    description=description,
                    enabled=enabled,
                )
            except FirewallError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = _rule_dict(rule)
            tr.output = out
            return out

    @mcp.tool()
    async def firewall_list_rules(
        kind: str | None = None, enabled_only: bool = False
    ) -> dict[str, Any]:
        """Enumerate rules, optionally filtered by kind / enabled state."""
        async with trace(
            "firewall_list_rules",
            {"kind": kind, "enabled_only": enabled_only},
        ) as tr:
            if app.firewall is None:
                out: dict[str, Any] = {"error": "firewall disabled"}
                tr.output = out
                return out
            rules = await app.firewall.list_rules(
                kind=kind, enabled_only=enabled_only
            )
            out = {"rules": [_rule_dict(r) for r in rules]}
            tr.output = out
            return out

    @mcp.tool()
    async def firewall_toggle_rule(
        name_or_id: str, enabled: bool
    ) -> dict[str, Any]:
        """Enable or disable a rule without deleting it."""
        async with trace(
            "firewall_toggle_rule",
            {"key": name_or_id, "enabled": enabled},
        ) as tr:
            if app.firewall is None:
                out: dict[str, Any] = {"error": "firewall disabled"}
                tr.output = out
                return out
            try:
                rule = await app.firewall.set_enabled(name_or_id, enabled)
            except FirewallError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = _rule_dict(rule)
            tr.output = out
            return out

    @mcp.tool()
    async def firewall_delete_rule(name_or_id: str) -> dict[str, Any]:
        """Remove a rule.  Idempotent."""
        async with trace(
            "firewall_delete_rule", {"key": name_or_id}
        ) as tr:
            if app.firewall is None:
                out: dict[str, Any] = {"error": "firewall disabled"}
                tr.output = out
                return out
            ok = await app.firewall.delete_rule(name_or_id)
            out = {"deleted": ok}
            tr.output = out
            return out

    @mcp.tool()
    async def firewall_check_url(url: str) -> dict[str, Any]:
        """Evaluate a URL against the active rule set.

        Logs an event either way.  Use this from callers that don't
        already run URLs through the firewall automatically (only the
        research agent does, in M5).
        """
        async with trace("firewall_check_url", {"url": url}) as tr:
            if app.firewall is None:
                out: dict[str, Any] = {"error": "firewall disabled"}
                tr.output = out
                return out
            decision = await app.firewall.check_url(url)
            out = _decision_dict(decision)
            tr.output = out
            return out

    @mcp.tool()
    async def firewall_check_backend(
        backend: str, model: str | None = None
    ) -> dict[str, Any]:
        """Evaluate a backend (+ optional model) against the rule set."""
        async with trace(
            "firewall_check_backend", {"backend": backend, "model": model}
        ) as tr:
            if app.firewall is None:
                out: dict[str, Any] = {"error": "firewall disabled"}
                tr.output = out
                return out
            decision = await app.firewall.check_backend(backend, model=model)
            out = _decision_dict(decision)
            tr.output = out
            return out

    @mcp.tool()
    async def firewall_check_content(
        text: str, scope: str | None = None
    ) -> dict[str, Any]:
        """Evaluate prompt content against the rule set.

        ``scope`` binds matching rate-limit rules (typically the
        destination backend name).
        """
        async with trace(
            "firewall_check_content",
            {"text_len": len(text), "scope": scope},
        ) as tr:
            if app.firewall is None:
                out: dict[str, Any] = {"error": "firewall disabled"}
                tr.output = out
                return out
            decision = await app.firewall.check_content(text, scope=scope)
            out = _decision_dict(decision)
            tr.output = out
            return out

    @mcp.tool()
    async def firewall_list_events(
        check_kind: str | None = None,
        action: str | None = None,
        limit: int = 100,
    ) -> dict[str, Any]:
        """Browse the audit log, newest first."""
        async with trace(
            "firewall_list_events",
            {"check_kind": check_kind, "action": action, "limit": limit},
        ) as tr:
            if app.firewall is None:
                out: dict[str, Any] = {"error": "firewall disabled"}
                tr.output = out
                return out
            events = await app.firewall.list_events(
                check_kind=check_kind, action=action, limit=limit
            )
            out = {"events": [_event_dict(e) for e in events]}
            tr.output = out
            return out

    @mcp.tool()
    async def firewall_stats() -> dict[str, Any]:
        """Rule + event counters."""
        async with trace("firewall_stats", {}) as tr:
            if app.firewall is None:
                out: dict[str, Any] = {"error": "firewall disabled"}
                tr.output = out
                return out
            out = await app.firewall.stats()
            tr.output = out
            return out


# ---------------------------------------------------------------------------
# Serialisation
# ---------------------------------------------------------------------------


def _rule_dict(r: Any) -> dict[str, Any]:
    return {
        "id": r.id,
        "name": r.name,
        "kind": r.kind.value if hasattr(r.kind, "value") else str(r.kind),
        "action": r.action.value if hasattr(r.action, "value") else str(r.action),
        "pattern": r.pattern,
        "scope": r.scope,
        "window_s": r.window_s,
        "max_count": r.max_count,
        "priority": r.priority,
        "enabled": r.enabled,
        "description": r.description,
        "created_at": r.created_at.isoformat(),
        "updated_at": r.updated_at.isoformat(),
    }


def _event_dict(e: Any) -> dict[str, Any]:
    return {
        "id": e.id,
        "at": e.at.isoformat(),
        "check_kind": e.check_kind.value if hasattr(e.check_kind, "value") else str(e.check_kind),
        "subject": e.subject,
        "action": e.action,
        "matched_rule": e.matched_rule,
        "reason": e.reason,
    }


def _decision_dict(d: Any) -> dict[str, Any]:
    return {
        "allowed": d.allowed,
        "check_kind": d.check_kind.value if hasattr(d.check_kind, "value") else str(d.check_kind),
        "subject": d.subject,
        "matched_rule": d.matched_rule,
        "reason": d.reason,
    }
