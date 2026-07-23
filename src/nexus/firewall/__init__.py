"""Firewall (M5) — rule-based outbound content control.

Beyond content-safety guardrails (which decide "is this text
dangerous?"), the firewall answers policy questions:

* **Domain allow/deny** — which URLs may the research agent fetch?
* **Backend allow/deny** — which providers may this content go to?
  (Data-sovereignty use case: "internal notes never leave EU
  providers.")
* **Content pattern** — regex block on prompts before they leave.
  (Regulatory use case: block outbound "internal-only" markers.)
* **Rate limit** — cap requests to a scope over a sliding window.
  (Cost + abuse-prevention use case.)

Every evaluation writes to :class:`FirewallEvent` so users can audit
what got allowed / blocked and why.  Enforcement points call the
service explicitly — the firewall never patches itself into hot paths
without a caller opting in.

Design notes
------------

* Rules are stored in ``firewall_rules`` (schema v13) and evaluated
  in priority order (lower priority = evaluated first).  The first
  matching rule wins — an explicit ``allow`` short-circuits later
  ``deny`` rules and vice versa.  Deny beats allow only when
  priorities are equal AND the allow rule doesn't match.
* Rate-limit rules query the ``firewall_events`` table for recent
  ``allowed`` events matching their scope.  No separate counter table
  — the event log is the source of truth.
* No auto-apply into guardrails / router pipeline.  Users wire the
  checks at the boundaries they care about.

Public surface
--------------

* :class:`FirewallService` — the operational entry point.
* :class:`FirewallRule`, :class:`FirewallEvent`, :class:`FirewallDecision`
  — records.
* :class:`RuleKind`, :class:`RuleAction`, :class:`CheckKind` — enums.
* :class:`FirewallError` — validation / lookup failures.
"""

from __future__ import annotations

from nexus.firewall.service import (
    CheckKind,
    FirewallDecision,
    FirewallError,
    FirewallEvent,
    FirewallRule,
    FirewallService,
    RuleAction,
    RuleKind,
)

__all__ = [
    "CheckKind",
    "FirewallDecision",
    "FirewallError",
    "FirewallEvent",
    "FirewallRule",
    "FirewallService",
    "RuleAction",
    "RuleKind",
]
