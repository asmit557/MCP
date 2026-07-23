"""Web dashboard — read-only observability UI at ``localhost:8765``.

M1 surface:

* ``/``               — overview: 24h stats, backend health, recent traces.
* ``/traces``         — trace explorer with filters.
* ``/traces/{id}``    — full trace detail.

Runs as a background :mod:`asyncio` task alongside the stdio MCP loop —
same event loop, same subsystems.  Enabled/disabled via
``observability.dashboard.enabled`` in YAML.

Later milestones add: cost trends chart, per-model latency histograms,
config editor, playground, cache browser, guardrail violation log.
"""

from __future__ import annotations

from nexus.dashboard.app import create_dashboard_app

__all__ = ["create_dashboard_app"]
