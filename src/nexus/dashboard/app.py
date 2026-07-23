"""FastAPI factory for the Nexus dashboard.

The app is built fresh per :class:`NexusApp` instance and mounted with a
reference to the running server (``app.state.nexus``).  Every route handler
reaches subsystems through that reference — no globals, tests can build a
dashboard with a mock ``NexusApp``.

Templates live in ``dashboard/templates/``; static assets in ``dashboard/static/``.
Both directories are discovered relative to *this* file, so packaging via
hatchling picks them up without extra manifest work as long as they sit
under ``src/nexus/dashboard/``.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

if TYPE_CHECKING:
    from nexus.server import NexusApp


_DASHBOARD_DIR = Path(__file__).parent
_TEMPLATES_DIR = _DASHBOARD_DIR / "templates"
_STATIC_DIR = _DASHBOARD_DIR / "static"


def create_dashboard_app(nexus_app: "NexusApp") -> FastAPI:
    """Build a FastAPI app wired against the given :class:`NexusApp`.

    The returned app has:

    * ``app.state.nexus`` — the NexusApp instance, source of every runtime
      subsystem.
    * ``app.state.templates`` — the shared Jinja2Templates handle.
    * ``/static`` mount for CSS.
    * All routes registered.
    """
    app = FastAPI(
        title="Nexus",
        version=nexus_app.config.__class__.__name__,  # displayed in openapi
        # We don't expose the OpenAPI docs — this is an internal dashboard, not
        # a public API.  Disable both routes to keep the surface tight.
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    templates = Jinja2Templates(directory=str(_TEMPLATES_DIR))
    # Custom filter — most templates want money as float, and Jinja doesn't
    # know how to coerce a Decimal via ``{{ x | float }}`` alone in all Pydantic
    # round-trip scenarios.  Explicit filter keeps templates clean.
    templates.env.filters["dollars"] = _format_dollars
    templates.env.filters["short_id"] = lambda s: (s or "")[:8]

    app.state.nexus = nexus_app
    app.state.templates = templates

    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    # Late import so a missing route module fails at server boot, not at
    # ``nexus`` package import time.
    from nexus.dashboard.routes import (
        health,
        metrics,
        overview,
        subsystems,
        traces,
    )

    overview.register(app)
    traces.register(app)
    # M6 ops endpoints — /healthz, /readyz, /metrics for Prometheus/K8s.
    health.register(app)
    metrics.register(app)
    # M6 dashboard v2 — /subsystems index + per-subsystem detail pages.
    subsystems.register(app)

    return app


def _format_dollars(value: object) -> str:
    """Format any numeric-ish value as ``$0.001234`` (six-decimal fixed).

    Handles Decimal, float, int, str, None.  Templates use this via
    ``{{ trace.total_cost_usd | dollars }}``.
    """
    if value is None:
        return "$0.000000"
    try:
        return f"${float(value):.6f}"
    except (TypeError, ValueError):
        return "$0.000000"
