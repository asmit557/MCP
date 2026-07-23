"""Overview route — the ``/`` landing page.

Renders 24-hour stats, backend health, recent traces.  Read-only.  Every
piece of data is one SQL query or one attribute lookup on the registry;
this page must stay fast so users open it constantly.
"""

from __future__ import annotations

from datetime import timedelta

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse

from nexus import __version__
from nexus.observability.tracing import utcnow


def register(app: FastAPI) -> None:
    """Attach the ``/`` endpoint."""

    @app.get("/", response_class=HTMLResponse)
    async def index(request: Request) -> HTMLResponse:
        nexus = request.app.state.nexus
        templates = request.app.state.templates

        # 24-hour aggregate stats — one COUNT/SUM query.
        stats: dict = {}
        recent = []
        backends = []
        health_map: dict = {}
        if nexus.traces_db is not None:
            since = utcnow() - timedelta(hours=24)
            stats = await nexus.traces_db.stats(since=since)
            recent = await nexus.traces_db.list_traces(limit=10)

        if nexus.registry is not None:
            backends = nexus.registry.enabled_backends()
            health_map = nexus.registry.health_map()

        # Derive success-rate + reachable-backends counts here (rather than
        # in the template) so templates stay Django-style-dumb.
        total = int(stats.get("total_traces") or 0)
        successful = int(stats.get("successful") or 0)
        success_rate = (successful / total * 100) if total else 0.0
        healthy_count = sum(1 for b in backends if health_map.get(b.name) and health_map[b.name].reachable)

        return templates.TemplateResponse(
            request=request,
            name="overview.html",
            context={
                "version": __version__,
                "stats": stats,
                "success_rate": success_rate,
                "recent_traces": recent,
                "backends": backends,
                "health_map": health_map,
                "healthy_count": healthy_count,
                "total_backends": len(backends),
            },
        )
