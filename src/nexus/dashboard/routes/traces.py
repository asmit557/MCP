"""Trace explorer routes.

* ``GET /traces``           — list view with filters (tool, status, limit).
* ``GET /traces/{trace_id}`` — full detail view.
"""

from __future__ import annotations

from datetime import timedelta

from fastapi import FastAPI, Query, Request
from fastapi.responses import HTMLResponse

from nexus import __version__
from nexus.observability.tracing import utcnow


def register(app: FastAPI) -> None:
    """Attach ``/traces`` + ``/traces/{trace_id}``."""

    @app.get("/traces", response_class=HTMLResponse)
    async def list_traces_view(
        request: Request,
        tool: str | None = Query(None),
        status: str | None = Query(None),
        limit: int = Query(50, ge=1, le=500),
        since_hours: int | None = Query(None, ge=1, le=8760),
    ) -> HTMLResponse:
        nexus = request.app.state.nexus
        templates = request.app.state.templates

        rows = []
        if nexus.traces_db is not None:
            since = utcnow() - timedelta(hours=since_hours) if since_hours else None
            rows = await nexus.traces_db.list_traces(
                limit=limit,
                tool=tool or None,
                status=status or None,
                since=since,
            )

        return templates.TemplateResponse(
            request=request,
            name="traces.html",
            context={
                "version": __version__,
                "traces": rows,
                "filters": {
                    "tool": tool or "",
                    "status": status or "",
                    "limit": limit,
                    "since_hours": since_hours or "",
                },
            },
        )

    @app.get("/traces/{trace_id}", response_class=HTMLResponse)
    async def trace_detail_view(request: Request, trace_id: str) -> HTMLResponse:
        nexus = request.app.state.nexus
        templates = request.app.state.templates

        trace = None
        if nexus.traces_db is not None:
            trace = await nexus.traces_db.get_trace(trace_id)

        if trace is None:
            return HTMLResponse(
                templates.get_template("trace_not_found.html").render(
                    {"request": request, "trace_id": trace_id, "version": __version__}
                ),
                status_code=404,
            )

        return templates.TemplateResponse(
            request=request,
            name="trace_detail.html",
            context={
                "version": __version__,
                "trace": trace,
            },
        )
