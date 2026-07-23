"""Health + readiness endpoints (M6).

* **``GET /healthz``** — liveness.  Returns 200 as long as the FastAPI
  process is answering.  No dependencies touched — this is what a
  Kubernetes liveness probe should hit.
* **``GET /readyz``** — readiness.  200 only when the underlying
  :class:`NexusApp` has finished ``startup()`` AND its core
  subsystems (DB, backend registry, router pipeline) are populated.
  Failing here → the process is up but not ready to accept traffic;
  a load balancer / orchestrator should route around it until it
  flips green.

Both endpoints are unauthenticated on purpose — probes shouldn't need
credentials.  Deploy the dashboard behind a private network or a
reverse proxy if you need to lock them down.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastapi import FastAPI, Response

if TYPE_CHECKING:
    from nexus.server import NexusApp


def register(app: FastAPI) -> None:
    """Attach the health + readiness routes."""

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        """Liveness — 200 as long as the process is alive."""
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz(response: Response) -> dict[str, Any]:
        """Readiness — flips to 200 once ``NexusApp.startup()`` finishes.

        Returns a per-subsystem breakdown so operators can see which
        piece is unhealthy when readiness fails.
        """
        nexus_app: NexusApp = app.state.nexus
        checks: dict[str, bool] = {
            "started": bool(getattr(nexus_app, "_started", False)),
            "traces_db": nexus_app.traces_db is not None,
            "registry": nexus_app.registry is not None,
            "pipeline": nexus_app.pipeline is not None,
        }
        ready = all(checks.values())
        response.status_code = 200 if ready else 503
        return {
            "ready": ready,
            "checks": checks,
        }
