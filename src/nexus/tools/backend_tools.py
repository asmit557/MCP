"""Backend-inspection MCP tools.

* ``list_backends`` — report every configured backend, cached health, and
  priority.  Reads registry state; no network I/O.
* ``check_backends`` — actively probe each backend NOW.  Triggers a live
  health refresh and returns the fresh snapshot.
* ``list_all_models`` — merge each backend's model catalogue.  Optional
  ``backend`` filter narrows to one provider.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from nexus.observability import trace

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from nexus.server import NexusApp


def register(mcp: "FastMCP", app: "NexusApp") -> None:
    """Register the backend-inspection tools."""

    @mcp.tool()
    async def list_backends() -> dict[str, Any]:
        """List every enabled backend with its cached health and priority.

        Fast — reads the registry's cached health map (refreshed every 30 s
        in the background).  For a fresh probe, call ``check_backends``.
        """
        async with trace("list_backends", {}) as tr:
            if app.registry is None:
                result: dict[str, Any] = {"backends": [], "error": "registry not initialised"}
                tr.output = result
                return result

            health_map = app.registry.health_map()
            entries: list[dict[str, Any]] = []
            for backend in app.registry.enabled_backends():
                h = health_map.get(backend.name)
                entries.append(
                    {
                        "name": backend.name,
                        "kind": backend.kind,
                        "priority": getattr(backend.config, "priority", 5),
                        "supports_streaming": backend.supports_streaming,
                        "supports_vision": backend.supports_vision,
                        "supports_tools": backend.supports_tools,
                        "supports_embeddings": backend.supports_embeddings,
                        "supports_structured_output": backend.supports_structured_output,
                        "reachable": h.reachable if h else None,
                        "latency_ms": h.latency_ms if h else None,
                        "version": h.version if h else None,
                        "error": h.error if h else None,
                        "checked_at": h.checked_at.isoformat() if h else None,
                    }
                )

            result = {
                "backends": entries,
                "total_enabled": len(entries),
                "total_healthy": sum(1 for e in entries if e["reachable"]),
            }
            tr.output = result
            return result

    @mcp.tool()
    async def check_backends() -> dict[str, Any]:
        """Actively probe every backend NOW and return a fresh health snapshot.

        Slower than ``list_backends`` because it makes one HTTP request per
        backend, but the returned data is real-time.  Use when Ollama has
        just been restarted or a cloud API key was updated.
        """
        async with trace("check_backends", {}) as tr:
            if app.registry is None:
                result: dict[str, Any] = {
                    "backends": [],
                    "error": "registry not initialised",
                }
                tr.output = result
                return result

            # Force a probe cycle now.
            await app.registry._refresh_health()  # noqa: SLF001

            health_map = app.registry.health_map()
            entries: list[dict[str, Any]] = []
            for name, h in sorted(health_map.items()):
                entries.append(
                    {
                        "name": name,
                        "reachable": h.reachable,
                        "latency_ms": h.latency_ms,
                        "version": h.version,
                        "error": h.error,
                        "checked_at": h.checked_at.isoformat(),
                    }
                )

            result = {
                "backends": entries,
                "healthy_count": sum(1 for e in entries if e["reachable"]),
                "total_count": len(entries),
            }
            tr.output = result
            return result

    @mcp.tool()
    async def list_all_models(
        backend: str | None = None,
        refresh: bool = False,
    ) -> dict[str, Any]:
        """List available models across all enabled backends.

        Args:
            backend: If given, restrict to a single provider slug
                (``"ollama"``, ``"openai"``, ``"groq"``, ...).
            refresh: If True, re-fetch each backend's catalogue.  Slow but
                current — a new Ollama pull isn't visible until refresh.
                Default False uses the cached list from the last refresh.

        Returns:
            ``{"models": [...], "total": N, "backends_scanned": [...]}`` where
            each model entry has ``name``, ``provider``, ``family``,
            capability flags, and (for local) parameter count + size.
        """
        input_data = {"backend": backend, "refresh": refresh}
        async with trace("list_all_models", input_data) as tr:
            if app.registry is None:
                result: dict[str, Any] = {"models": [], "error": "registry not initialised"}
                tr.output = result
                return result

            if refresh:
                await app.registry.refresh_model_catalog()

            models = app.registry.cached_model_catalog()
            if backend:
                models = [m for m in models if m.provider == backend]

            result = {
                "models": [m.model_dump(mode="json") for m in models],
                "total": len(models),
                "backends_scanned": sorted({m.provider for m in models}),
                "filtered_to_backend": backend,
                "refreshed": refresh,
            }
            tr.output = result
            return result
