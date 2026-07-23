"""System-level MCP tools — smoke test + runtime status snapshot.

These are the tools you use to confirm Nexus is alive and configured.  They
never contact backends (that's ``check_backends`` in the backend module) so
they stay fast and never fail on network hiccups.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from nexus import __version__
from nexus.observability import trace, utcnow

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from nexus.server import NexusApp


def register(mcp: "FastMCP", app: "NexusApp") -> None:
    """Register ``ping`` + ``nexus_status`` against the FastMCP server."""

    @mcp.tool()
    async def ping() -> dict[str, Any]:
        """Smoke test — return 'pong' plus the current timestamp and version.

        Confirms:

        * Claude has an active MCP connection to Nexus.
        * The trace pipeline is writing to the local database (a row lands in
          the ``traces`` table for each ``ping`` call).

        Call this first when troubleshooting a fresh install.
        """
        async with trace("ping", {}) as tr:
            result: dict[str, Any] = {
                "status": "pong",
                "timestamp": utcnow().isoformat(),
                "nexus_version": __version__,
            }
            tr.output = result
            return result

    @mcp.tool()
    async def nexus_status() -> dict[str, Any]:
        """Return runtime status: version, config, database, backends.

        Read-only.  Does NOT contact backends — for live health, use
        ``check_backends``.  This tool answers "is Nexus configured?" not
        "is Ollama running?".
        """
        async with trace("nexus_status", {}) as tr:
            cfg = app.config
            db_path = cfg.server.data_dir / "nexus.db"

            backend_summary: dict[str, dict[str, Any]] = {}
            for name in (
                "ollama",
                "openai",
                "anthropic",
                "groq",
                "gemini",
                "openrouter",
            ):
                bc = getattr(cfg.backends, name)
                backend_summary[name] = {
                    "enabled": bc.enabled,
                    "priority": bc.priority,
                    "endpoint": bc.base_url
                    or (f"env:{bc.api_key_env}" if bc.api_key_env else None),
                }

            result: dict[str, Any] = {
                "version": __version__,
                "config": {
                    "transport": cfg.server.transport,
                    "log_level": cfg.server.log_level,
                    "tool_profile": cfg.server.tool_profile,
                    "data_dir": str(cfg.server.data_dir),
                },
                "database": {
                    "path": str(db_path),
                    "exists": db_path.exists(),
                    "size_bytes": db_path.stat().st_size if db_path.exists() else 0,
                },
                "backends": backend_summary,
                "registry_started": app.registry is not None,
                "router_ready": app.router is not None,
                "cache_enabled": app.cache is not None,
                "timestamp": utcnow().isoformat(),
            }
            tr.output = result
            return result
