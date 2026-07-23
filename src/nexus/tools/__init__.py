"""MCP tools — the surface Claude sees.

Every tool follows the same shape::

    @mcp.tool()
    async def some_tool(...) -> dict:
        \"\"\"Docstring — this is what Claude reads to decide when to call.\"\"\"
        async with trace("some_tool", {"...": ...}) as tr:
            result = ...do the work...
            tr.output = result
            return result

Each module owns a ``register(mcp, app)`` function that decorates and
registers its tools against the FastMCP server.  :func:`register_all` fans out
to every category.

Categories:

* :mod:`nexus.tools.system_tools`         — ``ping``, ``nexus_status``
* :mod:`nexus.tools.backend_tools`        — ``list_backends``, ``check_backends``, ``list_all_models``
* :mod:`nexus.tools.routing_tools`        — ``route_task``, ``generate_json``, ``explain_route``,
                                             ``cascade_task``
* :mod:`nexus.tools.reasoning_tools`      — ``think_hard``, ``solve_consistently``, ``estimate``
* :mod:`nexus.tools.executor_tools`       — ``bulk_process``, ``job_status``, ``job_results``,
                                             ``pause_job``, ``resume_job``, ``cancel_job``, ``list_jobs``
* :mod:`nexus.tools.cache_tools`          — ``cache_stats``, ``clear_cache``
* :mod:`nexus.tools.observability_tools`  — ``stats``, ``list_traces``, ``get_trace``, ``feedback``
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from nexus.server import NexusApp


def register_all(mcp: "FastMCP", app: "NexusApp") -> None:
    """Register every tool module against ``mcp``.

    Called by :meth:`NexusApp._register_tools`.  Modules that need optional
    subsystems (dashboard, guardrails, etc. in later milestones) check
    ``app.<subsystem>`` for ``None`` and skip registration silently.
    """
    # Import inline so a broken tool module doesn't break the whole server
    # at import time.  Each module can be flag-gated by profile later.
    from nexus.tools import (
        agents_tools,
        backend_tools,
        bridge_tools,
        cache_tools,
        chatlog_tools,
        cost_tools,
        executor_tools,
        firewall_tools,
        inbox_tools,
        kg_tools,
        memory_tools,
        multimodal_tools,
        notification_tools,
        observability_tools,
        persona_tools,
        rag_tools,
        reasoning_tools,
        routing_tools,
        sandbox_tools,
        sql_tools,
        system_tools,
        vault_tools,
        workspace_tools,
    )

    system_tools.register(mcp, app)
    backend_tools.register(mcp, app)
    routing_tools.register(mcp, app)
    reasoning_tools.register(mcp, app)
    executor_tools.register(mcp, app)
    cache_tools.register(mcp, app)
    observability_tools.register(mcp, app)

    # M3 subsystems.  Each registration is defensive — a missing
    # subsystem on ``app`` surfaces as ``{"error": "<name> disabled"}``
    # per call rather than blowing up at register time.
    memory_tools.register(mcp, app)
    rag_tools.register(mcp, app)
    sql_tools.register(mcp, app)
    sandbox_tools.register(mcp, app)
    agents_tools.register(mcp, app)

    # M4 multimodal.
    multimodal_tools.register(mcp, app)

    # M4 knowledge graph.
    kg_tools.register(mcp, app)

    # M5 personas.
    persona_tools.register(mcp, app)

    # M5 firewall.
    firewall_tools.register(mcp, app)

    # Personal-productivity subsystems.  Each tool guards against a
    # disabled subsystem and returns ``{"error": ...}`` rather than raising.
    workspace_tools.register(mcp, app)
    inbox_tools.register(mcp, app)
    chatlog_tools.register(mcp, app)
    vault_tools.register(mcp, app)
    notification_tools.register(mcp, app)
    cost_tools.register(mcp, app)
    bridge_tools.register(mcp, app)


__all__ = ["register_all"]
