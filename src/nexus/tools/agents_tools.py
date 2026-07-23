"""Multi-agent, research, and scheduler MCP tools.

Grouped together because most agent-style tools are thin wrappers.
Covers:

* Delegate agent + debate (F13, F30)
* Persistent scheduler (F32)
* Web research (F34)
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from nexus.agents.multi import (
    AgentSpec,
    DebateOrchestrator,
    DelegationError,
)
from nexus.agents.web import ResearchError
from nexus.observability import trace
from nexus.scheduler import JobStatus, SchedulerError

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from nexus.server import NexusApp


def register(mcp: "FastMCP", app: "NexusApp") -> None:
    """Register delegate / debate / research / scheduler tools."""

    # ==================================================================
    # Delegate (F13)
    # ==================================================================

    @mcp.tool()
    async def delegate_register_worker(
        name: str,
        system_prompt: str,
        temperature: float = 0.2,
        model_hint: str | None = None,
    ) -> dict[str, Any]:
        """Register a named worker for the delegate agent.

        The coordinator's plan references workers by ``name``; the
        ``system_prompt`` describes the worker's specialty so the
        coordinator knows what to route where.
        """
        async with trace(
            "delegate_register_worker",
            {"name": name, "temperature": temperature},
        ) as tr:
            if app.delegate is None:
                out: dict[str, Any] = {"error": "delegate agent disabled"}
                tr.output = out
                return out
            try:
                app.delegate.register_worker(
                    AgentSpec(
                        name=name,
                        system_prompt=system_prompt,
                        temperature=temperature,
                        model_hint=model_hint,
                    )
                )
            except DelegationError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = {"registered": name}
            tr.output = out
            return out

    @mcp.tool()
    async def delegate_list_workers() -> dict[str, Any]:
        """Enumerate registered workers."""
        async with trace("delegate_list_workers", {}) as tr:
            if app.delegate is None:
                out: dict[str, Any] = {"error": "delegate agent disabled"}
                tr.output = out
                return out
            workers = app.delegate.workers()
            out = {
                "workers": [
                    {
                        "name": w.name,
                        "system_prompt": w.system_prompt,
                        "temperature": w.temperature,
                        "model_hint": w.model_hint,
                    }
                    for w in workers
                ]
            }
            tr.output = out
            return out

    @mcp.tool()
    async def delegate_solve(
        task: str,
        max_subtasks: int = 5,
        parallel: bool = True,
        skip_reduce: bool = False,
    ) -> dict[str, Any]:
        """Coordinator plans → workers execute → reducer synthesises.

        ``parallel=False`` runs workers sequentially so later ones can
        build on earlier outputs.  ``skip_reduce=True`` returns raw
        worker outputs concatenated instead of a synthesised answer.
        """
        async with trace(
            "delegate_solve", {"task": task[:120], "parallel": parallel}
        ) as tr:
            if app.delegate is None:
                out: dict[str, Any] = {"error": "delegate agent disabled"}
                tr.output = out
                return out
            try:
                result = await app.delegate.solve(
                    task,
                    max_subtasks=max_subtasks,
                    parallel=parallel,
                    skip_reduce=skip_reduce,
                )
            except DelegationError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = {
                "task": result.task,
                "plan": result.plan,
                "subtasks": [
                    {"worker": s.worker, "task": s.task} for s in result.subtasks
                ],
                "worker_outputs": [
                    {
                        "agent": m.agent,
                        "content": m.content,
                        "tokens_in": m.tokens_in,
                        "tokens_out": m.tokens_out,
                    }
                    for m in result.worker_outputs
                ],
                "final": result.final,
                "tokens_in": result.total_tokens_in,
                "tokens_out": result.total_tokens_out,
                "cost_usd": str(result.total_cost_usd),
                "latency_ms": result.total_latency_ms,
            }
            tr.output = out
            return out

    @mcp.tool()
    async def delegate_debate(
        question: str,
        panelists: list[dict[str, Any]],
        rounds: int = 2,
    ) -> dict[str, Any]:
        """Run a panel debate — N panelists × ``rounds`` iterations + judge.

        Each panelist is a dict with ``name`` and ``system_prompt``
        (optional ``temperature``, ``model_hint``).  Cost is roughly
        O(rounds² · panelists) tokens — cap ``rounds`` at 2-3.
        """
        async with trace(
            "delegate_debate",
            {
                "question": question[:120],
                "panelists": [p.get("name") for p in panelists],
                "rounds": rounds,
            },
        ) as tr:
            if app.pipeline is None:
                out: dict[str, Any] = {"error": "pipeline unavailable"}
                tr.output = out
                return out
            specs = [
                AgentSpec(
                    name=str(p["name"]),
                    system_prompt=str(p["system_prompt"]),
                    temperature=float(p.get("temperature", 0.2)),
                    model_hint=p.get("model_hint"),
                )
                for p in panelists
            ]
            orch = DebateOrchestrator(app.pipeline, panelists=specs)
            result = await orch.debate(question, rounds=rounds)
            out = {
                "question": result.question,
                "turns": [
                    {
                        "round": t.round_index + 1,
                        "panelist": t.panelist,
                        "content": t.message.content,
                    }
                    for t in result.turns
                ],
                "verdict": result.verdict,
                "tokens_in": result.total_tokens_in,
                "tokens_out": result.total_tokens_out,
                "cost_usd": str(result.total_cost_usd),
                "latency_ms": result.total_latency_ms,
            }
            tr.output = out
            return out

    # ==================================================================
    # Web research (F34)
    # ==================================================================

    @mcp.tool()
    async def web_research(
        question: str,
        max_sources: int = 5,
        include_snippets_only: bool = False,
    ) -> dict[str, Any]:
        """LLM-driven multi-step web research with citations.

        Pipeline: query generation → search → fetch + extract → synthesise
        with ``[N]`` citations.  ``include_snippets_only=True`` skips the
        page fetch and answers from search snippets alone (cheaper, less
        accurate).
        """
        async with trace(
            "web_research",
            {"question": question[:120], "max_sources": max_sources},
        ) as tr:
            if app.research is None:
                out: dict[str, Any] = {"error": "web research disabled"}
                tr.output = out
                return out
            try:
                result = await app.research.research(
                    question,
                    max_sources=max_sources,
                    include_snippets_only=include_snippets_only,
                )
            except ResearchError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = {
                "question": result.question,
                "answer": result.answer,
                "queries": result.queries,
                "sources": [
                    {
                        "rank": s.rank,
                        "url": s.url,
                        "title": s.title,
                        "snippet": s.snippet,
                        "fetched": s.fetched,
                        "error": s.error,
                        "text_preview": s.text[:400] if s.text else "",
                    }
                    for s in result.sources
                ],
                "tokens_in": result.tokens_in,
                "tokens_out": result.tokens_out,
                "cost_usd": str(result.cost_usd),
                "latency_ms": result.latency_ms,
            }
            tr.output = out
            return out

    # ==================================================================
    # Scheduler (F32)
    # ==================================================================

    @mcp.tool()
    async def scheduler_schedule_once(
        kind: str,
        payload: dict[str, Any],
        run_at_iso: str,
        name: str | None = None,
    ) -> dict[str, Any]:
        """Enqueue a one-shot job at an absolute ISO-8601 time (UTC preferred).

        ``kind`` must map to a handler that was registered on startup;
        an unknown kind still enqueues cleanly but the handler will be
        recorded as missing when the job fires.
        """
        async with trace(
            "scheduler_schedule_once",
            {"kind": kind, "run_at": run_at_iso},
        ) as tr:
            if app.scheduler is None:
                out: dict[str, Any] = {"error": "scheduler disabled"}
                tr.output = out
                return out
            try:
                run_at = datetime.fromisoformat(run_at_iso)
                if run_at.tzinfo is None:
                    run_at = run_at.replace(tzinfo=timezone.utc)
            except ValueError as exc:
                out = {"error": f"invalid ISO time: {exc}"}
                tr.output = out
                return out
            try:
                job = await app.scheduler.schedule_once(
                    kind, payload, run_at=run_at, name=name
                )
            except SchedulerError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = _job_dict(job)
            tr.output = out
            return out

    @mcp.tool()
    async def scheduler_schedule_cron(
        kind: str,
        payload: dict[str, Any],
        cron_expr: str,
        name: str | None = None,
    ) -> dict[str, Any]:
        """Enqueue a recurring job on a 5-field cron expression (UTC)."""
        async with trace(
            "scheduler_schedule_cron",
            {"kind": kind, "cron_expr": cron_expr},
        ) as tr:
            if app.scheduler is None:
                out: dict[str, Any] = {"error": "scheduler disabled"}
                tr.output = out
                return out
            try:
                job = await app.scheduler.schedule_cron(
                    kind, payload, cron_expr=cron_expr, name=name
                )
            except SchedulerError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = _job_dict(job)
            tr.output = out
            return out

    @mcp.tool()
    async def scheduler_cancel(job_id: str) -> dict[str, Any]:
        """Cancel a scheduled or running job.  Idempotent."""
        async with trace("scheduler_cancel", {"id": job_id}) as tr:
            if app.scheduler is None:
                out: dict[str, Any] = {"error": "scheduler disabled"}
                tr.output = out
                return out
            ok = await app.scheduler.cancel(job_id)
            out = {"cancelled": ok, "id": job_id}
            tr.output = out
            return out

    @mcp.tool()
    async def scheduler_list(
        status: str | None = None, limit: int = 100
    ) -> dict[str, Any]:
        """List jobs, optionally filtered by status."""
        async with trace(
            "scheduler_list", {"status": status, "limit": limit}
        ) as tr:
            if app.scheduler is None:
                out: dict[str, Any] = {"error": "scheduler disabled"}
                tr.output = out
                return out
            status_enum = JobStatus(status) if status else None
            jobs = await app.scheduler.list_jobs(status=status_enum, limit=limit)
            out = {"jobs": [_job_dict(j) for j in jobs]}
            tr.output = out
            return out


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------


def _job_dict(j: Any) -> dict[str, Any]:
    return {
        "id": j.id,
        "name": j.name,
        "kind": j.kind,
        "payload": j.payload,
        "cron_expr": j.cron_expr,
        "status": j.status.value if hasattr(j.status, "value") else str(j.status),
        "created_at": j.created_at.isoformat(),
        "next_run_at": j.next_run_at.isoformat() if j.next_run_at else None,
        "last_run_at": j.last_run_at.isoformat() if j.last_run_at else None,
        "last_error": j.last_error,
        "run_count": j.run_count,
    }
