"""Bulk execution + job-control MCP tools.

* ``bulk_process``   — kick off a checkpointed N-item batch job (F8).
* ``job_status``     — poll live progress.
* ``job_results``    — fetch per-item outputs.
* ``pause_job``      — cancel task, preserve items.
* ``resume_job``     — restart from checkpoint.
* ``cancel_job``     — terminal cancel.
* ``list_jobs``      — recent jobs, filterable.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from nexus.executor.bulk import BulkOptions, JobNotFoundError
from nexus.observability import trace

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from nexus.server import NexusApp


def register(mcp: "FastMCP", app: "NexusApp") -> None:
    """Register the executor tools."""

    @mcp.tool()
    async def bulk_process(
        items: list[dict[str, Any]],
        instruction: str | None = None,
        concurrency: int = 4,
        max_retries: int = 2,
        stop_on_failure: bool = False,
        task_type: str | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        autostart: bool = True,
    ) -> dict[str, Any]:
        """Create a checkpointed bulk job over ``items``.

        Each ``item`` is a dict.  Priority for the item's user prompt:
        ``item["prompt"]`` → ``item["text"]`` → JSON dump of the item.
        ``instruction`` becomes the shared system prompt; per-item overrides
        supported via ``item["system"]``.

        The job runs in a background asyncio task.  Poll ``job_status`` for
        progress; fetch outputs with ``job_results``.  Returns immediately
        with the job id.

        Args:
            items:           Non-empty list of item dicts.
            instruction:     Shared system prompt.
            concurrency:     Items in flight in parallel (1-32).
            max_retries:     Attempts *after* the first try (0-10).
            stop_on_failure: Cancel the rest on first failure.
            task_type:       Router task-type hint applied to every item.
            temperature:     Sampling temperature.
            max_tokens:      Per-item output cap.
            autostart:       If ``False``, job is created but not started;
                             call ``resume_job(job_id)`` to launch.

        Returns:
            ``{"job_id": ..., "total_items": ..., "status": "queued|running"}``.
        """
        input_data = {
            "item_count": len(items),
            "instruction_prefix": (instruction or "")[:200],
            "concurrency": concurrency,
            "max_retries": max_retries,
            "task_type": task_type,
        }
        async with trace("bulk_process", input_data) as tr:
            if app.executor is None:
                out: dict[str, Any] = {"error": "executor not initialised"}
                tr.output = out
                return out
            if not items:
                out = {"error": "items list is empty"}
                tr.output = out
                return out
            try:
                opts = BulkOptions(
                    concurrency=concurrency,
                    max_retries=max_retries,
                    stop_on_failure=stop_on_failure,
                    task_type=task_type,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                job_id = await app.executor.bulk_process(
                    items,
                    instruction=instruction,
                    options=opts,
                    autostart=autostart,
                )
                status = await app.executor.job_status(job_id)
                out = {
                    "job_id": job_id,
                    "total_items": status.total_items,
                    "status": status.status,
                    "trace_id": tr.trace_id,
                }
            except Exception as exc:  # noqa: BLE001
                out = {"error": str(exc)[:1000], "error_type": type(exc).__name__}
            tr.output = out
            return out

    @mcp.tool()
    async def job_status(job_id: str) -> dict[str, Any]:
        """Return live progress of a bulk job.

        Returns:
            ``{status, total_items, processed_items, failed_items,
                running_items, queued_items, progress_ratio, eta_seconds,
                started_at, completed_at, kind}``.
        """
        async with trace("job_status", {"job_id": job_id}) as tr:
            if app.executor is None:
                out: dict[str, Any] = {"error": "executor not initialised"}
                tr.output = out
                return out
            try:
                s = await app.executor.job_status(job_id)
            except JobNotFoundError:
                out = {"error": "job not found", "job_id": job_id}
                tr.output = out
                return out

            out = {
                "job_id": s.job_id,
                "kind": s.kind,
                "status": s.status,
                "total_items": s.total_items,
                "processed_items": s.processed_items,
                "failed_items": s.failed_items,
                "running_items": s.running_items,
                "queued_items": s.queued_items,
                "progress_ratio": s.progress_ratio,
                "eta_seconds": s.eta_seconds,
                "started_at": s.started_at.isoformat() if s.started_at else None,
                "completed_at": s.completed_at.isoformat() if s.completed_at else None,
            }
            tr.output = out
            return out

    @mcp.tool()
    async def job_results(
        job_id: str,
        include_failed: bool = True,
        include_queued: bool = False,
        limit: int = 100,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Fetch per-item results for a job, ordered by ``item_index``.

        Args:
            job_id:         The job to query.
            include_failed: When True (default), include failed items with
                            their error text.
            include_queued: When True, include not-yet-processed items too.
            limit:          Max items to return (hard cap 500 for output size).
            offset:         Pagination offset.
        """
        input_data = {"job_id": job_id, "limit": limit, "offset": offset}
        async with trace("job_results", input_data) as tr:
            if app.executor is None:
                out: dict[str, Any] = {"error": "executor not initialised"}
                tr.output = out
                return out
            capped = max(1, min(limit, 500))
            try:
                results = await app.executor.job_results(
                    job_id,
                    include_failed=include_failed,
                    include_queued=include_queued,
                    limit=capped,
                    offset=max(offset, 0),
                )
            except JobNotFoundError:
                out = {"error": "job not found", "job_id": job_id}
                tr.output = out
                return out
            out = {
                "job_id": job_id,
                "returned": len(results),
                "items": [
                    {
                        "item_index": r.item_index,
                        "status": r.status,
                        "input": r.input,
                        "output": r.output,
                        "error": r.error,
                        "retries": r.retries,
                    }
                    for r in results
                ],
            }
            tr.output = out
            return out

    @mcp.tool()
    async def pause_job(job_id: str) -> dict[str, Any]:
        """Cancel the job's background task and mark it paused.

        In-flight items revert to ``queued``; ``resume_job`` picks up cleanly.
        Idempotent — already-paused jobs are a no-op.
        """
        async with trace("pause_job", {"job_id": job_id}) as tr:
            if app.executor is None:
                out: dict[str, Any] = {"error": "executor not initialised"}
                tr.output = out
                return out
            try:
                await app.executor.pause_job(job_id)
                s = await app.executor.job_status(job_id)
            except JobNotFoundError:
                out = {"error": "job not found", "job_id": job_id}
                tr.output = out
                return out
            out = {"job_id": job_id, "status": s.status}
            tr.output = out
            return out

    @mcp.tool()
    async def resume_job(job_id: str) -> dict[str, Any]:
        """Resume a paused job.  Restarts the background task from the checkpoint."""
        async with trace("resume_job", {"job_id": job_id}) as tr:
            if app.executor is None:
                out: dict[str, Any] = {"error": "executor not initialised"}
                tr.output = out
                return out
            try:
                await app.executor.resume_job(job_id)
                s = await app.executor.job_status(job_id)
            except JobNotFoundError:
                out = {"error": "job not found", "job_id": job_id}
                tr.output = out
                return out
            out = {"job_id": job_id, "status": s.status}
            tr.output = out
            return out

    @mcp.tool()
    async def cancel_job(job_id: str) -> dict[str, Any]:
        """Terminal cancel — job moves to ``cancelled`` state, tasks stopped."""
        async with trace("cancel_job", {"job_id": job_id}) as tr:
            if app.executor is None:
                out: dict[str, Any] = {"error": "executor not initialised"}
                tr.output = out
                return out
            try:
                await app.executor.cancel_job(job_id)
                s = await app.executor.job_status(job_id)
            except JobNotFoundError:
                out = {"error": "job not found", "job_id": job_id}
                tr.output = out
                return out
            out = {"job_id": job_id, "status": s.status}
            tr.output = out
            return out

    @mcp.tool()
    async def list_jobs(
        status: str | None = None,
        kind: str | None = None,
        limit: int = 20,
    ) -> dict[str, Any]:
        """List recent jobs, newest first.

        Args:
            status: Filter by ``queued|running|paused|done|failed|cancelled``.
            kind:   Filter by job kind (``bulk_process`` for now).
            limit:  Cap results (1-200).
        """
        input_data = {"status": status, "kind": kind, "limit": limit}
        async with trace("list_jobs", input_data) as tr:
            if app.executor is None:
                out: dict[str, Any] = {"jobs": [], "error": "executor not initialised"}
                tr.output = out
                return out
            capped = max(1, min(limit, 200))
            jobs = await app.executor.list_jobs(status=status, kind=kind, limit=capped)
            out = {
                "jobs": [
                    {
                        "job_id": j.job_id,
                        "kind": j.kind,
                        "status": j.status,
                        "total_items": j.total_items,
                        "processed_items": j.processed_items,
                        "failed_items": j.failed_items,
                        "created_at": j.created_at.isoformat(),
                        "started_at": j.started_at.isoformat() if j.started_at else None,
                        "completed_at": j.completed_at.isoformat() if j.completed_at else None,
                    }
                    for j in jobs
                ],
                "returned": len(jobs),
            }
            tr.output = out
            return out
