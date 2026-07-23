"""Bulk executor — checkpointed N-item processing over the router pipeline.

Lifecycle
---------

1. ``bulk_process(items, instruction, options)`` inserts one ``jobs`` row +
   N ``job_items`` rows, kicks off an ``asyncio.Task``, returns ``job_id``
   *immediately*.  Callers poll status, they don't await completion.
2. The background task fans out per-item processing under a semaphore.
   Each item's ``pipeline.run`` runs inside its own ``trace("bulk_item")``
   scope for full observability.
3. Each item transition (queued → running → done/failed) plus the
   ``jobs.processed_items`` / ``failed_items`` counter update happens as a
   single SQL transaction under the shared write lock — no counter races.
4. On crash or graceful shutdown, in-flight jobs are marked ``paused`` and
   their ``running`` items reverted to ``queued``.  ``resume_job`` picks
   right up.

Failure semantics
-----------------

* One item's exception never kills the whole job.  It's marked ``failed``
  with the truncated error string; ``failed_items`` increments.
* Per-item retries with linear back-off — configurable ``max_retries``.
* ``options.stop_on_failure=True`` bails out on first non-retriable failure.
"""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import structlog
from pydantic import BaseModel, ConfigDict, Field

from nexus.observability.traces_db import TracesDB
from nexus.observability.tracing import trace, utcnow
from nexus.router.pipeline import RouterPipeline
from nexus.utils.hashing import short_hash

_log = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class JobNotFoundError(Exception):
    """The requested ``job_id`` isn't in the ``jobs`` table."""


# ---------------------------------------------------------------------------
# Options + records
# ---------------------------------------------------------------------------


class BulkOptions(BaseModel):
    """Per-job execution knobs.  Serialised to ``jobs.metadata_json``."""

    concurrency: int = Field(4, ge=1, le=32)
    """How many items processed in parallel.  Higher = faster wall-clock but
    stresses backends.  Default 4 matches most local-model setups."""

    max_retries: int = Field(2, ge=0, le=10)
    """Attempts *after* the initial try.  Total attempts = ``1 + max_retries``."""

    stop_on_failure: bool = False
    """If True, the first non-retriable failure cancels the rest of the job.
    Off by default — bulk semantics prefer completeness over strictness."""

    retry_delay_seconds: float = Field(0.5, ge=0.0, le=30.0)
    """Base back-off; scales linearly with attempt count."""

    # Per-item pipeline knobs — mirror :meth:`RouterPipeline.run`.
    task_type: str | None = None
    system: str | None = None
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    max_tokens: int | None = None

    model_config = ConfigDict(extra="forbid")


@dataclass(frozen=True, slots=True)
class JobProgress:
    """Snapshot of a job's live progress."""

    job_id: str
    status: str
    total_items: int
    processed_items: int
    failed_items: int
    running_items: int
    queued_items: int
    progress_ratio: float
    """``(processed + failed) / total``, rounded to 0.001."""
    eta_seconds: int | None
    """Rough estimate.  ``None`` until we have enough data (>= 1 done item)."""
    started_at: datetime | None
    completed_at: datetime | None
    kind: str


@dataclass(frozen=True, slots=True)
class JobItemResult:
    """One item's outcome after processing."""

    item_index: int
    status: str
    input: dict[str, Any]
    output: dict[str, Any] | None
    error: str | None
    retries: int


@dataclass(frozen=True, slots=True)
class JobSummary:
    """Lightweight job listing entry."""

    job_id: str
    kind: str
    status: str
    total_items: int
    processed_items: int
    failed_items: int
    created_at: datetime
    started_at: datetime | None
    completed_at: datetime | None


# ---------------------------------------------------------------------------
# The executor
# ---------------------------------------------------------------------------


class BulkExecutor:
    """Runs bulk jobs against a :class:`RouterPipeline`."""

    def __init__(self, db: TracesDB, pipeline: RouterPipeline) -> None:
        self._db = db
        self._pipeline = pipeline
        # job_id → running Task.  Only holds jobs we started this process;
        # jobs from a previous process land as paused after recover().
        self._active: dict[str, asyncio.Task[None]] = {}
        self._active_lock = asyncio.Lock()

    # ------------------------------------------------------------------
    # Lifecycle hooks called by NexusApp
    # ------------------------------------------------------------------

    async def recover_crashed_jobs(self) -> int:
        """Move interrupted jobs to ``paused`` state.  Returns count moved.

        Called once on :meth:`NexusApp.startup`.  Any job whose ``status`` was
        ``running`` (this process died with items in flight) becomes
        ``paused``; its running items revert to ``queued`` so a
        ``resume_job`` picks up cleanly.
        """
        conn = self._db.conn
        async with self._db.write_lock:
            try:
                await conn.execute("BEGIN")
                cur = await conn.execute(
                    "UPDATE jobs SET status = 'paused' WHERE status = 'running'"
                )
                jobs_moved = cur.rowcount or 0
                await conn.execute(
                    "UPDATE job_items SET status = 'queued' WHERE status = 'running'"
                )
                await conn.commit()
            except Exception:
                await conn.rollback()
                raise
        if jobs_moved:
            _log.info("bulk.recovered_crashed_jobs", jobs_moved=jobs_moved)
        return jobs_moved

    async def shutdown(self) -> None:
        """Cancel in-flight tasks and mark their jobs paused.

        Called on graceful shutdown.  Items whose ``pipeline.run`` was mid-way
        will get their status reverted to ``queued`` by the recover call on
        next startup.
        """
        async with self._active_lock:
            active = list(self._active.items())
            self._active.clear()
        for job_id, task in active:
            if not task.done():
                task.cancel()
        for job_id, task in active:
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        # One last sweep in case a task didn't have time to revert its own row.
        await self.recover_crashed_jobs()

    # ------------------------------------------------------------------
    # Public API — create + control jobs
    # ------------------------------------------------------------------

    async def bulk_process(
        self,
        items: list[dict[str, Any]],
        *,
        instruction: str | None = None,
        options: BulkOptions | None = None,
        autostart: bool = True,
    ) -> str:
        """Persist a new job + N items, optionally kick off processing.

        Each item is a dict.  When it contains a ``"prompt"`` key that string
        becomes the user prompt; otherwise the item is JSON-dumped as the
        prompt (useful for structured extraction jobs).  ``instruction``
        becomes the system prompt (overridable per-item by putting a
        ``"system"`` in the item dict).

        Returns the ``job_id``.  Poll :meth:`job_status`; fetch results via
        :meth:`job_results`.
        """
        if not items:
            raise ValueError("bulk_process requires at least one item")
        opts = options or BulkOptions()
        job_id = _generate_job_id()
        now_iso = utcnow().isoformat()

        conn = self._db.conn
        async with self._db.write_lock:
            try:
                await conn.execute("BEGIN")
                await conn.execute(
                    """
                    INSERT INTO jobs (
                        job_id, kind, status, created_at, total_items,
                        processed_items, failed_items, metadata_json
                    ) VALUES (?, ?, 'queued', ?, ?, 0, 0, ?)
                    """,
                    (
                        job_id,
                        "bulk_process",
                        now_iso,
                        len(items),
                        json.dumps(
                            {
                                "instruction": instruction,
                                "options": opts.model_dump(mode="json"),
                            },
                            ensure_ascii=False,
                        ),
                    ),
                )
                # Bulk insert items — one prepared statement, cheap.
                await conn.executemany(
                    """
                    INSERT INTO job_items (
                        job_id, item_index, input_json, status, retries
                    ) VALUES (?, ?, ?, 'queued', 0)
                    """,
                    [
                        (job_id, i, json.dumps(item, ensure_ascii=False))
                        for i, item in enumerate(items)
                    ],
                )
                await conn.commit()
            except Exception:
                await conn.rollback()
                raise

        _log.info("bulk.job_created", job_id=job_id, total_items=len(items))
        if autostart:
            await self.start_job(job_id)
        return job_id

    async def start_job(self, job_id: str) -> None:
        """Kick off (or re-kick) the background processing task.

        Idempotent.  A running task is left alone; a completed task's slot
        is cleaned up and a fresh task launched.
        """
        async with self._active_lock:
            existing = self._active.get(job_id)
            if existing is not None and not existing.done():
                return
            if existing is not None:
                del self._active[job_id]
            task = asyncio.create_task(
                self._run_job(job_id), name=f"nexus.bulk.{job_id[:8]}"
            )
            self._active[job_id] = task

    async def pause_job(self, job_id: str) -> None:
        """Cancel the active task; items in flight revert to queued via recovery.

        Idempotent — if the job isn't running, this is a status-only update.
        """
        async with self._active_lock:
            task = self._active.pop(job_id, None)
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        # Ensure any orphaned running items get requeued.
        await self._revert_running_items(job_id)
        await self._update_job(job_id, status="paused")

    async def resume_job(self, job_id: str) -> None:
        """Reset status and re-kick the task."""
        await self._update_job(job_id, status="queued")
        await self.start_job(job_id)

    async def cancel_job(self, job_id: str) -> None:
        """Cancel + mark job cancelled (terminal state)."""
        async with self._active_lock:
            task = self._active.pop(job_id, None)
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        await self._update_job(
            job_id, status="cancelled", completed_at=utcnow().isoformat()
        )

    # ------------------------------------------------------------------
    # Public API — read progress + results
    # ------------------------------------------------------------------

    async def job_status(self, job_id: str) -> JobProgress:
        job = await self._get_job(job_id)
        if job is None:
            raise JobNotFoundError(job_id)

        conn = self._db.conn
        async with conn.execute(
            """
            SELECT status, COUNT(*) AS n
            FROM job_items
            WHERE job_id = ?
            GROUP BY status
            """,
            (job_id,),
        ) as cur:
            rows = await cur.fetchall()
        by_status = {row["status"]: int(row["n"]) for row in rows}

        total = int(job["total_items"] or 0)
        done = by_status.get("done", 0)
        failed = by_status.get("failed", 0)
        running = by_status.get("running", 0)
        queued = by_status.get("queued", 0)

        finished = done + failed
        ratio = finished / max(total, 1)

        # ETA — extrapolate items-per-second from elapsed and completed.
        started = _parse_iso(job["started_at"])
        eta: int | None = None
        if started and done > 0:
            elapsed = (utcnow() - started).total_seconds()
            if elapsed > 0:
                rate = done / elapsed
                remaining = total - finished
                if rate > 0 and remaining > 0:
                    eta = int(remaining / rate)

        return JobProgress(
            job_id=job_id,
            status=job["status"],
            total_items=total,
            processed_items=done,
            failed_items=failed,
            running_items=running,
            queued_items=queued,
            progress_ratio=round(ratio, 3),
            eta_seconds=eta,
            started_at=started,
            completed_at=_parse_iso(job["completed_at"]),
            kind=job["kind"],
        )

    async def job_results(
        self,
        job_id: str,
        *,
        include_failed: bool = True,
        include_queued: bool = False,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[JobItemResult]:
        """Return per-item results in ``item_index`` order."""
        clauses = ["job_id = ?"]
        params: list[Any] = [job_id]
        allowed = ["done"]
        if include_failed:
            allowed.append("failed")
        if include_queued:
            allowed.extend(["queued", "running"])
        placeholders = ", ".join(["?"] * len(allowed))
        clauses.append(f"status IN ({placeholders})")
        params.extend(allowed)

        sql = (
            f"SELECT item_index, input_json, output_json, status, error, retries "
            f"FROM job_items WHERE {' AND '.join(clauses)} "
            f"ORDER BY item_index"
        )
        if limit is not None:
            sql += " LIMIT ? OFFSET ?"
            params.extend([limit, offset])

        conn = self._db.conn
        async with conn.execute(sql, params) as cur:
            rows = await cur.fetchall()

        results: list[JobItemResult] = []
        for row in rows:
            try:
                input_data = json.loads(row["input_json"])
            except (json.JSONDecodeError, TypeError):
                input_data = {"_raw": row["input_json"]}
            output_data: dict[str, Any] | None
            if row["output_json"]:
                try:
                    output_data = json.loads(row["output_json"])
                except (json.JSONDecodeError, TypeError):
                    output_data = None
            else:
                output_data = None
            results.append(
                JobItemResult(
                    item_index=int(row["item_index"]),
                    status=row["status"],
                    input=input_data,
                    output=output_data,
                    error=row["error"],
                    retries=int(row["retries"] or 0),
                )
            )
        return results

    async def list_jobs(
        self,
        *,
        status: str | None = None,
        kind: str | None = None,
        limit: int = 20,
    ) -> list[JobSummary]:
        """Recent jobs, newest first."""
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if kind is not None:
            clauses.append("kind = ?")
            params.append(kind)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            f"SELECT job_id, kind, status, total_items, processed_items, failed_items, "
            f"created_at, started_at, completed_at "
            f"FROM jobs {where} ORDER BY created_at DESC LIMIT ?"
        )
        params.append(max(1, min(limit, 200)))

        conn = self._db.conn
        async with conn.execute(sql, params) as cur:
            rows = await cur.fetchall()

        out: list[JobSummary] = []
        for row in rows:
            out.append(
                JobSummary(
                    job_id=row["job_id"],
                    kind=row["kind"],
                    status=row["status"],
                    total_items=int(row["total_items"] or 0),
                    processed_items=int(row["processed_items"] or 0),
                    failed_items=int(row["failed_items"] or 0),
                    created_at=_parse_iso(row["created_at"]) or utcnow(),
                    started_at=_parse_iso(row["started_at"]),
                    completed_at=_parse_iso(row["completed_at"]),
                )
            )
        return out

    # ==================================================================
    # Internals — the actual processing loop
    # ==================================================================

    async def _run_job(self, job_id: str) -> None:
        """The background task body.  Never raises out of the task."""
        try:
            job = await self._get_job(job_id)
            if job is None:
                _log.warning("bulk.run_missing_job", job_id=job_id)
                return

            metadata = json.loads(job["metadata_json"] or "{}")
            instruction = metadata.get("instruction")
            try:
                opts = BulkOptions(**(metadata.get("options") or {}))
            except Exception:  # noqa: BLE001
                opts = BulkOptions()

            # Mark started (preserve original started_at on resume).
            if not job["started_at"]:
                await self._update_job(
                    job_id, status="running", started_at=utcnow().isoformat()
                )
            else:
                await self._update_job(job_id, status="running")

            queued = await self._fetch_queued_items(job_id)
            if not queued:
                await self._finalize(job_id)
                return

            sem = asyncio.Semaphore(opts.concurrency)
            stop_signal = asyncio.Event()

            async def _one(item_row: Any) -> None:
                async with sem:
                    if stop_signal.is_set():
                        return
                    ok = await self._process_item(
                        job_id=job_id,
                        item_row=item_row,
                        instruction=instruction,
                        opts=opts,
                    )
                    if not ok and opts.stop_on_failure:
                        stop_signal.set()

            try:
                await asyncio.gather(*[_one(r) for r in queued])
            except asyncio.CancelledError:
                _log.info("bulk.run_cancelled", job_id=job_id)
                await self._revert_running_items(job_id)
                await self._update_job(job_id, status="paused")
                raise

            await self._finalize(job_id)

        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            _log.error(
                "bulk.run_unexpected_error",
                job_id=job_id,
                error=str(exc)[:500],
                exc_info=True,
            )
            await self._update_job(job_id, status="failed")
        finally:
            async with self._active_lock:
                self._active.pop(job_id, None)

    async def _process_item(
        self,
        *,
        job_id: str,
        item_row: Any,
        instruction: str | None,
        opts: BulkOptions,
    ) -> bool:
        """Process one item.  Returns True on eventual success, False on failure."""
        item_index = int(item_row["item_index"])
        try:
            input_data: dict[str, Any] = json.loads(item_row["input_json"])
        except (json.JSONDecodeError, TypeError):
            input_data = {"_raw": item_row["input_json"]}

        prompt = _extract_prompt(input_data)
        system = input_data.get("system", opts.system) or instruction

        await self._update_item(job_id, item_index, status="running")

        attempt = 0
        # Total attempts = 1 + max_retries.
        while True:
            attempt += 1
            try:
                async with trace(
                    "bulk_item",
                    {
                        "job_id": job_id,
                        "item_index": item_index,
                        "attempt": attempt,
                    },
                ) as tr:
                    response = await self._pipeline.run(
                        prompt=prompt,
                        system=system,
                        task_type=opts.task_type,
                        temperature=opts.temperature,
                        max_tokens=opts.max_tokens,
                    )
                    output = {
                        "content": response.content,
                        "model_used": response.model_used,
                        "tokens_in": response.usage.tokens_in,
                        "tokens_out": response.usage.tokens_out,
                        "cost_usd": float(response.cost_usd),
                        "cached": response.cached,
                        "trace_id": tr.trace_id,
                    }
                    tr.output = {
                        "item_index": item_index,
                        "model_used": response.model_used,
                        "cost_usd": float(response.cost_usd),
                    }

                # Success — persist result + increment counter atomically.
                await self._commit_item_done(
                    job_id, item_index, output=output, retries=attempt - 1
                )
                return True

            except asyncio.CancelledError:
                # Revert to queued so resume picks it up.
                await self._update_item(job_id, item_index, status="queued")
                raise

            except Exception as exc:  # noqa: BLE001
                if attempt <= opts.max_retries:
                    delay = opts.retry_delay_seconds * attempt
                    _log.info(
                        "bulk.item_retrying",
                        job_id=job_id,
                        item_index=item_index,
                        attempt=attempt,
                        max=opts.max_retries,
                        error=str(exc)[:200],
                        delay=delay,
                    )
                    try:
                        await asyncio.sleep(delay)
                    except asyncio.CancelledError:
                        await self._update_item(job_id, item_index, status="queued")
                        raise
                    continue

                # Out of retries — mark failed.
                _log.info(
                    "bulk.item_failed",
                    job_id=job_id,
                    item_index=item_index,
                    error=str(exc)[:200],
                )
                await self._commit_item_failed(
                    job_id,
                    item_index,
                    error=str(exc)[:500],
                    retries=attempt - 1,
                )
                return False

    # ------------------------------------------------------------------
    # SQL helpers
    # ------------------------------------------------------------------

    async def _get_job(self, job_id: str) -> Any | None:
        conn = self._db.conn
        async with conn.execute(
            "SELECT * FROM jobs WHERE job_id = ?", (job_id,)
        ) as cur:
            return await cur.fetchone()

    async def _fetch_queued_items(self, job_id: str) -> list[Any]:
        conn = self._db.conn
        async with conn.execute(
            """
            SELECT id, item_index, input_json, retries
            FROM job_items
            WHERE job_id = ? AND status = 'queued'
            ORDER BY item_index
            """,
            (job_id,),
        ) as cur:
            return list(await cur.fetchall())

    async def _update_item(
        self,
        job_id: str,
        item_index: int,
        *,
        status: str,
    ) -> None:
        conn = self._db.conn
        async with self._db.write_lock:
            await conn.execute(
                "UPDATE job_items SET status = ? WHERE job_id = ? AND item_index = ?",
                (status, job_id, item_index),
            )
            await conn.commit()

    async def _commit_item_done(
        self,
        job_id: str,
        item_index: int,
        *,
        output: dict[str, Any],
        retries: int,
    ) -> None:
        """One atomic transaction: item → done, jobs.processed_items ++."""
        conn = self._db.conn
        async with self._db.write_lock:
            try:
                await conn.execute("BEGIN")
                await conn.execute(
                    """
                    UPDATE job_items
                    SET status = 'done', output_json = ?, retries = ?, error = NULL
                    WHERE job_id = ? AND item_index = ?
                    """,
                    (
                        json.dumps(output, ensure_ascii=False),
                        retries,
                        job_id,
                        item_index,
                    ),
                )
                await conn.execute(
                    "UPDATE jobs SET processed_items = processed_items + 1 WHERE job_id = ?",
                    (job_id,),
                )
                await conn.commit()
            except Exception:
                await conn.rollback()
                raise

    async def _commit_item_failed(
        self,
        job_id: str,
        item_index: int,
        *,
        error: str,
        retries: int,
    ) -> None:
        conn = self._db.conn
        async with self._db.write_lock:
            try:
                await conn.execute("BEGIN")
                await conn.execute(
                    """
                    UPDATE job_items
                    SET status = 'failed', error = ?, retries = ?
                    WHERE job_id = ? AND item_index = ?
                    """,
                    (error, retries, job_id, item_index),
                )
                await conn.execute(
                    "UPDATE jobs SET failed_items = failed_items + 1 WHERE job_id = ?",
                    (job_id,),
                )
                await conn.commit()
            except Exception:
                await conn.rollback()
                raise

    async def _update_job(
        self,
        job_id: str,
        *,
        status: str | None = None,
        started_at: str | None = None,
        completed_at: str | None = None,
    ) -> None:
        conn = self._db.conn
        assignments: list[str] = []
        params: list[Any] = []
        if status is not None:
            assignments.append("status = ?")
            params.append(status)
        if started_at is not None:
            assignments.append("started_at = ?")
            params.append(started_at)
        if completed_at is not None:
            assignments.append("completed_at = ?")
            params.append(completed_at)
        if not assignments:
            return
        params.append(job_id)
        async with self._db.write_lock:
            await conn.execute(
                f"UPDATE jobs SET {', '.join(assignments)} WHERE job_id = ?",
                params,
            )
            await conn.commit()

    async def _revert_running_items(self, job_id: str) -> int:
        """Move ``running`` items back to ``queued`` so resume can retry."""
        conn = self._db.conn
        async with self._db.write_lock:
            cur = await conn.execute(
                "UPDATE job_items SET status = 'queued' WHERE job_id = ? AND status = 'running'",
                (job_id,),
            )
            await conn.commit()
            return cur.rowcount or 0

    async def _finalize(self, job_id: str) -> None:
        """Set final status based on item outcomes."""
        conn = self._db.conn
        async with conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN status = 'done' THEN 1 ELSE 0 END)   AS done_n,
                SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) AS failed_n,
                SUM(CASE WHEN status IN ('queued', 'running') THEN 1 ELSE 0 END) AS pending_n
            FROM job_items WHERE job_id = ?
            """,
            (job_id,),
        ) as cur:
            row = await cur.fetchone()

        pending = int(row["pending_n"] or 0)
        failed = int(row["failed_n"] or 0)
        total = int(row["total"] or 0)

        if pending > 0:
            # Job ran but items remain (stop_on_failure short-circuit).
            await self._update_job(job_id, status="paused")
            return

        final_status = "done" if failed == 0 else ("done" if failed < total else "failed")
        await self._update_job(
            job_id,
            status=final_status,
            completed_at=utcnow().isoformat(),
        )
        _log.info(
            "bulk.job_finalized",
            job_id=job_id,
            status=final_status,
            done=int(row["done_n"] or 0),
            failed=failed,
        )


# =============================================================================
# Helpers
# =============================================================================


def _generate_job_id() -> str:
    """16-hex-char short hash — collision-safe at our scale."""
    return short_hash(utcnow().isoformat(), os.urandom(8).hex(), length=16)


def _extract_prompt(item: dict[str, Any]) -> str:
    """Compose the user prompt for one bulk item.

    Priority: ``item["prompt"]`` → ``item["text"]`` → JSON dump of the item.
    """
    prompt = item.get("prompt")
    if isinstance(prompt, str) and prompt:
        return prompt
    text = item.get("text")
    if isinstance(text, str) and text:
        return text
    return json.dumps(item, ensure_ascii=False)


def _parse_iso(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None
