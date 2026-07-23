"""Persistent async scheduler.

Job model
---------

A job has a ``kind`` (arbitrary string, mapped to a handler at register
time) and a JSON ``payload``.  It's either a one-shot ``run_at`` in the
future or a recurring ``cron_expr``.  Persisted to
``scheduled_jobs``; the dispatch loop wakes up whenever the next due job
would fire (or immediately if a fresh insert moves the deadline in).

Handlers
--------

Handlers are ``async def (payload: dict) -> dict | None``.  Register
them via :meth:`Scheduler.register_handler` before startup or before
enqueueing a job of that kind.  A missing handler at dispatch time
records ``failed`` with a helpful error and moves on (the job doesn't
crash the loop).

Recovery
--------

On startup any job in the ``running`` state from a previous process is
demoted back to ``scheduled`` — we can't tell if it completed
successfully.  Callers who need at-most-once semantics should implement
idempotency inside their handler.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Awaitable, Callable, TYPE_CHECKING

import structlog

from nexus.observability.tracing import utcnow
from nexus.scheduler.cron import CronError, CronExpr, next_after

if TYPE_CHECKING:
    from nexus.observability.traces_db import TracesDB

_log = structlog.get_logger(__name__)


JobHandler = Callable[[dict[str, Any]], Awaitable[dict[str, Any] | None]]


class JobStatus(str, Enum):
    SCHEDULED = "scheduled"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class SchedulerError(Exception):
    """Raised on invalid input, unknown ids, missing handlers."""


@dataclass(frozen=True, slots=True)
class ScheduledJob:
    id: str
    name: str
    kind: str
    payload: dict[str, Any]
    run_at: datetime | None
    cron_expr: str | None
    status: JobStatus
    created_at: datetime
    next_run_at: datetime | None
    last_run_at: datetime | None
    last_error: str | None
    run_count: int
    metadata: dict[str, Any] = field(default_factory=dict)


class Scheduler:
    """Persistent async dispatcher."""

    def __init__(
        self,
        db: "TracesDB",
        *,
        tick_interval_s: float = 1.0,
    ) -> None:
        self._db = db
        self._tick = tick_interval_s
        self._handlers: dict[str, JobHandler] = {}
        self._dispatch_task: asyncio.Task[None] | None = None
        self._wake = asyncio.Event()
        self._stopping = False

    # ------------------------------------------------------------------
    # Registration + lifecycle
    # ------------------------------------------------------------------

    def register_handler(self, kind: str, handler: JobHandler) -> None:
        if not kind:
            raise SchedulerError("kind cannot be empty")
        self._handlers[kind] = handler

    async def startup(self) -> None:
        await self._recover_running_jobs()
        self._stopping = False
        self._dispatch_task = asyncio.create_task(self._dispatch_loop())

    async def shutdown(self) -> None:
        self._stopping = True
        self._wake.set()
        task = self._dispatch_task
        self._dispatch_task = None
        if task is not None:
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass

    # ------------------------------------------------------------------
    # Enqueue
    # ------------------------------------------------------------------

    async def schedule_once(
        self,
        kind: str,
        payload: dict[str, Any],
        *,
        run_at: datetime,
        name: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ScheduledJob:
        """Enqueue a one-shot job at an absolute time."""
        if run_at.tzinfo is None:
            run_at = run_at.replace(tzinfo=timezone.utc)
        job_id = uuid.uuid4().hex[:16]
        return await self._insert(
            job_id=job_id,
            name=name or f"{kind}-{job_id}",
            kind=kind,
            payload=payload,
            run_at=run_at,
            cron_expr=None,
            next_run_at=run_at,
            metadata=metadata,
        )

    async def schedule_cron(
        self,
        kind: str,
        payload: dict[str, Any],
        *,
        cron_expr: str,
        name: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ScheduledJob:
        """Enqueue a recurring job on a cron expression."""
        try:
            parsed = CronExpr.parse(cron_expr)
        except CronError as exc:
            raise SchedulerError(f"bad cron: {exc}") from exc
        job_id = uuid.uuid4().hex[:16]
        next_at = next_after(parsed, utcnow())
        return await self._insert(
            job_id=job_id,
            name=name or f"{kind}-{job_id}",
            kind=kind,
            payload=payload,
            run_at=None,
            cron_expr=cron_expr,
            next_run_at=next_at,
            metadata=metadata,
        )

    async def cancel(self, job_id: str) -> bool:
        conn = self._db.conn
        async with self._db.write_lock:
            cur = await conn.execute(
                "UPDATE scheduled_jobs SET status = 'cancelled' "
                "WHERE id = ? AND status IN ('scheduled', 'running')",
                (job_id,),
            )
            ok = (cur.rowcount or 0) > 0
            await conn.commit()
        if ok:
            _log.info("scheduler.cancelled", id=job_id)
        return ok

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    async def list_jobs(
        self, *, status: JobStatus | None = None, limit: int = 100
    ) -> list[ScheduledJob]:
        conn = self._db.conn
        if status is not None:
            sql = (
                "SELECT * FROM scheduled_jobs WHERE status = ? "
                "ORDER BY next_run_at ASC LIMIT ?"
            )
            args: tuple[Any, ...] = (status.value, limit)
        else:
            sql = (
                "SELECT * FROM scheduled_jobs "
                "ORDER BY next_run_at ASC LIMIT ?"
            )
            args = (limit,)
        async with conn.execute(sql, args) as cur:
            rows = await cur.fetchall()
        return [_row_to_job(r) for r in rows]

    async def get(self, job_id: str) -> ScheduledJob:
        row = await self._get(job_id)
        if row is None:
            raise SchedulerError(f"unknown job {job_id!r}")
        return _row_to_job(row)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    async def _insert(
        self,
        *,
        job_id: str,
        name: str,
        kind: str,
        payload: dict[str, Any],
        run_at: datetime | None,
        cron_expr: str | None,
        next_run_at: datetime | None,
        metadata: dict[str, Any] | None,
    ) -> ScheduledJob:
        now_iso = utcnow().isoformat()
        conn = self._db.conn
        async with self._db.write_lock:
            await conn.execute(
                """
                INSERT INTO scheduled_jobs
                    (id, name, kind, payload_json, run_at, cron_expr,
                     status, created_at, next_run_at, run_count, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?, 'scheduled', ?, ?, 0, ?)
                """,
                (
                    job_id,
                    name,
                    kind,
                    json.dumps(payload),
                    run_at.isoformat() if run_at else None,
                    cron_expr,
                    now_iso,
                    next_run_at.isoformat() if next_run_at else None,
                    json.dumps(metadata or {}),
                ),
            )
            await conn.commit()
        _log.info(
            "scheduler.enqueued",
            id=job_id,
            kind=kind,
            next_run_at=next_run_at.isoformat() if next_run_at else None,
        )
        # Wake dispatcher — the new job might be due before its next tick.
        self._wake.set()
        return await self.get(job_id)

    async def _recover_running_jobs(self) -> None:
        """Demote leftover ``running`` rows back to ``scheduled``."""
        conn = self._db.conn
        async with self._db.write_lock:
            cur = await conn.execute(
                "UPDATE scheduled_jobs SET status = 'scheduled' "
                "WHERE status = 'running'"
            )
            n = cur.rowcount or 0
            await conn.commit()
        if n:
            _log.info("scheduler.recovered", jobs=n)

    async def _dispatch_loop(self) -> None:
        """Main loop: pop due jobs, run them, reschedule cron ones."""
        try:
            while not self._stopping:
                self._wake.clear()
                due = await self._due_jobs()
                for row in due:
                    if self._stopping:
                        break
                    await self._run_job(row)
                # Sleep until next deadline (or up to ``tick_interval``),
                # or wake immediately when a new job is inserted.
                sleep_s = await self._time_to_next() or self._tick
                sleep_s = max(0.05, min(sleep_s, self._tick * 10))
                try:
                    await asyncio.wait_for(
                        self._wake.wait(), timeout=sleep_s
                    )
                except asyncio.TimeoutError:
                    pass
                except asyncio.CancelledError:
                    break
        finally:
            pass

    async def _due_jobs(self) -> list[Any]:
        now_iso = utcnow().isoformat()
        conn = self._db.conn
        async with conn.execute(
            "SELECT * FROM scheduled_jobs "
            "WHERE status = 'scheduled' AND next_run_at IS NOT NULL "
            "  AND next_run_at <= ? "
            "ORDER BY next_run_at ASC LIMIT 50",
            (now_iso,),
        ) as cur:
            return list(await cur.fetchall())

    async def _time_to_next(self) -> float | None:
        conn = self._db.conn
        async with conn.execute(
            "SELECT MIN(next_run_at) AS n FROM scheduled_jobs "
            "WHERE status = 'scheduled'"
        ) as cur:
            row = await cur.fetchone()
        val = row["n"] if row else None
        if not val:
            return None
        deadline = datetime.fromisoformat(val)
        if deadline.tzinfo is None:
            deadline = deadline.replace(tzinfo=timezone.utc)
        delta = (deadline - utcnow()).total_seconds()
        return max(0.0, delta)

    async def _run_job(self, row: Any) -> None:
        job_id = row["id"]
        kind = row["kind"]
        try:
            payload = json.loads(row["payload_json"] or "{}")
            if not isinstance(payload, dict):
                payload = {}
        except (json.JSONDecodeError, TypeError):
            payload = {}
        handler = self._handlers.get(kind)
        started = utcnow().isoformat()

        conn = self._db.conn
        async with self._db.write_lock:
            await conn.execute(
                "UPDATE scheduled_jobs SET status = 'running', "
                "last_run_at = ? WHERE id = ? AND status = 'scheduled'",
                (started, job_id),
            )
            await conn.commit()

        error: str | None = None
        if handler is None:
            error = f"no handler registered for kind {kind!r}"
        else:
            try:
                await handler(payload)
            except Exception as exc:  # noqa: BLE001
                error = f"{type(exc).__name__}: {exc}"

        # Reschedule cron jobs; one-shots move to completed/failed.
        next_at: str | None = None
        new_status: JobStatus
        if row["cron_expr"]:
            try:
                parsed = CronExpr.parse(row["cron_expr"])
                nxt = next_after(parsed, utcnow())
                next_at = nxt.isoformat()
                new_status = JobStatus.SCHEDULED
            except CronError as exc:
                error = (error + " | " if error else "") + f"cron reparse failed: {exc}"
                new_status = JobStatus.FAILED
        else:
            new_status = JobStatus.FAILED if error else JobStatus.COMPLETED

        finished = utcnow().isoformat()
        async with self._db.write_lock:
            await conn.execute(
                """
                UPDATE scheduled_jobs
                   SET status = ?, last_run_at = ?, last_error = ?,
                       next_run_at = ?, run_count = run_count + 1
                 WHERE id = ?
                """,
                (new_status.value, finished, error, next_at, job_id),
            )
            await conn.commit()

        _log.info(
            "scheduler.job_done",
            id=job_id,
            kind=kind,
            status=new_status.value,
            error=error[:200] if error else None,
            next_at=next_at,
        )

    async def _get(self, job_id: str) -> Any | None:
        conn = self._db.conn
        async with conn.execute(
            "SELECT * FROM scheduled_jobs WHERE id = ?", (job_id,)
        ) as cur:
            return await cur.fetchone()


def _row_to_job(row: Any) -> ScheduledJob:
    try:
        payload = json.loads(row["payload_json"] or "{}")
        if not isinstance(payload, dict):
            payload = {}
    except (json.JSONDecodeError, TypeError):
        payload = {}
    try:
        meta = json.loads(row["metadata_json"] or "{}")
        if not isinstance(meta, dict):
            meta = {}
    except (json.JSONDecodeError, TypeError):
        meta = {}
    return ScheduledJob(
        id=row["id"],
        name=row["name"],
        kind=row["kind"],
        payload=payload,
        run_at=datetime.fromisoformat(row["run_at"]) if row["run_at"] else None,
        cron_expr=row["cron_expr"],
        status=JobStatus(row["status"]),
        created_at=datetime.fromisoformat(row["created_at"]),
        next_run_at=datetime.fromisoformat(row["next_run_at"])
        if row["next_run_at"]
        else None,
        last_run_at=datetime.fromisoformat(row["last_run_at"])
        if row["last_run_at"]
        else None,
        last_error=row["last_error"],
        run_count=int(row["run_count"] or 0),
        metadata=meta,
    )
