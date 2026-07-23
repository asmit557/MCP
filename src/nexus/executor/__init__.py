"""Bulk execution — process N items through the router pipeline.

The M2 surface is :class:`BulkExecutor` — creates jobs, runs them in the
background under bounded concurrency, checkpoints per-item state so a crash
or Ctrl-C loses at most the currently-executing items (their in-progress
state is reset to ``queued`` on next startup, so ``resume_job`` picks them
up cleanly).

Coming later:

* :class:`~nexus.executor.scheduler.Scheduler` — cron-driven job triggers (F32).
* :class:`~nexus.executor.stream_ingest.StreamIngester` — RSS/webhook feeds (F36).
* :class:`~nexus.executor.notifications.NotificationTriage` — ntfy escalation (F31, F59).

All of them build on the same jobs/job_items schema plus this executor.
"""

from __future__ import annotations

from nexus.executor.bulk import (
    BulkExecutor,
    BulkOptions,
    JobItemResult,
    JobNotFoundError,
    JobProgress,
    JobSummary,
)

__all__ = [
    "BulkExecutor",
    "BulkOptions",
    "JobItemResult",
    "JobNotFoundError",
    "JobProgress",
    "JobSummary",
]
