"""Scheduled jobs (F32).

Runs registered handlers at future absolute times or on a light cron
expression.  Jobs persist to SQLite so schedules survive process
restarts; the dispatch loop wakes on the next due job or a fresh insert,
whichever comes first.

Public surface:

* :class:`Scheduler` — the async dispatcher.
* :class:`ScheduledJob` — one persisted job row.
* :class:`JobStatus` — enum: ``scheduled`` / ``running`` /
  ``completed`` / ``failed`` / ``cancelled``.
* :class:`SchedulerError` — raised on invalid input, unknown ids.

Cron syntax
-----------

Deliberately minimal — five fields (``min hour dom mon dow``) with
``*``, ``*/N``, ``a,b,c``, and ``a-b`` ranges.  Not a full crontab
implementation; enough for daily/weekly patterns without a heavy dep.
"""

from __future__ import annotations

from nexus.scheduler.cron import CronError, CronExpr, next_after
from nexus.scheduler.scheduler import (
    JobHandler,
    JobStatus,
    ScheduledJob,
    Scheduler,
    SchedulerError,
)

__all__ = [
    "CronError",
    "CronExpr",
    "JobHandler",
    "JobStatus",
    "ScheduledJob",
    "Scheduler",
    "SchedulerError",
    "next_after",
]
