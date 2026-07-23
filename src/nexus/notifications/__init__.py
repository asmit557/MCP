"""Scheduled follow-ups + OS notifications.

Public API::

    from nexus.notifications import NotificationService, NotificationError

The service piggy-backs on :class:`nexus.scheduler.Scheduler` — no
new persistence layer is introduced; a reminder is just a scheduled
job of kind ``notification``.
"""

from __future__ import annotations

from nexus.notifications.service import (
    NOTIFICATION_JOB_KIND,
    NotificationError,
    NotificationRequest,
    NotificationService,
)

__all__ = [
    "NOTIFICATION_JOB_KIND",
    "NotificationError",
    "NotificationRequest",
    "NotificationService",
]
