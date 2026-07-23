"""Scheduled follow-ups + OS notifications.

The service is a thin adapter over :class:`nexus.scheduler.Scheduler`:

* On startup, it registers a handler for the ``notification`` job kind.
* On dispatch, the handler pops the payload's ``title`` + ``message``
  and pushes them to the configured channel (desktop / log / webhook).

The scheduler already handles persistence, retries, and cron — we're
just filling in what happens when a job of kind ``notification`` fires.
That means ``remind("in 30 minutes", "check deploy")`` costs one row in
``scheduled_jobs`` and zero new tables.

Channels
--------

* **desktop** — ``plyer.notification.notify`` when the optional
  ``[personal]`` extras are installed.  Falls back to ``log`` if
  ``plyer`` isn't importable, with a warning.
* **log** — writes a structured log entry at ``info`` level.  Useful in
  headless deploys and in tests.
* **webhook** — POSTs a JSON body to ``notifications.webhook_url`` via
  ``httpx``.  Kept minimal — auth, retries, and template shaping are
  out of scope for the first cut.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

import structlog

_log = structlog.get_logger(__name__)


NOTIFICATION_JOB_KIND = "notification"
"""Handler key registered on the scheduler.  Kept as a module-level
constant so tests and other subsystems can enqueue notifications
without importing the service."""


if TYPE_CHECKING:
    from nexus.scheduler import Scheduler


@dataclass(frozen=True, slots=True)
class NotificationRequest:
    """Shape for a ``remind()`` invocation before it's enqueued."""

    when: datetime
    message: str
    title: str
    channel: str


class NotificationError(Exception):
    """Raised for validation errors surfaced to MCP tool callers."""


class NotificationService:
    """Coordinates the ``notification`` handler + the ``remind`` API."""

    def __init__(
        self,
        scheduler: "Scheduler",
        *,
        channel: str = "desktop",
        webhook_url: str | None = None,
    ) -> None:
        self._scheduler = scheduler
        self._channel = channel
        self._webhook_url = webhook_url

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def startup(self) -> None:
        """Register the notification handler on the shared scheduler."""
        self._scheduler.register_handler(NOTIFICATION_JOB_KIND, self._handle_job)
        _log.info("notifications.ready", channel=self._channel)

    # ------------------------------------------------------------------
    # Enqueue
    # ------------------------------------------------------------------

    async def remind(
        self,
        when: str | datetime,
        message: str,
        *,
        title: str = "Nexus reminder",
    ) -> dict[str, Any]:
        """Schedule a one-shot notification.

        ``when`` accepts either a ``datetime`` or a human string that
        :mod:`dateparser` can handle ("tomorrow 9am", "in 2 hours",
        "next Monday").  Missing or past times raise
        :class:`NotificationError` — the scheduler doesn't try to catch
        up on missed reminders.
        """
        clean_message = (message or "").strip()
        if not clean_message:
            raise NotificationError("message is required")

        run_at = _parse_when(when)
        now = datetime.now(timezone.utc)
        if run_at < now:
            raise NotificationError(
                f"scheduled time is in the past: {run_at.isoformat()}"
            )

        job = await self._scheduler.schedule_once(
            NOTIFICATION_JOB_KIND,
            payload={
                "title": title,
                "message": clean_message,
                "channel": self._channel,
            },
            run_at=run_at,
            name=f"reminder:{run_at.isoformat()}",
        )
        _log.info(
            "notifications.enqueued",
            job_id=job.id,
            run_at=run_at.isoformat(),
            channel=self._channel,
        )
        return {
            "job_id": job.id,
            "run_at": run_at.isoformat(),
            "channel": self._channel,
            "title": title,
            "message": clean_message,
        }

    # ------------------------------------------------------------------
    # Handler (invoked by the scheduler dispatch loop)
    # ------------------------------------------------------------------

    async def _handle_job(self, payload: dict[str, Any]) -> None:
        """Dispatch a single ``notification`` job to the configured channel."""
        title = str(payload.get("title") or "Nexus reminder")
        message = str(payload.get("message") or "")
        channel = str(payload.get("channel") or self._channel)

        if channel == "desktop":
            await self._notify_desktop(title, message)
        elif channel == "webhook":
            await self._notify_webhook(title, message)
        else:
            # ``log`` (or unknown value) — fall through to the log path.
            _log.info("notifications.fire", channel=channel, title=title, message=message)

    async def _notify_desktop(self, title: str, message: str) -> None:
        """Best-effort OS notification via ``plyer``."""
        try:
            from plyer import notification as _plyer_notify  # type: ignore
        except ImportError:
            _log.info(
                "notifications.fire_fallback_log",
                title=title,
                message=message,
                reason="plyer not installed",
            )
            return
        try:
            _plyer_notify.notify(
                title=title,
                message=message,
                app_name="Nexus",
                timeout=10,
            )
            _log.info("notifications.fire_desktop", title=title)
        except Exception as exc:  # noqa: BLE001
            _log.warning(
                "notifications.desktop_failed",
                error=str(exc),
                title=title,
                message=message,
            )

    async def _notify_webhook(self, title: str, message: str) -> None:
        """POST ``{title, message, timestamp}`` to the configured URL."""
        if not self._webhook_url:
            _log.warning(
                "notifications.webhook_missing_url",
                title=title,
                message=message,
            )
            return
        try:
            import httpx

            async with httpx.AsyncClient(timeout=5.0) as client:
                r = await client.post(
                    self._webhook_url,
                    json={
                        "title": title,
                        "message": message,
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    },
                )
            _log.info(
                "notifications.fire_webhook",
                title=title,
                status=r.status_code,
            )
        except Exception as exc:  # noqa: BLE001
            _log.warning(
                "notifications.webhook_failed",
                error=str(exc),
                title=title,
            )


# ---------------------------------------------------------------------------
# Time parsing
# ---------------------------------------------------------------------------


def _parse_when(when: str | datetime) -> datetime:
    """``when`` → aware :class:`datetime`.

    Order of attempts:

    1. Already a :class:`datetime` — normalise to UTC-aware and return.
    2. ISO-8601 string — cheap ``fromisoformat`` path first.
    3. Natural language — ``dateparser`` (optional dep).  Missing dep or
       unparseable text raises :class:`NotificationError`.
    """
    if isinstance(when, datetime):
        return when if when.tzinfo else when.replace(tzinfo=timezone.utc)

    if not isinstance(when, str):
        raise NotificationError(f"when must be a datetime or string, got {type(when).__name__}")
    text = when.strip()
    if not text:
        raise NotificationError("when is empty")

    # Try ISO first — cheap and dependency-free.
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    except ValueError:
        pass

    # Fall back to dateparser for natural language.
    try:
        import dateparser  # type: ignore
    except ImportError as exc:
        raise NotificationError(
            "natural-language time parsing requires the [personal] extras "
            '(pip install "nexus-mcp[personal]"), '
            "or pass an ISO-8601 timestamp"
        ) from exc

    parsed = dateparser.parse(
        text,
        settings={
            "TIMEZONE": "UTC",
            "RETURN_AS_TIMEZONE_AWARE": True,
            "PREFER_DATES_FROM": "future",
        },
    )
    if parsed is None:
        raise NotificationError(f"could not parse time expression: {when!r}")
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


__all__ = [
    "NOTIFICATION_JOB_KIND",
    "NotificationError",
    "NotificationRequest",
    "NotificationService",
]
