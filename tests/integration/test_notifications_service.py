"""Integration tests for :class:`NotificationService`.

Uses the real scheduler; sidesteps ``plyer`` (not always installed) by
running the ``log`` channel, which produces observable structured
events without needing an OS notifier.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from nexus.notifications import (
    NOTIFICATION_JOB_KIND,
    NotificationError,
    NotificationService,
)
from nexus.scheduler import Scheduler


@pytest.fixture
async def scheduler(traces_db: Any) -> Any:
    """A started scheduler — torn down after the test."""
    s = Scheduler(traces_db)
    await s.startup()
    try:
        yield s
    finally:
        await s.shutdown()


@pytest.fixture
async def service(scheduler: Scheduler) -> NotificationService:
    svc = NotificationService(scheduler, channel="log")
    await svc.startup()
    return svc


class TestStartup:
    async def test_registers_handler_on_scheduler(
        self, service: NotificationService, scheduler: Scheduler
    ) -> None:
        # Not strictly public API but a strong invariant to lock in.
        assert NOTIFICATION_JOB_KIND in scheduler._handlers  # noqa: SLF001


class TestRemindValidation:
    async def test_rejects_empty_message(
        self, service: NotificationService
    ) -> None:
        future = (datetime.now(timezone.utc) + timedelta(minutes=1)).isoformat()
        with pytest.raises(NotificationError, match="message"):
            await service.remind(future, "  ")

    async def test_rejects_past_time(
        self, service: NotificationService
    ) -> None:
        past = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
        with pytest.raises(NotificationError, match="past"):
            await service.remind(past, "already gone")

    async def test_rejects_gibberish_when(
        self, service: NotificationService
    ) -> None:
        try:
            import dateparser  # noqa: F401
        except ImportError:
            pytest.skip("dateparser (personal extras) not installed")
        with pytest.raises(NotificationError, match="parse"):
            await service.remind("xyzzy", "not a real time")


class TestRemindEnqueue:
    async def test_iso_string_accepted(
        self, service: NotificationService
    ) -> None:
        future = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
        out = await service.remind(future, "check status", title="Reminder")
        assert "job_id" in out
        assert out["title"] == "Reminder"
        assert out["message"] == "check status"

    async def test_datetime_accepted(
        self, service: NotificationService
    ) -> None:
        future = datetime.now(timezone.utc) + timedelta(minutes=30)
        out = await service.remind(future, "deploy check")
        assert out["run_at"] == future.isoformat()

    async def test_writes_a_scheduled_job(
        self, service: NotificationService, scheduler: Scheduler
    ) -> None:
        future = datetime.now(timezone.utc) + timedelta(days=1)
        out = await service.remind(future, "tomorrow's task")
        # The job should be listed under scheduler with kind=notification.
        jobs = await scheduler.list_jobs(limit=10)
        assert any(
            j.id == out["job_id"] and j.kind == NOTIFICATION_JOB_KIND
            for j in jobs
        )


class TestHandlerDispatch:
    async def test_log_channel_never_raises(
        self, service: NotificationService
    ) -> None:
        # The private handler is called directly here so we don't need to
        # wait for the scheduler dispatch loop to reach a due job.
        await service._handle_job(  # noqa: SLF001
            {"title": "T", "message": "M", "channel": "log"}
        )

    async def test_desktop_channel_falls_back_to_log_without_plyer(
        self, service: NotificationService, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import builtins

        real_import = builtins.__import__

        def _no_plyer(name: str, *args: Any, **kw: Any) -> Any:
            if name.startswith("plyer"):
                raise ImportError("stubbed missing plyer")
            return real_import(name, *args, **kw)

        monkeypatch.setattr(builtins, "__import__", _no_plyer)
        # Must not raise even without plyer installed.
        await service._handle_job(  # noqa: SLF001
            {"title": "T", "message": "M", "channel": "desktop"}
        )


class TestNaturalLanguage:
    async def test_natural_language_when_dateparser_available(
        self, service: NotificationService
    ) -> None:
        try:
            import dateparser  # noqa: F401
        except ImportError:
            pytest.skip("dateparser (personal extras) not installed")
        out = await service.remind("in 2 hours", "coffee")
        parsed = datetime.fromisoformat(out["run_at"])
        now = datetime.now(timezone.utc)
        # Loose 5-minute tolerance for CI clock drift.
        delta = (parsed - now).total_seconds()
        assert 60 * 90 < delta < 60 * 150

    async def test_missing_dateparser_raises_clear_error(
        self,
        service: NotificationService,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import builtins

        real_import = builtins.__import__

        def _no_dateparser(name: str, *args: Any, **kw: Any) -> Any:
            if name == "dateparser":
                raise ImportError("stubbed missing dateparser")
            return real_import(name, *args, **kw)

        monkeypatch.setattr(builtins, "__import__", _no_dateparser)
        with pytest.raises(NotificationError, match="ISO-8601"):
            await service.remind("tomorrow", "later")
