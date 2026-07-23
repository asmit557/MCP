"""Error formatting + Retry-After parser + retry loop (M6 polish)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from nexus.backends.base import (
    BackendAuthError,
    BackendBadRequestError,
    BackendError,
    BackendRateLimitError,
    BackendUnavailableError,
)
from nexus.utils.errors import format_error, parse_retry_after
from nexus.utils.retry import (
    NonRetriableError,
    _extract_retry_after,
    retry_async,
)


# =============================================================================
# Retry-After parser
# =============================================================================


class TestParseRetryAfter:
    def test_none_returns_none(self) -> None:
        assert parse_retry_after(None) is None

    def test_empty_returns_none(self) -> None:
        assert parse_retry_after("") is None
        assert parse_retry_after("   ") is None

    @pytest.mark.parametrize(
        "value,expected",
        [("30", 30.0), ("0.5", 0.5), ("120", 120.0)],
    )
    def test_integer_seconds(self, value: str, expected: float) -> None:
        assert parse_retry_after(value) == expected

    def test_negative_seconds_clamped_to_zero(self) -> None:
        assert parse_retry_after("-5") == 0.0

    def test_http_date(self) -> None:
        # A date ~60 seconds in the future.
        future = datetime.now(timezone.utc) + timedelta(seconds=60)
        # RFC 7231 format.
        header = future.strftime("%a, %d %b %Y %H:%M:%S GMT")
        got = parse_retry_after(header)
        assert got is not None
        # Allow 2 s slack for clock drift between the two ``now`` calls.
        assert 55 <= got <= 65

    def test_past_http_date_clamped_to_zero(self) -> None:
        past = datetime.now(timezone.utc) - timedelta(hours=1)
        header = past.strftime("%a, %d %b %Y %H:%M:%S GMT")
        assert parse_retry_after(header) == 0.0

    def test_garbage_returns_none(self) -> None:
        assert parse_retry_after("nonsense value") is None


# =============================================================================
# BackendError hint / retry_after
# =============================================================================


class TestBackendErrors:
    def test_hint_defaults_to_none(self) -> None:
        exc = BackendUnavailableError("x", backend="openai")
        assert exc.hint is None

    def test_hint_populated(self) -> None:
        exc = BackendAuthError("x", backend="openai", hint="set OPENAI_API_KEY")
        assert exc.hint == "set OPENAI_API_KEY"

    def test_rate_limit_carries_retry_after(self) -> None:
        exc = BackendRateLimitError(
            "throttled", backend="groq", retry_after=12.5, hint="wait"
        )
        assert exc.retry_after == 12.5
        assert exc.hint == "wait"

    def test_rate_limit_retry_after_defaults_to_none(self) -> None:
        exc = BackendRateLimitError("throttled", backend="groq")
        assert exc.retry_after is None

    def test_backend_and_model_context_preserved(self) -> None:
        exc = BackendBadRequestError(
            "bad", backend="openai", model="gpt-4o", hint="check model name"
        )
        assert exc.backend == "openai"
        assert exc.model == "gpt-4o"
        assert exc.hint == "check model name"


# =============================================================================
# format_error renderer
# =============================================================================


class TestFormatError:
    def test_generic_exception(self) -> None:
        got = format_error(ValueError("something bad"))
        assert got == "ValueError: something bad"

    def test_backend_error_appends_hint_and_context(self) -> None:
        exc = BackendAuthError(
            "openai: auth failed (401)",
            backend="openai",
            model="gpt-4o",
            hint="set $OPENAI_API_KEY in ~/.nexus/.env or export it",
        )
        got = format_error(exc)
        lines = got.splitlines()
        assert lines[0].startswith("BackendAuthError: openai: auth failed")
        assert any("hint: set $OPENAI_API_KEY" in ln for ln in lines)
        assert any("backend: openai" in ln and "model: gpt-4o" in ln for ln in lines)

    def test_rate_limit_surfaces_retry_after(self) -> None:
        exc = BackendRateLimitError(
            "throttled", backend="anthropic", retry_after=30.0, hint="wait"
        )
        got = format_error(exc)
        assert "retry_after: 30s" in got
        assert "hint: wait" in got

    def test_include_hint_false_hides_it(self) -> None:
        exc = BackendAuthError("x", backend="openai", hint="don't show me")
        got = format_error(exc, include_hint=False)
        assert "don't show me" not in got

    def test_long_message_truncated(self) -> None:
        msg = "x" * 500
        got = format_error(ValueError(msg))
        # Ellipsis appended when body exceeds 400 chars.
        assert got.endswith("…")
        assert len(got) < 500

    def test_multiline_message_flattened(self) -> None:
        got = format_error(ValueError("line one\nline two"))
        # First line: header combined with body.  Multi-line messages
        # should not create phantom line breaks in the header.
        assert got.splitlines()[0] == "ValueError: line one line two"

    def test_never_raises(self) -> None:
        class Broken:
            def __str__(self) -> str:
                raise RuntimeError("bad __str__")

        class BrokenExc(Exception):
            def __init__(self) -> None:
                self.args = (Broken(),)

        # ``format_error`` must return SOMETHING, not raise.
        got = format_error(BrokenExc())
        assert isinstance(got, str)
        assert got  # non-empty


# =============================================================================
# retry_async respects Retry-After
# =============================================================================


class TestRetryHonoursRetryAfter:
    async def test_extract_seconds(self) -> None:
        exc = RuntimeError("x")
        exc.retry_after = 5.0  # type: ignore[attr-defined]
        assert _extract_retry_after(exc) == 5.0

    async def test_extract_datetime(self) -> None:
        exc = RuntimeError("x")
        exc.retry_after = datetime.now(timezone.utc) + timedelta(seconds=10)  # type: ignore[attr-defined]
        got = _extract_retry_after(exc)
        assert got is not None
        assert 8 <= got <= 12

    async def test_extract_missing_returns_none(self) -> None:
        assert _extract_retry_after(RuntimeError("no attr")) is None

    async def test_retry_after_overrides_computed_delay(self) -> None:
        """A provider-supplied 0.05 s hint should beat the 0.5 s base delay."""
        calls = 0
        recorded_sleeps: list[float] = []

        # Patch asyncio.sleep so we can observe the delay without waiting.
        real_sleep = asyncio.sleep

        async def spy_sleep(seconds: float) -> None:
            recorded_sleeps.append(seconds)
            await real_sleep(0)

        exc = BackendRateLimitError(
            "throttled", backend="groq", retry_after=0.05
        )

        async def flaky() -> str:
            nonlocal calls
            calls += 1
            if calls < 2:
                raise exc
            return "ok"

        try:
            asyncio.sleep = spy_sleep  # type: ignore[assignment]
            result = await retry_async(
                flaky,
                max_attempts=3,
                base_delay=0.5,
                jitter=False,
                retriable=(BackendRateLimitError,),
            )
        finally:
            asyncio.sleep = real_sleep  # type: ignore[assignment]

        assert result == "ok"
        # First (and only) retry sleep should be >= 0.05 (the hint).
        assert recorded_sleeps
        assert recorded_sleeps[0] >= 0.05

    async def test_respect_retry_after_false_ignores_hint(self) -> None:
        recorded_sleeps: list[float] = []
        real_sleep = asyncio.sleep

        async def spy_sleep(seconds: float) -> None:
            recorded_sleeps.append(seconds)
            await real_sleep(0)

        exc = BackendRateLimitError(
            "throttled", backend="groq", retry_after=999.0
        )
        calls = 0

        async def flaky() -> str:
            nonlocal calls
            calls += 1
            if calls < 2:
                raise exc
            return "ok"

        try:
            asyncio.sleep = spy_sleep  # type: ignore[assignment]
            result = await retry_async(
                flaky,
                max_attempts=3,
                base_delay=0.1,
                max_delay=0.5,
                jitter=False,
                retriable=(BackendRateLimitError,),
                respect_retry_after=False,
            )
        finally:
            asyncio.sleep = real_sleep  # type: ignore[assignment]

        assert result == "ok"
        # With respect_retry_after=False the sleep must be the computed
        # 0.1 s, NOT the 999 s hint.
        assert recorded_sleeps[0] < 1.0
