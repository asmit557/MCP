"""Exponential-backoff retry with jitter for async operations.

Every backend call in Nexus goes through this.  Rationale: cloud providers
throttle unpredictably (429s, transient 500s, connection resets), and *local*
providers occasionally return "model is loading" 5xx while Ollama swaps
weights.  Almost all of these self-heal within a second or two — so a single
retry saves a request from turning into a user-visible failure.

Design choices:

- **Full jitter** (not just decorrelated).  Prevents thundering-herd on
  cloud recovery.
- **Retriable set is explicit.**  We only retry what looks transient; we do
  NOT retry 4xx auth errors or schema-validation failures.
- **Bounded** — always ``max_attempts`` (default 3, so 2 retries) and
  ``max_delay`` (default 8 s) — never open-ended.
- **Structured log per retry** — the observability layer picks these up.
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable
from functools import wraps
from typing import TypeVar

import structlog

_T = TypeVar("_T")
_log = structlog.get_logger(__name__)


class NonRetriableError(Exception):
    """Raise this from within a retried callable to abort immediately.

    Backend adapters raise this for auth failures, schema errors, and other
    "will never succeed on retry" cases so the retry loop stops trying.
    """


# Sentinel for callers who want the retry loop to honour a ``Retry-After``
# hint provided by the provider (typically on a 429).  Any exception that
# exposes a ``retry_after`` attribute — either float seconds or a datetime
# — will be picked up automatically.
_RETRY_AFTER_ATTR = "retry_after"


def _extract_retry_after(exc: BaseException) -> float | None:
    """Return the provider-suggested backoff in seconds, or ``None``.

    Accepts either an integer/float seconds value or an aware
    :class:`datetime.datetime` (RFC 7231 HTTP-date form).  Malformed
    or past-timestamp values are ignored.
    """
    raw = getattr(exc, _RETRY_AFTER_ATTR, None)
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return max(0.0, float(raw))
    try:
        from datetime import datetime, timezone

        if isinstance(raw, datetime):
            now = datetime.now(raw.tzinfo or timezone.utc)
            delta = (raw - now).total_seconds()
            return max(0.0, delta)
    except Exception:  # noqa: BLE001
        pass
    return None


async def retry_async(
    fn: Callable[[], Awaitable[_T]],
    *,
    max_attempts: int = 3,
    base_delay: float = 0.5,
    max_delay: float = 8.0,
    jitter: bool = True,
    retriable: tuple[type[BaseException], ...] = (Exception,),
    context: str | None = None,
    respect_retry_after: bool = True,
) -> _T:
    """Retry a zero-arg async callable with exponential backoff + jitter.

    Delay for attempt *n* (starting at 1):

        raw = base_delay * 2**(n-1)
        capped = min(raw, max_delay)
        actual = uniform(0, capped) if jitter else capped

    So with defaults: 0.5 → 1.0 → 2.0 (all randomised down to [0, cap]).

    When ``respect_retry_after`` is set and the caught exception exposes a
    ``retry_after`` attribute (float seconds or aware datetime), we use
    ``max(computed_delay, retry_after)`` instead so a provider-supplied hint
    always wins — a 429 that says "wait 30s" won't be nudged to 2 s by the
    exponential schedule.  Still capped by :math:`2 \\times max\\_delay` to
    keep a misbehaving provider from stalling the process forever.

    Raises :class:`NonRetriableError` immediately (doesn't retry).  Raises the
    last transient exception if ``max_attempts`` is exhausted.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")

    last_exc: BaseException | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return await fn()
        except NonRetriableError:
            raise
        except retriable as exc:
            last_exc = exc
            if attempt == max_attempts:
                break
            raw = base_delay * (2 ** (attempt - 1))
            capped = min(raw, max_delay)
            delay = random.uniform(0, capped) if jitter else capped
            retry_after: float | None = None
            if respect_retry_after:
                retry_after = _extract_retry_after(exc)
                if retry_after is not None:
                    # Provider hint wins.  Bound at 2× max_delay so a
                    # runaway "Retry-After: 3600" doesn't stall Nexus.
                    delay = min(max(delay, retry_after), max_delay * 2)
            _log.warning(
                "retry.transient_error",
                context=context,
                attempt=attempt,
                max_attempts=max_attempts,
                sleep_seconds=round(delay, 3),
                retry_after_seconds=(
                    round(retry_after, 3) if retry_after is not None else None
                ),
                error_type=type(exc).__name__,
                error=str(exc)[:200],
            )
            await asyncio.sleep(delay)

    assert last_exc is not None  # loop must have raised at least once
    raise last_exc


def with_retry(
    *,
    max_attempts: int = 3,
    base_delay: float = 0.5,
    max_delay: float = 8.0,
    jitter: bool = True,
    retriable: tuple[type[BaseException], ...] = (Exception,),
) -> Callable[[Callable[..., Awaitable[_T]]], Callable[..., Awaitable[_T]]]:
    """Decorator form of :func:`retry_async`.

    Usage::

        @with_retry(max_attempts=5, retriable=(httpx.HTTPStatusError,))
        async def call_provider(...): ...
    """

    def decorator(fn: Callable[..., Awaitable[_T]]) -> Callable[..., Awaitable[_T]]:
        @wraps(fn)
        async def wrapper(*args: object, **kwargs: object) -> _T:
            return await retry_async(
                lambda: fn(*args, **kwargs),
                max_attempts=max_attempts,
                base_delay=base_delay,
                max_delay=max_delay,
                jitter=jitter,
                retriable=retriable,
                context=fn.__qualname__,
            )

        return wrapper

    return decorator
