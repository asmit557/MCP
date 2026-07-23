"""Small async concurrency primitives.

We deliberately keep this thin — ``asyncio`` and ``anyio`` already have most of
what we need.  These helpers exist so callers don't have to reinvent the same
semaphore-guarded ``gather`` pattern in every subsystem.

Design principles:

- **Cancellation propagates.**  If one task raises, either everything cancels
  (``gather_or_raise``) or errors are collected into per-item results
  (``gather_with_concurrency(..., return_exceptions=True)``).
- **No swallowed exceptions.**  Anything unexpected surfaces to the caller.
- **Bounded concurrency by default.**  Anything I/O-bound should specify a
  limit — otherwise a bulk job with 10 000 items could open 10 000 sockets.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Iterable
from typing import TypeVar

_T = TypeVar("_T")


async def gather_with_concurrency(
    limit: int,
    coros: Iterable[Awaitable[_T]],
    *,
    return_exceptions: bool = False,
) -> list[_T | BaseException]:
    """Run *coros* concurrently with at most *limit* running at any time.

    This is the workhorse for bulk operations: index N documents, ensemble N
    models, benchmark N prompts.  ``limit`` should match the resource that
    would otherwise bottleneck (network sockets, GPU memory, provider RPS).

    If ``return_exceptions=True``, per-coroutine failures land in the result
    list as ``BaseException`` instances instead of aborting the whole batch —
    the caller decides how to partition successes vs failures.
    """
    if limit < 1:
        raise ValueError(f"limit must be >= 1 (got {limit})")

    semaphore = asyncio.Semaphore(limit)

    async def _guarded(coro: Awaitable[_T]) -> _T:
        async with semaphore:
            return await coro

    return await asyncio.gather(
        *(_guarded(c) for c in coros),
        return_exceptions=return_exceptions,
    )


async def gather_or_raise(*coros: Awaitable[_T]) -> list[_T]:
    """Like ``asyncio.gather`` but re-raises the first exception immediately.

    ``asyncio.gather(*, return_exceptions=False)`` already does this — this
    wrapper exists to (a) give it a clearer name at call sites and (b) return
    a properly typed ``list[_T]`` instead of the ``list[Any]`` mypy infers.
    """
    return list(await asyncio.gather(*coros))


async def race(*coros: Awaitable[_T]) -> _T:
    """Return the result of whichever coroutine finishes first.

    All losing coroutines are cancelled.  Used by:

    - Speculative cascade (F3): fire small + large in parallel, take small if
      confident, escalate otherwise.
    - Backend failover: try primary + fallback in parallel, take whichever
      responds first if the primary is slow.

    Cancellation is best-effort — a coroutine that's already inside an I/O
    call may still complete server-side even though its result is discarded.
    """
    tasks = [asyncio.create_task(c) for c in coros]  # type: ignore[arg-type]
    try:
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for p in pending:
            p.cancel()
        # Await cancelled tasks so their exceptions are consumed cleanly.
        for p in pending:
            try:
                await p
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        return next(iter(done)).result()
    except BaseException:
        for t in tasks:
            t.cancel()
        raise
