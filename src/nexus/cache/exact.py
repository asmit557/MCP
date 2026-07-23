"""Exact-match cache — SHA-256(request) → cached response.

Semantics
---------

A cache hit is served **only when every parameter that could affect the
output matches**.  Change the temperature, add a stop token, tweak the
system prompt — different key, cache miss.  This is the safe default; we
never want the cache to return a "close enough" answer silently.

The canonical hash is computed by :func:`nexus.utils.hashing.cache_key`,
which already includes ``messages``, ``model``, ``system``, ``temperature``,
``max_tokens``, ``top_p``, ``stop``, ``response_format`` and ``tools``.  If
we add a new parameter to :class:`GenerationRequest` that affects the output
— **it must also be added to** ``cache_key`` **or we serve wrong answers.**

Storage
-------

One row per unique key in the ``cache_exact`` SQLite table.  Rows include:

* Full response as JSON (``raw`` field stripped before storage — too noisy).
* Hit counter + last-hit timestamp for analytics ("what does this user re-ask?").
* Optional ``expires_at`` — derived from ``ttl_hours`` at store time.  Lookup
  ignores expired rows without deleting them; a periodic
  :meth:`sweep_expired` compacts the table.

Concurrency
-----------

Writes serialised via the :class:`TracesDB` shared write lock.  Reads run
concurrently with each other and with writes (SQLite WAL).  The ``UPDATE
cache_exact SET hit_count = ... WHERE hash = ?`` on hit takes the write lock
too — this is a small cost paid on the fast path, worth it for accurate hit
tracking.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import Any

import structlog

from nexus.backends.base import GenerationRequest, GenerationResponse, TokenUsage
from nexus.observability.traces_db import TracesDB
from nexus.observability.tracing import utcnow
from nexus.utils.hashing import cache_key

_log = structlog.get_logger(__name__)


class ExactCache:
    """One SHA-256 lookup layer over ``cache_exact``."""

    def __init__(self, db: TracesDB, *, ttl_hours: int = 168) -> None:
        self._db = db
        self._ttl_hours = ttl_hours

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def lookup(self, request: GenerationRequest) -> GenerationResponse | None:
        """Return the cached response if present + not expired, else ``None``.

        A hit updates ``hit_count`` + ``last_hit_at`` before returning.  Errors
        during that update are logged but do not fail the hit — a stale hit
        counter is better than turning a cache hit into a cache miss.
        """
        key = _key_for(request)
        now = utcnow()

        row = await self._fetch_row(key)
        if row is None:
            return None

        # Expiry check — we don't delete expired rows on read (deletion
        # requires the write lock; reads should stay fast).  ``sweep_expired``
        # handles cleanup.
        expires_at = _parse_iso(row["expires_at"])
        if expires_at is not None and expires_at < now:
            return None

        try:
            response = _row_to_response(row, now=now)
        except Exception as exc:  # noqa: BLE001
            # Corrupt cached row — log + treat as miss.  Don't crash the
            # request just because our cache table has bad data.
            _log.warning(
                "cache.exact.decode_failed",
                key=key[:16],
                error=str(exc),
            )
            return None

        # Fire-and-forget hit tracking.  Awaited so the write races before
        # the response ships, but exceptions swallowed.
        try:
            await self._record_hit(key, now)
        except Exception as exc:  # noqa: BLE001
            _log.warning("cache.exact.hit_tracking_failed", error=str(exc))

        return response

    async def store(
        self,
        request: GenerationRequest,
        response: GenerationResponse,
    ) -> None:
        """Insert (or replace) the response under its canonical key.

        Skipped when:

        * The response is already a cache hit (``response.cached=True``) —
          re-caching a hit is a no-op that costs a write.
        * The response finished in error — we cache successful outputs only.
        * ``ttl_hours == 0`` and expiry semantics don't apply — actually we
          treat 0 as "never expire".  Users who want no caching should
          disable the layer via config.
        """
        if response.cached:
            return
        if response.finish_reason == "error":
            return

        key = _key_for(request)
        now = utcnow()
        expires_at = (
            now + timedelta(hours=self._ttl_hours) if self._ttl_hours > 0 else None
        )

        response_json = _response_to_json(response)
        display_prompt = _extract_display_prompt(request)

        conn = self._db.conn
        async with self._db.write_lock:
            try:
                await conn.execute(
                    """
                    INSERT OR REPLACE INTO cache_exact (
                        hash, prompt, system, model, response,
                        tokens_in, tokens_out, created_at, expires_at,
                        hit_count, last_hit_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, NULL)
                    """,
                    (
                        key,
                        display_prompt,
                        request.system,
                        response.model_used,
                        response_json,
                        response.usage.tokens_in,
                        response.usage.tokens_out,
                        now.isoformat(),
                        expires_at.isoformat() if expires_at else None,
                    ),
                )
                await conn.commit()
            except Exception as exc:  # noqa: BLE001
                await conn.rollback()
                _log.warning("cache.exact.store_failed", error=str(exc))

    # ------------------------------------------------------------------
    # Analytics + maintenance
    # ------------------------------------------------------------------

    async def stats(self) -> dict[str, Any]:
        """Aggregate counters for the ``cache_stats`` MCP tool + dashboard."""
        conn = self._db.conn
        async with conn.execute(
            """
            SELECT
                COUNT(*)                                             AS entries,
                COALESCE(SUM(hit_count), 0)                          AS total_hits,
                COALESCE(SUM(tokens_in + tokens_out), 0)             AS total_tokens_cached,
                COUNT(CASE WHEN expires_at IS NOT NULL
                            AND expires_at < ? THEN 1 END)           AS expired_entries,
                COUNT(DISTINCT model)                                AS distinct_models
            FROM cache_exact
            """,
            (utcnow().isoformat(),),
        ) as cur:
            row = await cur.fetchone()
        if row is None:
            return {
                "entries": 0,
                "total_hits": 0,
                "total_tokens_cached": 0,
                "expired_entries": 0,
                "distinct_models": 0,
            }
        return {k: row[k] for k in row.keys()}

    async def clear(self, *, scope: str = "all") -> int:
        """Delete cache entries and return the row count.

        ``scope`` values:

        * ``"all"`` — nuke the whole table.
        * ``"expired"`` — delete only rows whose ``expires_at`` is in the past.
        * anything else — treated as a qualified model string; deletes rows
          for that model only.
        """
        conn = self._db.conn
        async with self._db.write_lock:
            if scope == "all":
                cur = await conn.execute("DELETE FROM cache_exact")
            elif scope == "expired":
                cur = await conn.execute(
                    "DELETE FROM cache_exact WHERE expires_at IS NOT NULL AND expires_at < ?",
                    (utcnow().isoformat(),),
                )
            else:
                cur = await conn.execute(
                    "DELETE FROM cache_exact WHERE model = ?",
                    (scope,),
                )
            deleted = cur.rowcount or 0
            await conn.commit()
        _log.info("cache.exact.cleared", scope=scope, deleted=deleted)
        return deleted

    async def sweep_expired(self) -> int:
        """Convenience wrapper around ``clear(scope="expired")``.

        Intended to be called by the scheduler at low-traffic intervals (M4)
        or manually via a maintenance tool.
        """
        return await self.clear(scope="expired")

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    async def _fetch_row(self, key: str) -> Any | None:
        conn = self._db.conn
        async with conn.execute(
            "SELECT * FROM cache_exact WHERE hash = ?",
            (key,),
        ) as cur:
            return await cur.fetchone()

    async def _record_hit(self, key: str, now: datetime) -> None:
        conn = self._db.conn
        async with self._db.write_lock:
            await conn.execute(
                "UPDATE cache_exact SET hit_count = hit_count + 1, last_hit_at = ? WHERE hash = ?",
                (now.isoformat(), key),
            )
            await conn.commit()


# =============================================================================
# Helpers
# =============================================================================


def _key_for(request: GenerationRequest) -> str:
    """Compute the canonical cache key for a request.

    We feed :func:`cache_key` the dict form of every field that materially
    affects the output.  Anything omitted here would let two semantically
    different requests share a cache slot — the fastest way to introduce a
    silent correctness bug.
    """
    return cache_key(
        messages=[m.model_dump() for m in request.messages],
        model=request.model,
        system=request.system,
        temperature=request.temperature,
        max_tokens=request.max_tokens,
        top_p=request.top_p,
        stop=list(request.stop) if request.stop else None,
        response_format=request.response_format.model_dump() if request.response_format else None,
        tools=[t.model_dump() for t in request.tools] if request.tools else None,
    )


def _response_to_json(response: GenerationResponse) -> str:
    """Serialise a response for storage.  ``raw`` is stripped — too noisy."""
    dumped = response.model_dump(mode="json")
    dumped["raw"] = None
    # ``trace_id`` belongs to the trace that generated the row, not the trace
    # serving from cache.  Blank it here; the lookup fills the current one.
    dumped["trace_id"] = None
    return json.dumps(dumped, ensure_ascii=False)


def _row_to_response(row: Any, *, now: datetime) -> GenerationResponse:
    """Rehydrate a stored row into a :class:`GenerationResponse` object.

    Two invariants set post-load:

    * ``cached = True`` — flag downstream that this didn't hit a backend.
    * ``latency_ms`` — replaced with the (tiny) time-to-cache-lookup;
      the original backend's latency is meaningless to the caller now.
    """
    data = json.loads(row["response"])
    # Ensure usage sub-object exists even if the stored row is missing it.
    if "usage" not in data or data["usage"] is None:
        data["usage"] = TokenUsage(
            tokens_in=int(row["tokens_in"] or 0),
            tokens_out=int(row["tokens_out"] or 0),
        ).model_dump(mode="json")

    response = GenerationResponse(**data)
    response.cached = True
    response.latency_ms = 1  # nominal — a hit is dominated by the SELECT + row parse
    return response


def _extract_display_prompt(request: GenerationRequest) -> str:
    """Take the last user message content for the ``prompt`` column.

    Purely for human-readable browsing ("what's in my cache?").  Never used
    for lookup — the hash covers the full request.
    """
    for msg in reversed(request.messages):
        if msg.role != "user":
            continue
        if isinstance(msg.content, str):
            return msg.content[:2000]
        # multimodal — join text parts, ignore images
        text_parts = [p.text for p in msg.content if p.text]
        return " ".join(text_parts)[:2000]
    return ""


def _parse_iso(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None
