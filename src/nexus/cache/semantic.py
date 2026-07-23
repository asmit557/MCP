"""Semantic cache — second-tier lookup via embedding similarity.

Only consulted after :class:`ExactCache` misses.  Value proposition: a user
paraphrases the same question five times (``"how do i center a div"``,
``"how can I center a div"``, ``"center a div in CSS?"``) and gets the same
answer without paying inference cost five times.

Correctness rules
-----------------

* **Exact model match required.**  A cached Groq response is *never* served
  to an OpenAI request even if the prompts are byte-identical.  Different
  models produce different outputs; the trace's ``model_used`` must match
  reality.  This is enforced via a ``filter_fn`` in the vector-store search.
* **High similarity threshold** — default 0.95 cosine.  Near-duplicate
  detection, not "kinda similar".  Users who want looser matching can drop
  the threshold in config.
* **Never re-cache a hit** — a semantic hit's ``response.cached`` is True;
  writing it back would just create a self-referential loop of entries.
* **Never cache an error** — same policy as exact.

Persistence
-----------

Rows live in ``cache_semantic`` with a ``vector BLOB`` column added by the
schema v2 migration.  Startup loads the whole table into the in-memory
index (~50-100 KB per entry at 768 dims; the M2 target of a few thousand
entries fits comfortably in memory).
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import Any

import structlog

from nexus.backends.base import GenerationRequest, GenerationResponse, TokenUsage
from nexus.embeddings.service import (
    EmbeddingError,
    EmbeddingService,
    EmbeddingUnavailableError,
)
from nexus.observability.traces_db import TracesDB
from nexus.observability.tracing import utcnow
from nexus.utils.hashing import short_hash
from nexus.vectorstore import InMemoryVectorStore, pack_vector, unpack_vector
from nexus.vectorstore.memory import VectorEntry

_log = structlog.get_logger(__name__)


class SemanticCache:
    """Vector-similarity lookup layer over the ``cache_semantic`` table."""

    def __init__(
        self,
        db: TracesDB,
        embeddings: EmbeddingService,
        *,
        similarity_threshold: float = 0.95,
        ttl_hours: int = 24,
    ) -> None:
        self._db = db
        self._embeddings = embeddings
        self._threshold = float(similarity_threshold)
        self._ttl_hours = int(ttl_hours)
        self._embedding_model = embeddings.model
        self._store = InMemoryVectorStore()
        self._ready = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def startup(self) -> None:
        """Load all persisted entries into the in-memory index."""
        loaded = await self._load_index()
        self._ready = True
        _log.info(
            "cache.semantic.ready",
            indexed=loaded,
            threshold=self._threshold,
            ttl_hours=self._ttl_hours,
            embedding_model=self._embedding_model,
        )

    # ------------------------------------------------------------------
    # Public lookup / store — used by CacheManager
    # ------------------------------------------------------------------

    async def lookup(
        self, request: GenerationRequest
    ) -> tuple[GenerationResponse, float] | None:
        """Return ``(response, similarity)`` on hit or ``None`` on miss.

        The similarity value flows into ``trace.cache_lookup.similarity`` so
        the dashboard can render exactly *how* close the match was.
        """
        if not self._ready or self._store.size() == 0:
            return None

        query_text = _extract_query_text(request)
        if not query_text:
            return None

        try:
            vector = await self._embeddings.embed_one(query_text)
        except (EmbeddingError, EmbeddingUnavailableError):
            # Silent — the caller falls through to the miss path.  Nothing
            # to log per-request; a persistent outage is already logged by
            # the embedding backend.
            return None
        if not vector:
            return None

        results = self._store.search(
            vector,
            k=1,
            threshold=self._threshold,
            filter_fn=lambda e: e.metadata.get("model") == request.model,
        )
        if not results:
            return None

        top = results[0]
        row = await self._fetch_row(top.id)
        if row is None:
            # Row was cleared from DB but not from index — self-heal.
            await self._store.remove(top.id)
            return None

        # Expiry check.
        expires_at = _parse_iso(row["expires_at"])
        if expires_at is not None and expires_at < utcnow():
            return None

        try:
            response = _row_to_response(row)
        except Exception as exc:  # noqa: BLE001
            _log.warning("cache.semantic.decode_failed", cache_id=top.id, error=str(exc))
            return None

        # Fire-and-forget hit counter update.
        try:
            await self._record_hit(top.id)
        except Exception as exc:  # noqa: BLE001
            _log.warning("cache.semantic.hit_tracking_failed", error=str(exc))

        return response, float(top.score)

    async def store(
        self, request: GenerationRequest, response: GenerationResponse
    ) -> None:
        """Persist a fresh (request, response) pair to the semantic layer."""
        if not self._ready:
            return
        if response.cached or response.finish_reason == "error":
            return

        query_text = _extract_query_text(request)
        if not query_text:
            return

        try:
            vector = await self._embeddings.embed_one(query_text)
        except (EmbeddingError, EmbeddingUnavailableError):
            # Same policy as lookup — degrade silently.
            return
        if not vector:
            return

        now = utcnow()
        expires_at = now + timedelta(hours=self._ttl_hours) if self._ttl_hours > 0 else None
        cache_id = short_hash(query_text, response.model_used, now.isoformat())
        response_json = _response_to_json(response)
        packed = pack_vector(vector)

        conn = self._db.conn
        async with self._db.write_lock:
            try:
                await conn.execute(
                    """
                    INSERT OR REPLACE INTO cache_semantic (
                        cache_id, prompt, response, model,
                        similarity_threshold, created_at, expires_at,
                        hit_count, vector
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?)
                    """,
                    (
                        cache_id,
                        query_text[:2000],
                        response_json,
                        response.model_used,
                        self._threshold,
                        now.isoformat(),
                        expires_at.isoformat() if expires_at else None,
                        packed,
                    ),
                )
                await conn.commit()
            except Exception as exc:  # noqa: BLE001
                await conn.rollback()
                _log.warning("cache.semantic.store_failed", error=str(exc))
                return

        await self._store.add(
            cache_id,
            vector,
            {
                "model": response.model_used,
                "prompt": query_text[:200],
            },
        )

    # ------------------------------------------------------------------
    # Analytics + maintenance
    # ------------------------------------------------------------------

    async def stats(self) -> dict[str, Any]:
        conn = self._db.conn
        async with conn.execute(
            """
            SELECT COUNT(*)                                    AS entries,
                   COALESCE(SUM(hit_count), 0)                 AS total_hits,
                   COUNT(DISTINCT model)                       AS distinct_models,
                   COUNT(CASE WHEN expires_at IS NOT NULL
                              AND expires_at < ? THEN 1 END)   AS expired_entries
            FROM cache_semantic
            """,
            (utcnow().isoformat(),),
        ) as cur:
            row = await cur.fetchone()
        return {
            "entries": int(row["entries"] or 0) if row else 0,
            "total_hits": int(row["total_hits"] or 0) if row else 0,
            "distinct_models": int(row["distinct_models"] or 0) if row else 0,
            "expired_entries": int(row["expired_entries"] or 0) if row else 0,
            "indexed_vectors": self._store.size(),
            "similarity_threshold": self._threshold,
            "embedding_model": self._embedding_model,
        }

    async def clear(self, *, scope: str = "all") -> int:
        """Delete matching rows and rebuild the in-memory index."""
        conn = self._db.conn
        async with self._db.write_lock:
            if scope == "all":
                cur = await conn.execute("DELETE FROM cache_semantic")
            elif scope == "expired":
                cur = await conn.execute(
                    "DELETE FROM cache_semantic WHERE expires_at IS NOT NULL AND expires_at < ?",
                    (utcnow().isoformat(),),
                )
            else:
                cur = await conn.execute(
                    "DELETE FROM cache_semantic WHERE model = ?",
                    (scope,),
                )
            deleted = cur.rowcount or 0
            await conn.commit()

        # Rebuild the in-memory index from what remains.
        await self._store.clear()
        await self._load_index()
        _log.info("cache.semantic.cleared", scope=scope, deleted=deleted)
        return deleted

    async def sweep_expired(self) -> int:
        return await self.clear(scope="expired")

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    async def _load_index(self) -> int:
        conn = self._db.conn
        async with conn.execute(
            """
            SELECT cache_id, model, prompt, vector
            FROM cache_semantic
            WHERE vector IS NOT NULL
              AND (expires_at IS NULL OR expires_at > ?)
            """,
            (utcnow().isoformat(),),
        ) as cur:
            rows = await cur.fetchall()

        entries: list[VectorEntry] = []
        for r in rows:
            try:
                vec = unpack_vector(r["vector"])
            except ValueError:
                continue
            entries.append(
                VectorEntry(
                    id=r["cache_id"],
                    vector=vec,
                    metadata={"model": r["model"], "prompt": r["prompt"][:200] if r["prompt"] else ""},
                )
            )
        await self._store.add_many(entries)
        return len(entries)

    async def _fetch_row(self, cache_id: str) -> Any | None:
        conn = self._db.conn
        async with conn.execute(
            "SELECT * FROM cache_semantic WHERE cache_id = ?",
            (cache_id,),
        ) as cur:
            return await cur.fetchone()

    async def _record_hit(self, cache_id: str) -> None:
        conn = self._db.conn
        async with self._db.write_lock:
            await conn.execute(
                "UPDATE cache_semantic SET hit_count = hit_count + 1 WHERE cache_id = ?",
                (cache_id,),
            )
            await conn.commit()


# =============================================================================
# Helpers
# =============================================================================


def _extract_query_text(request: GenerationRequest) -> str:
    """Text used for embedding-based lookup: last user message + system.

    Including the system prompt as a suffix keeps entries with different
    personas separate (a "you are a chef" system prompt shouldn't match a
    "you are a lawyer" system for the same user question).
    """
    parts: list[str] = []
    for msg in reversed(request.messages):
        if msg.role != "user":
            continue
        if isinstance(msg.content, str):
            parts.append(msg.content)
        else:
            for p in msg.content:
                if p.text:
                    parts.append(p.text)
        break
    if request.system:
        parts.append(f"[system] {request.system}")
    return "\n".join(parts).strip()


def _response_to_json(response: GenerationResponse) -> str:
    dumped = response.model_dump(mode="json")
    dumped["raw"] = None
    dumped["trace_id"] = None
    return json.dumps(dumped, ensure_ascii=False)


def _row_to_response(row: Any) -> GenerationResponse:
    data = json.loads(row["response"])
    if "usage" not in data or data["usage"] is None:
        data["usage"] = TokenUsage().model_dump(mode="json")
    response = GenerationResponse(**data)
    response.cached = True
    response.latency_ms = 1
    return response


def _parse_iso(s: str | None) -> datetime | None:
    return datetime.fromisoformat(s) if s else None
