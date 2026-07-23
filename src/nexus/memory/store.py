"""Long-term memory store.

Persistent memory over SQLite (``memory_items`` table) with an in-memory
vector index for embedding-based retrieval.  Retrieval scoring blends three
signals so the "most relevant" answer isn't just the most similar — it's
also the most recent and most important.

Score formula
-------------

For each candidate::

    score = α · relevance    (cosine similarity to query, 0-1)
          + β · recency      (exp(-days_since_access · decay_rate), 0-1)
          + γ · importance   (item.importance, 0-1)

Weights (α, β, γ) come from ``config.memory.retrieval_weights`` and are
normalised to sum to 1.  Defaults: 0.6 / 0.2 / 0.2.

Maintenance
-----------

Two idempotent methods a scheduler (M3 F32) can drive:

* :meth:`apply_decay` — multiplies each item's importance by its recency
  factor.  Items untouched for months fade toward the 0.01 floor.  A
  memory that gets accessed by :meth:`recall` has its ``last_accessed_at``
  refreshed and so decays more slowly.
* :meth:`sweep_expired` — deletes items past their ``ttl_days`` cutoff.
"""

from __future__ import annotations

import asyncio
import json
import math
from dataclasses import dataclass
from datetime import datetime
from typing import Any, ClassVar

import structlog

from nexus.embeddings.service import (
    EmbeddingError,
    EmbeddingService,
    EmbeddingUnavailableError,
)
from nexus.observability.traces_db import TracesDB
from nexus.observability.tracing import utcnow
from nexus.utils.hashing import short_hash
from nexus.vectorstore import (
    InMemoryVectorStore,
    pack_vector,
    unpack_vector,
)
from nexus.vectorstore.memory import VectorEntry

_log = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MemoryItem:
    """One row of ``memory_items``."""

    id: str
    kind: str
    """Free-form label — conventional values: ``"fact"``, ``"preference"``,
    ``"decision"``, ``"event"``, ``"note"``.  Users can use custom kinds."""
    content: str
    importance: float
    """0.0 to 1.0.  Decays over time via :meth:`MemoryStore.apply_decay`."""
    created_at: datetime
    last_accessed_at: datetime
    access_count: int
    source_trace_id: str | None
    tags: list[str]
    ttl_days: int | None
    """When set, :meth:`MemoryStore.sweep_expired` deletes this item
    ``ttl_days`` after ``created_at``.  ``None`` = keep forever."""


@dataclass(frozen=True, slots=True)
class MemoryHit:
    """One result from :meth:`MemoryStore.recall`."""

    item: MemoryItem
    relevance: float
    recency: float
    importance_norm: float
    score: float


DEFAULT_RETRIEVAL_WEIGHTS: dict[str, float] = {
    "relevance": 0.6,
    "recency": 0.2,
    "importance": 0.2,
}


class MemoryError(Exception):
    """Raised by MemoryStore on user-facing errors (empty content, etc.)."""


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------


class MemoryStore:
    """Persistent memory with embedding-indexed retrieval + time decay."""

    # Importance floor after decay — never fully zero out a memory.
    _IMPORTANCE_FLOOR: ClassVar[float] = 0.01

    # How much importance to add on merge / manual boost.
    _MERGE_BOOST: ClassVar[float] = 0.1

    def __init__(
        self,
        db: TracesDB,
        embeddings: EmbeddingService | None = None,
        *,
        decay_rate: float = 0.05,
        retrieval_weights: dict[str, float] | None = None,
        dedup_threshold: float = 0.9,
    ) -> None:
        self._db = db
        self._embeddings = embeddings
        self._decay_rate = max(0.0, float(decay_rate))
        self._weights = _normalise_weights(retrieval_weights or DEFAULT_RETRIEVAL_WEIGHTS)
        self._dedup_threshold = float(dedup_threshold)
        self._store = InMemoryVectorStore()
        self._embedding_model = embeddings.model if embeddings is not None else None
        self._lock = asyncio.Lock()
        self._ready = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def startup(self) -> int:
        """Load persisted vectors into the in-memory index.  Returns count loaded."""
        if self._embedding_model is None:
            self._ready = True
            _log.info(
                "memory.ready",
                loaded=0,
                embedding_model=None,
                mode="no-embeddings",
            )
            return 0

        conn = self._db.conn
        async with conn.execute(
            """
            SELECT id, kind, content, vector
            FROM memory_items
            WHERE vector IS NOT NULL AND embedding_model = ?
            """,
            (self._embedding_model,),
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
                    id=r["id"],
                    vector=vec,
                    metadata={"kind": r["kind"], "content": r["content"][:200]},
                )
            )
        await self._store.add_many(entries)
        self._ready = True
        _log.info(
            "memory.ready",
            loaded=len(entries),
            embedding_model=self._embedding_model,
        )
        return len(entries)

    # ------------------------------------------------------------------
    # Write side
    # ------------------------------------------------------------------

    async def remember(
        self,
        content: str,
        *,
        kind: str = "note",
        importance: float = 0.5,
        tags: list[str] | None = None,
        source_trace_id: str | None = None,
        ttl_days: int | None = None,
    ) -> str:
        """Add a memory item.  Returns the item's id.

        On semantic dedup match (cosine > :attr:`dedup_threshold`), the
        existing item is merged — importance + access count bump, last
        accessed refresh — and its id is returned.  The new content is
        NOT overwritten; the earlier phrasing wins.
        """
        content = content.strip()
        if not content:
            raise MemoryError("content cannot be empty")
        importance = max(0.0, min(1.0, float(importance)))
        tags = list(tags) if tags else []

        # Try semantic dedup.
        vector: list[float] | None = None
        merged_id: str | None = None
        if self._embeddings is not None:
            try:
                vector = await self._embeddings.embed_one(content)
            except (EmbeddingError, EmbeddingUnavailableError) as exc:
                _log.debug("memory.embed_failed", stage="remember", error=str(exc)[:200])
                vector = None
            if vector and self._store.size() > 0:
                hits = self._store.search(
                    vector, k=1, threshold=self._dedup_threshold
                )
                if hits:
                    merged_id = hits[0].id

        if merged_id is not None:
            await self._merge_existing(merged_id)
            _log.debug("memory.merged", id=merged_id)
            return merged_id

        # New item.
        now = utcnow()
        item_id = short_hash(content, kind, now.isoformat(), length=16)
        conn = self._db.conn
        async with self._db.write_lock:
            await conn.execute(
                """
                INSERT OR REPLACE INTO memory_items (
                    id, kind, content, importance,
                    created_at, last_accessed_at,
                    access_count, source_trace_id, tags_json, ttl_days,
                    embedded, vector, embedding_model
                ) VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item_id,
                    kind,
                    content,
                    importance,
                    now.isoformat(),
                    now.isoformat(),
                    source_trace_id,
                    json.dumps(tags),
                    ttl_days,
                    1 if vector else 0,
                    pack_vector(vector) if vector else None,
                    self._embedding_model,
                ),
            )
            await conn.commit()

        if vector:
            await self._store.add(
                item_id,
                vector,
                {"kind": kind, "content": content[:200]},
            )
        return item_id

    async def forget(self, id: str) -> bool:
        """Delete a memory by id.  Returns True if it existed."""
        conn = self._db.conn
        async with self._db.write_lock:
            cur = await conn.execute(
                "DELETE FROM memory_items WHERE id = ?", (id,)
            )
            deleted = (cur.rowcount or 0) > 0
            await conn.commit()
        if deleted:
            await self._store.remove(id)
        return deleted

    async def boost(self, id: str, *, delta: float = None) -> float | None:
        """Bump importance for an item.  Returns new importance or None if missing.

        Also refreshes ``last_accessed_at`` so the recency signal kicks in.
        """
        bump = float(delta) if delta is not None else self._MERGE_BOOST
        conn = self._db.conn
        async with self._db.write_lock:
            cur = await conn.execute(
                """
                UPDATE memory_items
                SET importance = MIN(1.0, importance + ?),
                    last_accessed_at = ?
                WHERE id = ?
                """,
                (bump, utcnow().isoformat(), id),
            )
            await conn.commit()
            if (cur.rowcount or 0) == 0:
                return None
        async with conn.execute(
            "SELECT importance FROM memory_items WHERE id = ?", (id,)
        ) as cur:
            row = await cur.fetchone()
        return float(row["importance"]) if row else None

    # ------------------------------------------------------------------
    # Read side
    # ------------------------------------------------------------------

    async def recall(
        self,
        query: str,
        *,
        k: int = 5,
        kind: str | None = None,
        tags: list[str] | None = None,
        min_importance: float | None = None,
        include_expired: bool = False,
    ) -> list[MemoryHit]:
        """Retrieve top-k memories by blended relevance + recency + importance.

        Also updates ``last_accessed_at`` + ``access_count`` on returned
        items so future decay passes treat them as fresh.
        """
        query = query.strip()
        if not query:
            return []

        query_vector: list[float] | None = None
        if self._embeddings is not None:
            try:
                query_vector = await self._embeddings.embed_one(query)
            except (EmbeddingError, EmbeddingUnavailableError):
                query_vector = None

        candidates = await self._fetch_candidates(
            kind=kind,
            tags=tags,
            min_importance=min_importance,
            include_expired=include_expired,
        )
        if not candidates:
            return []

        # Precompute relevance from the vector index for candidates that
        # have vectors indexed.  Candidates without vectors get 0.0
        # relevance and rank via recency + importance alone.
        id_to_relevance: dict[str, float] = {}
        if query_vector and self._store.size() > 0:
            search_hits = self._store.search(query_vector, k=max(k * 3, 30))
            id_to_relevance = {h.id: max(0.0, h.score) for h in search_hits}

        now = utcnow()
        hits: list[MemoryHit] = []
        for item in candidates:
            relevance = id_to_relevance.get(item.id, 0.0)
            recency = self._recency_score(item.last_accessed_at, now)
            score = (
                self._weights["relevance"] * relevance
                + self._weights["recency"] * recency
                + self._weights["importance"] * item.importance
            )
            hits.append(
                MemoryHit(
                    item=item,
                    relevance=round(relevance, 4),
                    recency=round(recency, 4),
                    importance_norm=round(item.importance, 4),
                    score=round(score, 4),
                )
            )

        hits.sort(key=lambda h: h.score, reverse=True)
        top = hits[: max(1, k)]

        if top:
            await self._mark_accessed([h.item.id for h in top])
        return top

    async def list_memories(
        self,
        *,
        kind: str | None = None,
        limit: int = 50,
        order_by: str = "importance",
    ) -> list[MemoryItem]:
        """List items with optional filters, ordered by ``importance`` /
        ``recent`` / ``created``."""
        conn = self._db.conn
        clauses: list[str] = []
        params: list[Any] = []
        if kind:
            clauses.append("kind = ?")
            params.append(kind)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        order_col = {
            "importance": "importance DESC",
            "recent": "last_accessed_at DESC",
            "created": "created_at DESC",
        }.get(order_by, "importance DESC")
        capped = max(1, min(int(limit), 500))
        sql = f"SELECT * FROM memory_items {where} ORDER BY {order_col} LIMIT ?"
        params.append(capped)
        async with conn.execute(sql, params) as cur:
            rows = await cur.fetchall()
        return [_row_to_item(r) for r in rows]

    async def export_all(self) -> list[dict[str, Any]]:
        """Export every memory as a JSONL-serialisable dict."""
        conn = self._db.conn
        async with conn.execute(
            "SELECT * FROM memory_items ORDER BY created_at"
        ) as cur:
            rows = await cur.fetchall()
        return [_row_to_dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Maintenance
    # ------------------------------------------------------------------

    async def apply_decay(self) -> int:
        """Reduce every item's importance by its recency factor.  Returns
        the number of rows actually changed."""
        conn = self._db.conn
        now = utcnow()
        async with conn.execute(
            "SELECT id, importance, last_accessed_at FROM memory_items"
        ) as cur:
            rows = await cur.fetchall()

        updates: list[tuple[float, str]] = []
        for r in rows:
            try:
                last = datetime.fromisoformat(r["last_accessed_at"])
            except (ValueError, TypeError):
                continue
            days = (now - last).total_seconds() / 86400.0
            factor = math.exp(-days * self._decay_rate)
            new_imp = max(self._IMPORTANCE_FLOOR, float(r["importance"] or 0) * factor)
            if abs(new_imp - float(r["importance"] or 0)) < 0.001:
                continue
            updates.append((new_imp, r["id"]))

        if not updates:
            return 0

        async with self._db.write_lock:
            for new_imp, id_ in updates:
                await conn.execute(
                    "UPDATE memory_items SET importance = ? WHERE id = ?",
                    (new_imp, id_),
                )
            await conn.commit()
        _log.info("memory.decay_applied", updated=len(updates))
        return len(updates)

    async def sweep_expired(self) -> int:
        """Delete items past their ``ttl_days`` cutoff.  Returns count deleted."""
        conn = self._db.conn
        async with conn.execute(
            "SELECT id, created_at, ttl_days FROM memory_items WHERE ttl_days IS NOT NULL"
        ) as cur:
            rows = await cur.fetchall()

        now = utcnow()
        expired: list[str] = []
        for r in rows:
            try:
                created = datetime.fromisoformat(r["created_at"])
            except (ValueError, TypeError):
                continue
            ttl = int(r["ttl_days"])
            if (now - created).total_seconds() > ttl * 86400:
                expired.append(r["id"])

        if not expired:
            return 0

        async with self._db.write_lock:
            for id_ in expired:
                await conn.execute("DELETE FROM memory_items WHERE id = ?", (id_,))
            await conn.commit()
        for id_ in expired:
            await self._store.remove(id_)
        _log.info("memory.sweep_expired", deleted=len(expired))
        return len(expired)

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    async def stats(self) -> dict[str, Any]:
        """Aggregate counters for the memory MCP tool + dashboard."""
        conn = self._db.conn
        async with conn.execute(
            """
            SELECT COUNT(*) AS total,
                   COALESCE(SUM(embedded), 0) AS embedded,
                   COALESCE(AVG(importance), 0) AS avg_importance
            FROM memory_items
            """
        ) as cur:
            row = await cur.fetchone()

        per_kind: dict[str, int] = {}
        async with conn.execute(
            "SELECT kind, COUNT(*) AS n FROM memory_items GROUP BY kind"
        ) as cur:
            per_kind = {r["kind"]: int(r["n"]) for r in await cur.fetchall()}

        return {
            "total_items": int(row["total"] or 0) if row else 0,
            "embedded_items": int(row["embedded"] or 0) if row else 0,
            "avg_importance": round(float(row["avg_importance"] or 0.0), 3),
            "per_kind": per_kind,
            "indexed_vectors": self._store.size(),
            "embedding_model": self._embedding_model,
            "retrieval_weights": self._weights,
            "decay_rate": self._decay_rate,
            "dedup_threshold": self._dedup_threshold,
        }

    # ==================================================================
    # Internals
    # ==================================================================

    def _recency_score(self, last_accessed: datetime, now: datetime) -> float:
        """``exp(-days_since_access · decay_rate)``, clamped to [0, 1]."""
        days = (now - last_accessed).total_seconds() / 86400.0
        if days < 0:
            days = 0
        return math.exp(-days * self._decay_rate)

    async def _merge_existing(self, existing_id: str) -> None:
        conn = self._db.conn
        async with self._db.write_lock:
            await conn.execute(
                """
                UPDATE memory_items
                SET importance = MIN(1.0, importance + ?),
                    last_accessed_at = ?,
                    access_count = access_count + 1
                WHERE id = ?
                """,
                (self._MERGE_BOOST, utcnow().isoformat(), existing_id),
            )
            await conn.commit()

    async def _fetch_candidates(
        self,
        *,
        kind: str | None,
        tags: list[str] | None,
        min_importance: float | None,
        include_expired: bool,
    ) -> list[MemoryItem]:
        conn = self._db.conn
        clauses: list[str] = []
        params: list[Any] = []
        if kind:
            clauses.append("kind = ?")
            params.append(kind)
        if min_importance is not None:
            clauses.append("importance >= ?")
            params.append(float(min_importance))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        # Cap candidate pool — we sort in Python by blended score.
        sql = (
            f"SELECT * FROM memory_items {where} "
            f"ORDER BY importance DESC LIMIT 1000"
        )
        async with conn.execute(sql, params) as cur:
            rows = await cur.fetchall()

        now = utcnow()
        result: list[MemoryItem] = []
        for r in rows:
            item = _row_to_item(r)
            if not include_expired and _is_expired(item, now):
                continue
            if tags:
                if not any(t in item.tags for t in tags):
                    continue
            result.append(item)
        return result

    async def _mark_accessed(self, ids: list[str]) -> None:
        """Refresh access stats — called after a successful recall."""
        conn = self._db.conn
        now_iso = utcnow().isoformat()
        async with self._db.write_lock:
            for id_ in ids:
                await conn.execute(
                    """
                    UPDATE memory_items
                    SET last_accessed_at = ?,
                        access_count = access_count + 1
                    WHERE id = ?
                    """,
                    (now_iso, id_),
                )
            await conn.commit()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _normalise_weights(weights: dict[str, float]) -> dict[str, float]:
    """Return a dict summing to 1.  Zero-total falls back to defaults."""
    known = {
        "relevance": float(weights.get("relevance", 0.0)),
        "recency": float(weights.get("recency", 0.0)),
        "importance": float(weights.get("importance", 0.0)),
    }
    total = sum(v for v in known.values() if v > 0)
    if total <= 0:
        return dict(DEFAULT_RETRIEVAL_WEIGHTS)
    return {k: max(v, 0.0) / total for k, v in known.items()}


def _row_to_item(row: Any) -> MemoryItem:
    return MemoryItem(
        id=row["id"],
        kind=row["kind"],
        content=row["content"],
        importance=float(row["importance"] or 0),
        created_at=datetime.fromisoformat(row["created_at"]),
        last_accessed_at=datetime.fromisoformat(row["last_accessed_at"]),
        access_count=int(row["access_count"] or 0),
        source_trace_id=row["source_trace_id"],
        tags=json.loads(row["tags_json"]) if row["tags_json"] else [],
        ttl_days=row["ttl_days"],
    )


def _row_to_dict(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "kind": row["kind"],
        "content": row["content"],
        "importance": float(row["importance"] or 0),
        "created_at": row["created_at"],
        "last_accessed_at": row["last_accessed_at"],
        "access_count": int(row["access_count"] or 0),
        "source_trace_id": row["source_trace_id"],
        "tags": json.loads(row["tags_json"]) if row["tags_json"] else [],
        "ttl_days": row["ttl_days"],
    }


def _is_expired(item: MemoryItem, now: datetime) -> bool:
    if item.ttl_days is None:
        return False
    return (now - item.created_at).total_seconds() > item.ttl_days * 86400
