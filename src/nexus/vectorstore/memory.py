"""In-memory vector store with cosine similarity search.

Each subsystem (semantic router, semantic cache, memory) instantiates its
own store, loads its persisted vectors on startup, and issues searches
against the resulting index.  Concurrent writes from tool calls also update
the on-disk copy (subsystem-owned, not this class's concern) — this store
is deliberately stateless from a persistence perspective.

Concurrency
-----------

Read (``search``) is safe under any level of concurrency — a snapshot of
the underlying list is walked once and returned.  Writes (``add``,
``remove``, ``clear``) are guarded by an internal :class:`asyncio.Lock` so a
mid-write reader can't observe a torn state.  Reads intentionally do NOT
take the lock — cosine search is a hot path and the worst that can happen
under concurrent write is a fresh entry being missed for the next call.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

from nexus.vectorstore.utils import batch_cosine_similarity


@dataclass(frozen=True, slots=True)
class VectorEntry:
    """One entry in the store.

    Immutable: replacing a metadata field means removing and re-adding.
    Frozen dataclass gives us hashability + free ``__eq__`` for tests.
    """

    id: str
    vector: list[float]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class SearchResult:
    """One hit from :meth:`InMemoryVectorStore.search`.

    ``score`` is cosine similarity in ``[-1, 1]`` (mostly ``[0, 1]`` for
    L2-normalised embeddings, which most modern models produce).
    """

    id: str
    score: float
    metadata: dict[str, Any]


class InMemoryVectorStore:
    """Cosine-similarity vector index kept entirely in RAM."""

    def __init__(self) -> None:
        # We hold a dict keyed by ID so ``remove`` is O(1) — the search path
        # snapshots ``.values()`` into a list.
        self._entries: dict[str, VectorEntry] = {}
        self._lock = asyncio.Lock()

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    async def add(
        self,
        id: str,
        vector: list[float],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Insert or replace an entry.  ID collisions overwrite silently."""
        async with self._lock:
            self._entries[id] = VectorEntry(id=id, vector=vector, metadata=metadata or {})

    async def add_many(self, entries: list[VectorEntry]) -> None:
        """Bulk insert — one lock acquisition covers all entries."""
        if not entries:
            return
        async with self._lock:
            for entry in entries:
                self._entries[entry.id] = entry

    async def remove(self, id: str) -> bool:
        """Delete the given ID.  Returns ``True`` if it existed."""
        async with self._lock:
            return self._entries.pop(id, None) is not None

    async def clear(self) -> int:
        """Empty the store.  Returns the count of removed entries."""
        async with self._lock:
            removed = len(self._entries)
            self._entries.clear()
            return removed

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def size(self) -> int:
        """Number of entries.  Sync — safe to call from anywhere."""
        return len(self._entries)

    def contains(self, id: str) -> bool:
        return id in self._entries

    def search(
        self,
        query: list[float],
        *,
        k: int = 10,
        threshold: float | None = None,
        filter_fn: "callable[[VectorEntry], bool] | None" = None,
    ) -> list[SearchResult]:
        """Return the top-``k`` most-similar entries.

        Args:
            query:     The query vector.  Must match the dimensionality of
                       stored entries (heterogeneous stores are undefined).
            k:         Max number of results.  1 for classification, ~10 for
                       cache lookup, ~20-50 for RAG retrieval.
            threshold: Drop any result whose score is below this cutoff.  For
                       classification (semantic router) use ~0.7; for cache
                       (near-duplicate detection) use ~0.95.  ``None`` means
                       no cutoff — return the top-k regardless.
            filter_fn: Optional predicate — skip entries where the predicate
                       returns ``False``.  Used by the semantic cache to
                       filter by model (never return a Groq response for an
                       OpenAI request even if the prompts match).

        Returns:
            Ordered list, highest score first.  Empty if the store is empty
            or nothing meets the threshold.
        """
        if not self._entries or not query:
            return []

        # Snapshot values so the loop is immune to concurrent writes.
        candidates = list(self._entries.values())
        if filter_fn is not None:
            candidates = [c for c in candidates if filter_fn(c)]
            if not candidates:
                return []

        vectors = [c.vector for c in candidates]
        scores = batch_cosine_similarity(query, vectors)

        # Zip + sort — cheap at M2 scale.  For >100k entries we'd switch to
        # a partial sort via heapq.nlargest, but that's an M3+ problem.
        pairs = list(zip(candidates, scores, strict=True))
        pairs.sort(key=lambda p: p[1], reverse=True)

        results: list[SearchResult] = []
        for entry, score in pairs:
            if threshold is not None and score < threshold:
                break  # sorted descending — no need to keep looking
            results.append(SearchResult(id=entry.id, score=score, metadata=entry.metadata))
            if len(results) >= k:
                break
        return results

    def get(self, id: str) -> VectorEntry | None:
        """Fetch a specific entry by ID.  Used for exemplar CRUD."""
        return self._entries.get(id)

    def all_ids(self) -> list[str]:
        """Snapshot list of every stored ID.  Used by persistence layers to
        reconcile against their SQLite tables at maintenance time."""
        return list(self._entries.keys())
