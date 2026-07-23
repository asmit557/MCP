"""Long-term memory (F7) with time decay (F24).

The M3 surface is :class:`MemoryStore` — persistent, embedding-indexed,
retrieval-scored on relevance + recency + importance.

Semantic dedup on insert: cosine > 0.9 merges into the existing entry
(importance + access counters bump) rather than creating a duplicate.  So
"user said their name three times" becomes one memory that grows more
important, not three near-identical rows.

Fail-open without embeddings: memory still works with just recency +
importance blending; the relevance term goes to zero.  Semantic dedup is
disabled in that mode.
"""

from __future__ import annotations

from nexus.memory.compression import (
    CompressionResult,
    ContextCompressor,
    LongContextResult,
)
from nexus.memory.session import (
    ContinueResult,
    Session,
    SessionError,
    SessionMessage,
    SessionStore,
    SessionSummary,
)
from nexus.memory.store import (
    DEFAULT_RETRIEVAL_WEIGHTS,
    MemoryError,
    MemoryHit,
    MemoryItem,
    MemoryStore,
)

__all__ = [
    "CompressionResult",
    "ContextCompressor",
    "ContinueResult",
    "DEFAULT_RETRIEVAL_WEIGHTS",
    "LongContextResult",
    "MemoryError",
    "MemoryHit",
    "MemoryItem",
    "MemoryStore",
    "Session",
    "SessionError",
    "SessionMessage",
    "SessionStore",
    "SessionSummary",
]
