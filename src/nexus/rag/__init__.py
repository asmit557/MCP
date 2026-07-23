"""Retrieval-augmented generation (F6).

Public surface:

* :class:`RAGService` — collection CRUD, indexing, hybrid retrieval + optional
  grounded answer generation.
* Dataclasses: :class:`Collection`, :class:`DocumentInfo`, :class:`ChunkInfo`,
  :class:`RetrievedChunk`, :class:`IndexResult`, :class:`QueryResult`.
* :class:`RAGError` — raised on RAG-level failures (missing collection, etc).

Retrieval is hybrid: pure-Python :class:`BM25` (Okapi) fused with cosine
similarity over the embedded chunks via Reciprocal Rank Fusion.  Both indices
are lazily built per collection and invalidated on write.

Fails open without embeddings — BM25 alone still returns results, and the
answer step degrades gracefully when the pipeline can't run.
"""

from __future__ import annotations

from nexus.rag.bm25 import BM25, tokenize
from nexus.rag.service import (
    ChunkInfo,
    Collection,
    DocumentInfo,
    IndexResult,
    QueryResult,
    RAGError,
    RAGService,
    RetrievedChunk,
)

__all__ = [
    "BM25",
    "ChunkInfo",
    "Collection",
    "DocumentInfo",
    "IndexResult",
    "QueryResult",
    "RAGError",
    "RAGService",
    "RetrievedChunk",
    "tokenize",
]
