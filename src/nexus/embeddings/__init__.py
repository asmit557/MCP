"""Embedding service — one canonical entry point for every embedding call.

Consumers (semantic router, semantic cache, memory, RAG, knowledge graph)
never talk to a backend adapter directly for embeddings.  They go through
:class:`EmbeddingService` so:

* The choice of embedding model is centralised (config-driven, one line to
  change).  Swap ``nomic-embed-text`` for ``mxbai-embed-large`` and every
  subsystem picks it up.
* Failures degrade gracefully — a subsystem asking for embeddings when the
  backend is down gets a clear :class:`EmbeddingUnavailableError` instead of
  a random ``BackendUnavailableError``.
* Batching happens in one place — a bulk RAG index run and a cache probe
  hitting the same model can be coalesced later without touching callers.
"""

from __future__ import annotations

from nexus.embeddings.service import (
    EmbeddingError,
    EmbeddingService,
    EmbeddingUnavailableError,
)

__all__ = [
    "EmbeddingError",
    "EmbeddingService",
    "EmbeddingUnavailableError",
]
