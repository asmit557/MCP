"""Embedding service — the single point of entry for every embedding call.

Thin wrapper over :class:`~nexus.backends.registry.BackendRegistry`.  It:

1. Resolves a qualified model string (``"ollama/nomic-embed-text"``) to a
   backend adapter.
2. Calls the adapter's ``embed`` method.
3. Returns a plain ``list[list[float]]`` for callers that don't want to
   deal with :class:`~nexus.backends.base.EmbeddingResponse`.

Deliberate non-goals for M2:

* No local caching — every call hits the backend.  The router and semantic
  cache own their own on-disk vector caches, so an in-memory embedding cache
  here would be a third layer of duplication.
* No dimensionality checking — dimensions differ per model (nomic-embed-text
  → 768, mxbai-embed-large → 1024).  Vector consumers handle their own
  dimension tracking.  Mixing models within one collection is a caller bug,
  not something we can defend against generically.
"""

from __future__ import annotations

import structlog

from nexus.backends.base import EmbeddingRequest, EmbeddingResponse
from nexus.backends.registry import BackendRegistry

_log = structlog.get_logger(__name__)


class EmbeddingError(Exception):
    """Base class for embedding failures."""


class EmbeddingUnavailableError(EmbeddingError):
    """The configured embedding backend can't be reached.

    Callers (semantic router, semantic cache) treat this as a signal to
    degrade gracefully — fall back to rules routing, or skip the semantic
    cache layer for this request — rather than surface the error to Claude.
    """


class EmbeddingService:
    """Resolve embedding model → backend → response, uniformly."""

    def __init__(self, registry: BackendRegistry, model: str) -> None:
        """
        Args:
            registry: The active :class:`BackendRegistry`.
            model:    Qualified model string, e.g. ``"ollama/nomic-embed-text"``.
                Must match a backend that reports ``supports_embeddings=True``.
        """
        self._registry = registry
        self._model = model

    @property
    def model(self) -> str:
        """The qualified model string this service is configured to use."""
        return self._model

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of strings.  Empty input returns empty output.

        Raises :class:`EmbeddingUnavailableError` if the backend is missing
        or unhealthy — callers catch and degrade.  All other failures
        propagate as :class:`EmbeddingError` with the underlying message.
        """
        if not texts:
            return []
        response = await self._call(texts)
        return response.embeddings

    async def embed_one(self, text: str) -> list[float]:
        """Embed a single string.  Common path (router classifier, cache probe)."""
        result = await self.embed([text])
        return result[0] if result else []

    async def embed_response(self, texts: list[str]) -> EmbeddingResponse:
        """Return the full :class:`EmbeddingResponse` — for tracing +
        cost accounting where the caller wants the metadata (tokens, cost,
        latency).
        """
        if not texts:
            return EmbeddingResponse(embeddings=[], model_used=self._model)
        return await self._call(texts)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    async def _call(self, texts: list[str]) -> EmbeddingResponse:
        backend = self._registry.get_for_model(self._model)
        if backend is None:
            raise EmbeddingUnavailableError(
                f"embedding backend for {self._model!r} is not registered "
                "(check config.backends and enable the provider)"
            )
        if not backend.supports_embeddings:
            raise EmbeddingUnavailableError(
                f"backend {backend.name!r} does not support embeddings; "
                f"choose an embedding-capable model"
            )
        try:
            return await backend.embed(EmbeddingRequest(inputs=texts, model=self._model))
        except NotImplementedError as exc:
            raise EmbeddingUnavailableError(
                f"backend {backend.name!r} does not implement embed()"
            ) from exc
        except Exception as exc:
            # Everything else — network, auth, provider 5xx — gets wrapped so
            # callers can catch a single exception class.
            _log.warning(
                "embeddings.call_failed",
                model=self._model,
                backend=backend.name,
                error=str(exc)[:200],
            )
            raise EmbeddingError(f"{self._model}: {exc}") from exc
