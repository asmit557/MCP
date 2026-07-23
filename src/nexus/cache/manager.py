"""Unified cache manager — orchestrates the exact + semantic layers.

Every consumer talks to this class, never to :class:`ExactCache` or
:class:`SemanticCache` directly.  M2 wires both.

Lookup semantics
----------------

Layer order (highest precedence first):

1. **Exact match** — instant, correct.  If found, return immediately.
2. **Semantic match** — embedding similarity above threshold.  Only
   consulted on exact miss (embedding round-trip isn't worth paying if we
   already have the perfect answer).
3. **Miss** — the caller must go to a backend.

The lookup result is written to the current trace (``trace.cache_lookup``)
so the dashboard renders "why did this get served from cache?" without
re-consulting the manager.  For semantic hits, ``similarity`` is populated.

Store semantics
---------------

Successful backend responses are fanned out to every enabled layer.  Each
layer's ``store`` decides whether to actually persist (both layers skip
errored + already-cached responses).  A failure in one layer doesn't affect
the other.
"""

from __future__ import annotations

import structlog

from nexus.backends.base import GenerationRequest, GenerationResponse
from nexus.cache.exact import ExactCache
from nexus.cache.semantic import SemanticCache
from nexus.observability.traces_db import TracesDB
from nexus.observability.tracing import CacheLookupResult, current_trace

_log = structlog.get_logger(__name__)


class CacheManager:
    """Combined exact + semantic cache facade."""

    def __init__(
        self,
        db: TracesDB,
        *,
        exact_enabled: bool = True,
        exact_ttl_hours: int = 168,
        semantic: SemanticCache | None = None,
    ) -> None:
        self._exact: ExactCache | None = (
            ExactCache(db, ttl_hours=exact_ttl_hours) if exact_enabled else None
        )
        self._semantic: SemanticCache | None = semantic

    @classmethod
    def from_config(
        cls,
        db: TracesDB,
        config: object,
        *,
        semantic: SemanticCache | None = None,
    ) -> "CacheManager":
        """Build a manager from a :class:`~nexus.config.CacheConfig`.

        The semantic layer is **passed in**, not constructed here, because it
        depends on a working :class:`EmbeddingService`.  ``NexusApp.startup``
        owns that decision.
        """
        exact_cfg = getattr(config, "exact", None)
        return cls(
            db,
            exact_enabled=bool(getattr(exact_cfg, "enabled", True)) if exact_cfg else False,
            exact_ttl_hours=int(getattr(exact_cfg, "ttl_hours", 168)) if exact_cfg else 168,
            semantic=semantic,
        )

    # ------------------------------------------------------------------
    # Public API — used by the router pipeline
    # ------------------------------------------------------------------

    async def lookup(self, request: GenerationRequest) -> GenerationResponse | None:
        """Try each enabled layer; return the first hit or ``None``.

        Also stamps :attr:`nexus.observability.Trace.cache_lookup` on the
        active trace so the dashboard renders the outcome without another
        query.
        """
        # Layer 1: exact.
        if self._exact is not None:
            hit = await self._exact.lookup(request)
            if hit is not None:
                self._mark_trace(hit=True, layer="exact")
                _log.debug("cache.hit", layer="exact", model=hit.model_used)
                return hit

        # Layer 2: semantic (only on exact miss).
        if self._semantic is not None:
            result = await self._semantic.lookup(request)
            if result is not None:
                hit, similarity = result
                self._mark_trace(hit=True, layer="semantic", similarity=similarity)
                _log.debug(
                    "cache.hit",
                    layer="semantic",
                    similarity=round(similarity, 3),
                    model=hit.model_used,
                )
                return hit

        self._mark_trace(hit=False, layer="miss")
        return None

    async def store(
        self,
        request: GenerationRequest,
        response: GenerationResponse,
    ) -> None:
        """Fan out to every enabled layer.  Never raises."""
        if self._exact is not None:
            try:
                await self._exact.store(request, response)
            except Exception as exc:  # noqa: BLE001
                _log.warning("cache.exact.store_failed", error=str(exc))
        if self._semantic is not None:
            try:
                await self._semantic.store(request, response)
            except Exception as exc:  # noqa: BLE001
                _log.warning("cache.semantic.store_failed", error=str(exc))

    # ------------------------------------------------------------------
    # Maintenance passthroughs
    # ------------------------------------------------------------------

    async def stats(self) -> dict[str, object]:
        result: dict[str, object] = {"exact": None, "semantic": None}
        if self._exact is not None:
            result["exact"] = await self._exact.stats()
        if self._semantic is not None:
            result["semantic"] = await self._semantic.stats()
        return result

    async def clear(self, *, scope: str = "all") -> dict[str, int]:
        result: dict[str, int] = {}
        if self._exact is not None:
            result["exact"] = await self._exact.clear(scope=scope)
        if self._semantic is not None:
            result["semantic"] = await self._semantic.clear(scope=scope)
        return result

    async def sweep_expired(self) -> dict[str, int]:
        result: dict[str, int] = {}
        if self._exact is not None:
            result["exact"] = await self._exact.sweep_expired()
        if self._semantic is not None:
            result["semantic"] = await self._semantic.sweep_expired()
        return result

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _mark_trace(
        *,
        hit: bool,
        layer: str,
        similarity: float | None = None,
    ) -> None:
        tr = current_trace()
        if tr is None:
            return
        tr.set_cache_lookup(
            CacheLookupResult(
                hit=hit,
                layer=layer,  # type: ignore[arg-type]
                similarity=similarity,
            )
        )
