"""Prompt cache — exact-match layer for M1, semantic layer joins in M2.

The public surface is :class:`CacheManager` — the unified interface every
consumer talks to.  Consumers don't know or care which layer served a hit;
they just call :meth:`CacheManager.lookup` and :meth:`CacheManager.store`.

Sub-classes / layers:

* :class:`ExactCache` — SHA-256 hash of the canonical request.  Wired now.
* Semantic cache — embedding-similarity lookup (F4 second layer). Lands in
  M2 alongside LanceDB integration.
"""

from __future__ import annotations

from nexus.cache.exact import ExactCache
from nexus.cache.manager import CacheManager
from nexus.cache.semantic import SemanticCache

__all__ = ["CacheManager", "ExactCache", "SemanticCache"]
