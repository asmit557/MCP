"""Deterministic hashing for cache keys and content fingerprints.

Two use-cases:

1. **Cache keys** — the exact-match prompt cache indexes every generation by
   ``sha256(messages + model + system + params)``.  Any two generations with the
   same key must return the same output, so the hash *must* be stable across
   process restarts, Python versions, and dict-insertion order.

2. **Content hashing** — assigning stable IDs to memory items, RAG chunks,
   trace parents, etc.

We use SHA-256 (256 bits, cryptographically strong, collision-resistant enough
that we can treat it as unique for our scale).  We could use BLAKE3 for speed,
but SHA-256 is in the standard library and fast enough at our call rate.
"""

from __future__ import annotations

import hashlib
import json
from decimal import Decimal
from typing import Any


def _json_default(obj: Any) -> Any:
    """Fallback serializer for types ``json`` doesn't handle natively.

    Order matters: check the most-specific types first.  This is called by
    ``json.dumps`` only for objects it can't serialize on its own, so the cost
    is amortised.
    """
    # Pydantic v2 model — cheapest to detect via duck-typing, no import cost.
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    # Decimal → str for exact preservation (float would lose precision).
    if isinstance(obj, Decimal):
        return str(obj)
    # datetime, UUID, Path, etc. — string-coerce as last resort.
    return str(obj)


def stable_hash(*parts: Any) -> str:
    """Return a SHA-256 hex digest of the given parts.

    Serialization is done via ``json.dumps(..., sort_keys=True)`` so dict key
    order does not affect the output.  All non-JSON types fall through to
    :func:`_json_default`.

    >>> stable_hash({"b": 2, "a": 1}) == stable_hash({"a": 1, "b": 2})
    True
    """
    payload = json.dumps(
        parts,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),  # compact — no whitespace variance
        default=_json_default,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def short_hash(*parts: Any, length: int = 12) -> str:
    """Truncated hex digest — good for human-visible IDs (job_id, trace_id).

    12 hex chars = 48 bits ≈ 2.8e14 possibilities.  At 1 million IDs the
    birthday-collision probability is ~1 in 570 million, which is fine.
    """
    return stable_hash(*parts)[:length]


def cache_key(
    *,
    messages: list[dict[str, Any]],
    model: str,
    system: str | None = None,
    temperature: float = 0.7,
    max_tokens: int | None = None,
    top_p: float | None = None,
    stop: list[str] | None = None,
    response_format: Any = None,
    tools: list[dict[str, Any]] | None = None,
) -> str:
    """Compute the canonical cache key for a generation request.

    Any parameter that would meaningfully change the output must be included
    here — otherwise a cache hit would return a wrong answer.  If we add new
    request parameters (e.g. ``seed``), they must be added here too.

    Two request shapes with the same *semantics* but different parameter order
    (e.g. ``temperature=0.7, top_p=None`` vs ``top_p=None, temperature=0.7``)
    produce the same key because ``json.dumps(sort_keys=True)`` canonicalises.
    """
    return stable_hash(
        messages,
        model,
        system,
        temperature,
        max_tokens,
        top_p,
        stop,
        response_format,
        tools,
    )
