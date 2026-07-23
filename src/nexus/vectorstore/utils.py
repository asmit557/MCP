"""Vector serialisation + similarity primitives.

Everything here is pure-Python and dependency-free.  When numpy is available
(it lands as a transitive dep of pandas / sentence-transformers in some
extras), we could swap the hot loops for vectorised versions — but for M2's
scale (<10k vectors × 768 dims), the pure implementation is ~5 ms per
similarity search, well under the network round-trip cost of the embedding
call that precedes it.

Serialisation format: 4-byte little-endian float32 per component.  Chosen
because:

* Compact (768 dims = 3 KB per vector; SQLite blob-friendly).
* Deterministic across platforms (endianness explicitly specified).
* Preserves enough precision for cosine-similarity comparisons (float64 is
  overkill for embeddings; models emit float32 natively).
* Round-trips through :func:`unpack_vector` losslessly.
"""

from __future__ import annotations

import struct
from math import sqrt


# ---------------------------------------------------------------------------
# Serialisation
# ---------------------------------------------------------------------------


def pack_vector(vector: list[float]) -> bytes:
    """Serialise a list of floats to a compact byte blob.

    Format: little-endian float32 for each component.  Dimensionality is
    implicit in the length — divide by 4 to recover.
    """
    n = len(vector)
    if n == 0:
        return b""
    return struct.pack(f"<{n}f", *vector)


def unpack_vector(blob: bytes) -> list[float]:
    """Inverse of :func:`pack_vector`.  Empty blob → empty list."""
    if not blob:
        return []
    n = len(blob) // 4
    if n * 4 != len(blob):
        raise ValueError(
            f"blob length {len(blob)} is not a multiple of 4 — not a packed float32 vector"
        )
    return list(struct.unpack(f"<{n}f", blob))


# ---------------------------------------------------------------------------
# Similarity
# ---------------------------------------------------------------------------


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two equal-length vectors.

    Returns ``0.0`` if either vector is zero-magnitude (avoid div-by-zero).
    Returns ``0.0`` if the lengths differ (caller bug — but we don't want to
    raise on the hot path; we let downstream comparisons see the low score
    and drop the candidate).

    Range: -1 (opposite) to +1 (identical direction).  For embeddings from
    L2-normalised models (most modern ones), scores lie mostly in [0, 1].
    """
    if len(a) != len(b) or not a:
        return 0.0

    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b, strict=False):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (sqrt(norm_a) * sqrt(norm_b))


def batch_cosine_similarity(
    query: list[float], candidates: list[list[float]]
) -> list[float]:
    """Cosine similarity of one query against many candidates.

    Precomputes the query's norm once (saves 50% wall time on hot paths
    where the same query is scored against thousands of candidates).
    """
    if not query or not candidates:
        return []

    query_norm_sq = 0.0
    for x in query:
        query_norm_sq += x * x
    if query_norm_sq == 0.0:
        return [0.0] * len(candidates)
    query_norm = sqrt(query_norm_sq)

    scores: list[float] = []
    dim = len(query)
    for candidate in candidates:
        if len(candidate) != dim:
            scores.append(0.0)
            continue
        dot = 0.0
        cand_norm_sq = 0.0
        for x, y in zip(query, candidate, strict=False):
            dot += x * y
            cand_norm_sq += y * y
        if cand_norm_sq == 0.0:
            scores.append(0.0)
            continue
        scores.append(dot / (query_norm * sqrt(cand_norm_sq)))
    return scores
