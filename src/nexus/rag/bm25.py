"""Pure-Python BM25 (Okapi variant).  Zero external deps.

Formula
-------

For a query Q against document D::

    score(Q, D) = Σ_{q ∈ Q}  IDF(q) · (f(q, D) · (k1 + 1)) /
                              (f(q, D) + k1 · (1 − b + b · |D| / avgdl))

Where:

* ``f(q, D)`` — term frequency of ``q`` in ``D``.
* ``|D|`` — document length in tokens.
* ``avgdl`` — mean document length across the corpus.
* ``IDF(q) = log(1 + (N − df(q) + 0.5) / (df(q) + 0.5))`` — with the
  ``+1`` smoothing to keep values positive.
* ``k1`` — term-frequency saturation.  Higher = less saturation.  1.5 is
  the standard Elasticsearch default.
* ``b`` — length normalisation.  1.0 = full normalisation, 0 = none.
  0.75 is standard.

Not a full-text search engine.  We keep the corpus + IDF in memory and
score against it; that's the M3 pattern (thousands of chunks per
collection, not millions).  Millions land in LanceDB in M4+.
"""

from __future__ import annotations

import math
import re
from typing import Iterable

# Simple tokenizer: lowercase, split on word boundaries.  No stemming, no
# stop-word removal — those choices are domain-dependent and the caller
# can pre-tokenize their content if they want more.
_TOKEN_RE = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    """Lowercase word-boundary tokenizer.  Public because the RAG service
    tokenizes queries with the exact same function to guarantee alignment
    with the persisted chunk tokens."""
    if not text:
        return []
    return _TOKEN_RE.findall(text.lower())


class BM25:
    """Okapi BM25 scoring over an in-memory tokenised corpus."""

    def __init__(
        self,
        corpus_tokens: list[list[str]],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.corpus = corpus_tokens
        self.k1 = float(k1)
        self.b = float(b)
        self.N = len(corpus_tokens)

        if self.N == 0:
            self.avgdl = 0.0
            self.idf: dict[str, float] = {}
            self.doc_freqs: list[dict[str, int]] = []
            self.doc_lens: list[int] = []
            return

        # Per-document term frequency table + document lengths.
        self.doc_lens = [len(d) for d in corpus_tokens]
        self.avgdl = sum(self.doc_lens) / self.N

        # Compute term frequencies per doc + document frequencies.
        self.doc_freqs = []
        df: dict[str, int] = {}
        for doc in corpus_tokens:
            tf: dict[str, int] = {}
            seen: set[str] = set()
            for term in doc:
                tf[term] = tf.get(term, 0) + 1
                if term not in seen:
                    seen.add(term)
                    df[term] = df.get(term, 0) + 1
            self.doc_freqs.append(tf)

        # IDF with +1 smoothing.
        self.idf = {
            term: math.log(1 + (self.N - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score(self, query_tokens: Iterable[str], doc_idx: int) -> float:
        """Score one document.  Returns 0.0 for out-of-range indices."""
        if self.N == 0 or doc_idx < 0 or doc_idx >= self.N:
            return 0.0
        tf = self.doc_freqs[doc_idx]
        doc_len = self.doc_lens[doc_idx]
        avgdl = max(self.avgdl, 1e-9)
        score = 0.0
        for term in query_tokens:
            f = tf.get(term, 0)
            if f == 0:
                continue
            idf = self.idf.get(term, 0.0)
            numerator = f * (self.k1 + 1)
            denominator = f + self.k1 * (1 - self.b + self.b * doc_len / avgdl)
            score += idf * numerator / denominator
        return score

    def top_k(
        self,
        query_tokens: list[str],
        *,
        k: int = 10,
    ) -> list[tuple[int, float]]:
        """Return ``[(doc_idx, score), ...]`` sorted descending by score.

        Documents with zero score are excluded (nothing in the query hit
        them at all).  When the corpus is empty, returns ``[]``.
        """
        if self.N == 0 or not query_tokens:
            return []

        # Score every doc, filter zeros, sort.  For M3 scale (thousands)
        # this is fine — under 50 ms for 10k docs.  For larger corpora,
        # we'd invert the term index (posting lists) and score only
        # candidates that share any query term.  Deferred to M4+.
        scored: list[tuple[int, float]] = []
        for i in range(self.N):
            s = self.score(query_tokens, i)
            if s > 0:
                scored.append((i, s))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[: max(1, k)]
