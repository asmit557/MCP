"""Cognitive load estimator — predict prompt complexity 1-5.

Used for two things:

1. **Routing** — the cascade router can pick a starting tier based on
   estimated difficulty (skip the small model for level-5 prompts).
2. **User warnings** — a tool can preview "this is going to be expensive
   and slow" before submitting.

Two-strategy hybrid
-------------------

* **Heuristic** — regex keyword scoring + length + structure signals.  Zero
  dependencies, deterministic, ~50 µs per call.  Always available.
* **Semantic (optional)** — nearest-neighbour over a small labeled bank.
  Requires an :class:`EmbeddingService`.  When available, we blend the two
  scores 50/50.

Confidence
----------

When the two strategies agree closely (diff < 0.5), confidence is high
(0.9+).  Large disagreement drops it toward 0.5.  Callers threshold on this
to decide whether to fall back to a more expensive strategy (call a small
LLM to grade the prompt) or accept the answer as-is.

Scale semantics
---------------

* **Level 1** — trivial (greetings, one-word queries): ~50 output tokens.
* **Level 2** — simple factual (short answers, definitions): ~200 tokens.
* **Level 3** — standard queries (explanations, single-file code): ~500 tokens.
* **Level 4** — multi-step (analysis, comparison, larger code): ~1200 tokens.
* **Level 5** — expert / research-grade (proofs, complex systems): ~3000 tokens.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import structlog

from nexus.embeddings.service import (
    EmbeddingError,
    EmbeddingService,
    EmbeddingUnavailableError,
)
from nexus.vectorstore import InMemoryVectorStore
from nexus.vectorstore.memory import VectorEntry

_log = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Record
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class EstimateResult:
    """The estimator's verdict on one prompt."""

    level: int
    """Integer 1-5.  Clamped to that range."""

    confidence: float
    """0.0 to 1.0.  1.0 = strategies agree; drops on disagreement."""

    heuristic_score: float
    """Raw heuristic score before rounding (1.0-5.0)."""

    semantic_score: float | None
    """Raw embedding-neighbour score (1.0-5.0) if available, else ``None``."""

    estimated_tokens_out: int
    """Projected output tokens for the classified level.  Multiply by pricing
    to project cost."""

    explanation: str
    """Short human-readable reason ("length + reasoning keywords → level 4")."""


# ---------------------------------------------------------------------------
# Heuristic patterns
# ---------------------------------------------------------------------------

# Patterns that shift the score.  Ordered roughly by weight for readability.
# Each entry: (pattern, weight, label).
_PATTERNS: list[tuple[re.Pattern[str], float, str]] = [
    # ---- Level 5 boosters (proofs, deep analysis, complex systems) ----
    (re.compile(r"\bprove\b|\bproof\b|\btheorem\b|\blemma\b|\bcorollary\b", re.I), +2.5, "formal proof"),
    (re.compile(r"\bderive\b|\bderivation\b|\bproof by induction\b", re.I), +1.8, "derivation"),
    (re.compile(r"\bdesign\s+a\s+(?:distributed|byzantine|scalable|fault[- ]tolerant|concurrent)\b|\barchitect\s+a\b|\bscalable\s+system\b|\bformally\s+verify\b|\bbyzantine\s+fault\b", re.I), +2.0, "system design"),
    (re.compile(r"\banalyz(?:e|se)\s+(?:the\s+)?(?:implications|complexity|correctness)\b|\bcritically\s+evaluate\b|\bhalting\s+problem\b", re.I), +1.7, "deep analysis"),

    # ---- Level 4 boosters (multi-step reasoning, structured work) ----
    (re.compile(r"\bstep[- ]by[- ]step\b|\bwalk\s+me\s+through\b|\bshow\s+your\s+work\b", re.I), +1.4, "step-by-step reasoning"),
    (re.compile(r"\bcompare\s+and\s+contrast\b|\btrade[- ]offs?\b|\bpros\s+and\s+cons\b", re.I), +1.3, "comparative analysis"),
    (re.compile(r"\brefactor\b|\brewrite\b|\boptimi[sz]e\b|\banaly[sz]e\b", re.I), +1.0, "structural work"),
    (re.compile(r"\bfrom\s+first[- ]principles\b|\breason\s+about\b|\bevaluate\s+the\s+tradeoffs?\b", re.I), +1.0, "first-principles reasoning"),
    (re.compile(r"\bcomprehensive\s+(?:test|analysis|review|guide)\b|\bcovering\s+edge\s+cases\b", re.I), +0.8, "comprehensive request"),

    # ---- Level 3 boosters (standard queries) ----
    (re.compile(r"\bexplain\s+(?:the|how|why|what)\b|\bhow\s+does\b|\bhow\s+do\s+i\b|\bwhy\s+does\b", re.I), +0.8, "explanatory"),
    (re.compile(r"\bwrite\s+(?:a|an|the)\s+\w*\s*(?:function|class|method|script|program|query|module)\b|\bimplement\s+(?:a|the)\b", re.I), +0.8, "implementation"),
    (re.compile(r"\bsummari[sz]e\b|\bdescribe\s+how\b", re.I), +0.5, "descriptive"),

    # ---- Level 1-2 signals (short, trivial, single-word) ----
    (re.compile(r"^\s*(hi|hello|hey|thanks?|thank you|ok|okay|yes|no|sure|bye|cool|great|got it)\s*[.!?]?\s*$", re.I), -3.5, "conversational greeting"),
    (re.compile(r"^\s*what(?:'s|\s+is)\s+\d", re.I), -1.5, "trivial arithmetic"),
    (re.compile(r"^\s*(?:can\s+you|could\s+you|would\s+you|please)\s+", re.I), -0.3, "polite framing"),
]

# Length thresholds — additive.  Encoded as ``(check_fn, delta, label)`` so
# we can express both "shorter than N" and "at least N" cleanly.  Previously
# this was a sorted list keyed on ``>= threshold``, which mis-applied the
# short-prompt penalty to every prompt (all lengths ``>= 60`` matched).
_LENGTH_BUMPS: list[tuple["callable[[int], bool]", float, str]] = [
    (lambda n: n < 60, -0.5, "very short prompt"),
    (lambda n: n >= 500, +0.5, "medium-length prompt"),
    (lambda n: n >= 1500, +1.0, "long prompt"),
    (lambda n: n >= 5000, +1.5, "very long prompt"),
]


# ---------------------------------------------------------------------------
# Bootstrap examples for the semantic layer
# ---------------------------------------------------------------------------

# ~10 per level.  Balanced across domains so the embedding classifier isn't
# biased toward any one topic.
_BOOTSTRAP_EXAMPLES: dict[int, list[str]] = {
    1: [
        "hi",
        "thanks",
        "yes",
        "okay",
        "bye",
        "what's 2+2?",
        "cool",
        "sure thing",
        "no problem",
        "great",
    ],
    2: [
        "What is the capital of France?",
        "Define the term 'entropy'.",
        "Convert 50 miles to kilometers.",
        "Who wrote 'Pride and Prejudice'?",
        "What does the acronym 'RAG' stand for?",
        "Give me the current Python version's release date.",
        "How many bones are in the human body?",
        "What's the boiling point of water in Fahrenheit?",
        "Translate 'hello' to Spanish.",
        "When was the Berlin Wall built?",
    ],
    3: [
        "Explain how photosynthesis works in a paragraph.",
        "Write a Python function to reverse a string.",
        "Summarise the plot of Hamlet.",
        "How does a hash map achieve O(1) lookup on average?",
        "Explain the difference between TCP and UDP.",
        "Write a SQL query to find the top 5 users by order count.",
        "Explain what Kubernetes does in simple terms.",
        "How does OAuth 2.0 authorization code flow work?",
        "Describe the water cycle.",
        "What is the difference between weather and climate?",
    ],
    4: [
        "Compare and contrast microservices and monolithic architecture, considering scalability, deployment complexity, and team topology.",
        "Refactor this Django view to use class-based views and add proper error handling for authentication failures.",
        "Analyze the tradeoffs between eventual consistency and strong consistency in distributed databases, with concrete examples.",
        "Walk me through debugging a memory leak in a Node.js application, step by step.",
        "Write a comprehensive test suite for a rate-limiting middleware, covering edge cases.",
        "Explain the reasoning behind choosing gRPC over REST for internal service communication, with tradeoffs.",
        "Design a caching strategy for a high-traffic e-commerce product page, considering invalidation, TTLs, and cost.",
        "Break down the pros and cons of adopting event sourcing for a new user-facing feature.",
        "Given these three database schemas, recommend which one best fits a real-time analytics workload and why.",
        "Compare the trade-offs of async/await vs threading vs multiprocessing for a CPU-bound Python workload.",
    ],
    5: [
        "Prove by contradiction that the square root of 2 is irrational, showing every step.",
        "Design a distributed consensus algorithm that handles network partitions gracefully; analyze its liveness and safety properties.",
        "Derive the Black-Scholes option pricing formula from stochastic calculus first principles.",
        "Analyze the theoretical implications of the halting problem for automated program verification.",
        "Prove that P ≠ NP or explain the current state of the problem and why it remains open.",
        "Design a formally verified concurrency primitive that guarantees deadlock-freedom.",
        "Derive the equations of general relativity from the Einstein-Hilbert action.",
        "Prove that there are infinitely many prime numbers using three different techniques.",
        "Design a Byzantine fault-tolerant distributed hash table and analyze its message complexity.",
        "Derive the second law of thermodynamics from statistical mechanics.",
    ],
}


# ---------------------------------------------------------------------------
# Estimator
# ---------------------------------------------------------------------------


class CognitiveLoadEstimator:
    """Predict complexity 1-5 for a prompt."""

    # Nominal output-token projections per level.  These feed cost estimates.
    _TOKENS_PER_LEVEL: dict[int, int] = {
        1: 50,
        2: 200,
        3: 500,
        4: 1200,
        5: 3000,
    }

    # How many nearest neighbours to consult for the semantic classifier.
    _TOP_K_FOR_SEMANTIC: int = 5

    def __init__(self, embeddings: EmbeddingService | None = None) -> None:
        """
        Args:
            embeddings: Optional embedding service.  When provided AND
                ``startup`` succeeds, the estimator blends heuristic +
                semantic scores.  When absent or failed, it degrades to
                heuristic-only (still fully functional).
        """
        self._embeddings = embeddings
        self._store: InMemoryVectorStore | None = None
        self._ready_semantic = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def startup(self) -> None:
        """Embed bootstrap examples into an in-memory index.

        Idempotent + failure-tolerant: an embedding-backend outage leaves the
        estimator running in heuristic-only mode.  Retry via a fresh
        ``startup`` call once the backend recovers.
        """
        if self._embeddings is None:
            _log.debug("estimator.no_embeddings_configured")
            return

        texts: list[str] = []
        levels: list[int] = []
        for level, examples in _BOOTSTRAP_EXAMPLES.items():
            for text in examples:
                texts.append(text)
                levels.append(level)

        try:
            vectors = await self._embeddings.embed(texts)
        except (EmbeddingError, EmbeddingUnavailableError) as exc:
            _log.info(
                "estimator.embed_failed_heuristic_only",
                error=str(exc)[:200],
            )
            return

        store = InMemoryVectorStore()
        entries = [
            VectorEntry(id=f"lvl{level}_{i}", vector=vec, metadata={"level": level, "text": text})
            for i, (level, vec, text) in enumerate(zip(levels, vectors, texts, strict=True))
        ]
        await store.add_many(entries)
        self._store = store
        self._ready_semantic = True
        _log.info(
            "estimator.ready",
            semantic=True,
            indexed=len(entries),
            levels_covered=sorted(_BOOTSTRAP_EXAMPLES.keys()),
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def estimate(self, prompt: str) -> EstimateResult:
        """Predict complexity + tokens for ``prompt``.

        Always returns a valid result — heuristic works without embeddings.
        The semantic score is populated only when the embedding backend was
        reachable at startup + is still reachable now.
        """
        heur_score, heur_details = self._score_heuristic(prompt)

        sem_score: float | None = None
        if self._ready_semantic and self._store is not None and self._embeddings is not None:
            sem_score = await self._score_semantic(prompt)

        if sem_score is not None:
            blended = 0.5 * heur_score + 0.5 * sem_score
            diff = abs(heur_score - sem_score)
            # Confidence: 1.0 when identical, decays with diff.  At diff=2.5
            # (max possible when strategies fully disagree at extremes),
            # confidence bottoms at 0.5.
            confidence = max(0.5, 1.0 - (diff / 5.0))
        else:
            blended = heur_score
            confidence = 0.65  # heuristic-only baseline confidence

        level = _clamp_int(round(blended), 1, 5)
        tokens_out = self._TOKENS_PER_LEVEL[level]

        explanation = _build_explanation(heur_details, level, sem_score)

        return EstimateResult(
            level=level,
            confidence=round(confidence, 3),
            heuristic_score=round(heur_score, 3),
            semantic_score=round(sem_score, 3) if sem_score is not None else None,
            estimated_tokens_out=tokens_out,
            explanation=explanation,
        )

    # ------------------------------------------------------------------
    # Heuristic scoring
    # ------------------------------------------------------------------

    def _score_heuristic(self, prompt: str) -> tuple[float, list[str]]:
        """Rule-based score in [1, 5].  Returns ``(score, hit_labels)``."""
        score = 2.5  # start neutral-ish; boosts and drops push in both directions
        details: list[str] = []

        # Length bumps — each predicate independently checked.
        length = len(prompt)
        for check, delta, label in _LENGTH_BUMPS:
            if check(length):
                score += delta
                details.append(f"{label} (+{delta:.1f})" if delta > 0 else f"{label} ({delta:+.1f})")

        # Pattern hits
        for pattern, weight, label in _PATTERNS:
            if pattern.search(prompt):
                score += weight
                details.append(f"{label} ({weight:+.1f})")

        # Structural signals
        if "```" in prompt:
            score += 0.4
            details.append("code fence (+0.4)")
        if re.search(r"[∫∑∏∇∂θπ]", prompt):
            score += 0.4
            details.append("math notation (+0.4)")
        # Numbered lists / bullet asks often signal multi-step
        if re.search(r"^\s*\d+\.\s", prompt, re.MULTILINE):
            score += 0.3
            details.append("numbered items (+0.3)")

        return max(1.0, min(5.0, score)), details

    # ------------------------------------------------------------------
    # Semantic scoring
    # ------------------------------------------------------------------

    async def _score_semantic(self, prompt: str) -> float | None:
        """Return a level (1.0-5.0) from k-NN, or ``None`` on failure."""
        assert self._store is not None
        assert self._embeddings is not None
        try:
            query = await self._embeddings.embed_one(prompt)
        except (EmbeddingError, EmbeddingUnavailableError):
            return None
        if not query:
            return None

        results = self._store.search(query, k=self._TOP_K_FOR_SEMANTIC)
        if not results:
            return None

        # Weighted mean of neighbour levels — weight by similarity.
        total_weight = 0.0
        weighted_sum = 0.0
        for r in results:
            level = float(r.metadata.get("level", 3))
            w = max(r.score, 0.0)
            weighted_sum += level * w
            total_weight += w
        if total_weight == 0.0:
            return None
        return weighted_sum / total_weight


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _clamp_int(value: float, low: int, high: int) -> int:
    return max(low, min(high, int(value)))


def _build_explanation(hits: list[str], level: int, sem_score: float | None) -> str:
    """Compose a compact human-readable explanation."""
    if not hits:
        base = f"level {level}: no distinctive signals detected"
    else:
        # Cap to top 4 hits so the string doesn't balloon on very long prompts.
        shown = hits[:4]
        rest = f" (+ {len(hits) - 4} more)" if len(hits) > 4 else ""
        base = f"level {level}: " + "; ".join(shown) + rest
    if sem_score is not None:
        base += f" [semantic neighbours ~{sem_score:.1f}]"
    return base
