"""Self-consistency sampling — ``solve_consistently``.

Sample the same prompt N times at moderate temperature, aggregate the
answers via majority vote (for closed-form outputs) or semantic medoid
(for open-ended outputs).  Well-established accuracy boost for math /
logic / factual tasks — the shared "correct" reasoning path lands the
majority of samples in the same region of answer space; incidental errors
disagree.

Aggregation modes
-----------------

* ``exact_match`` — count exact-string occurrences of extracted answers,
  return the mode.  Best for numeric, boolean, or single-token answers.
* ``semantic`` — embed all answers, pick the medoid (the answer whose
  vector has the highest mean cosine to the others).  Handles paraphrases
  — three samples saying the same thing in different words all cluster.
* ``auto`` — semantic if an :class:`EmbeddingService` is available, else
  exact-match.  Sensible default.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Literal

import structlog

from nexus.embeddings.service import (
    EmbeddingError,
    EmbeddingService,
    EmbeddingUnavailableError,
)
from nexus.reasoning.cot_offload import ReasoningError, strip_think_tags
from nexus.router.base import RouteConstraints
from nexus.router.pipeline import RouterPipeline
from nexus.utils.async_helpers import gather_with_concurrency
from nexus.vectorstore.utils import cosine_similarity

_log = structlog.get_logger(__name__)


AggregateMethod = Literal["exact_match", "semantic", "auto"]


# ---------------------------------------------------------------------------
# Result record
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ConsistencyResult:
    """What :func:`solve_consistently` returns."""

    answer: str
    """The chosen answer — mode for exact-match, medoid for semantic."""

    confidence: float
    """Vote share in ``[0, 1]`` — proportion of successful samples that
    agreed with the winner.  Below ~0.5 means the model was unstable on
    this prompt; consider raising ``samples`` or lowering ``temperature``."""

    samples: list[str]
    """Every extracted answer (successful samples only), in submission
    order.  Consumers can inspect for outlier analysis."""

    vote_counts: dict[str, int]
    """Answer → count map.  For semantic mode, the winner appears with its
    cluster size and ``"other"`` collects everything below the similarity
    threshold."""

    aggregate_method: str
    """Which method actually ran — ``"exact_match"``, ``"semantic"``, or
    ``"fallback"`` if we degraded from semantic (e.g. embeddings down)."""

    successful_samples: int
    failed_samples: int

    total_cost_usd: Decimal
    total_latency_ms: int
    """Wall-clock time.  Roughly the *slowest* sample when concurrency is
    high enough — not the sum, since samples run in parallel."""


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Cosine similarity above which two answers are considered "in the same
# cluster" during semantic aggregation.  Modern L2-normalised embeddings
# put paraphrases well above 0.85; distinct answers usually land below.
_CLUSTER_THRESHOLD: float = 0.85

# Bounded concurrency on the sample fan-out.  Higher = faster wall-clock
# but risks rate-limiting cloud backends and stresses local ones.
_DEFAULT_CONCURRENCY: int = 4


# ---------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------


async def solve_consistently(
    pipeline: RouterPipeline,
    problem: str,
    *,
    samples: int = 5,
    model: str | None = None,
    system: str | None = None,
    temperature: float = 0.8,
    max_tokens: int | None = None,
    extractor_prompt: str | None = None,
    aggregate: AggregateMethod = "auto",
    embeddings: EmbeddingService | None = None,
    concurrency: int = _DEFAULT_CONCURRENCY,
    strip_reasoning: bool = True,
) -> ConsistencyResult:
    """Sample ``problem`` N times, aggregate the answers.

    Args:
        pipeline:         The router pipeline.
        problem:          The task/question.
        samples:          How many independent samples to draw.
                          Recommend 5-10 for math/logic; 3-5 for open-ended.
        model:            Qualified model.  ``None`` uses the router's
                          default choice (per task-type classification).
        system:           Optional system prompt.
        temperature:      Sampling temp.  Default 0.8 → enough variety to
                          expose disagreement, not so high that outputs are
                          random.
        max_tokens:       Per-sample output cap.  None = model default.
        extractor_prompt: If given, run a second call per sample to pull
                          the final answer.  Useful when the model wraps its
                          answer in explanation prose.  Example:
                          ``"Extract only the final numeric answer from
                          the response below."``.
        aggregate:        ``exact_match``, ``semantic``, or ``auto``.
        embeddings:       Required for ``semantic`` (and used by ``auto``).
        concurrency:      How many samples run in parallel.
        strip_reasoning:  When True (default), pass each sample through
                          :func:`strip_think_tags` before aggregation.
                          Reasoning models otherwise flood the answer with
                          their scratchpad content.

    Returns:
        :class:`ConsistencyResult` — winner + confidence + full sample set.

    Raises:
        :class:`ReasoningError` if every sample fails.
    """
    if samples < 1:
        raise ValueError("samples must be >= 1")

    prefer_models = [model] if model else []
    constraints = RouteConstraints(prefer_models=prefer_models)
    start = asyncio.get_event_loop().time()

    # ---- Sample generation ----
    async def _one_sample() -> tuple[str, Decimal, int] | Exception:
        try:
            response = await pipeline.run(
                prompt=problem,
                system=system,
                temperature=temperature,
                max_tokens=max_tokens,
                constraints=constraints,
            )
        except Exception as exc:  # noqa: BLE001
            return exc

        raw = response.content
        if strip_reasoning:
            raw, _ = strip_think_tags(raw)

        if extractor_prompt is not None:
            try:
                extracted = await pipeline.run(
                    prompt=f"{extractor_prompt}\n\n---\nResponse to extract from:\n{raw}",
                    temperature=0.0,
                    max_tokens=200,
                    constraints=constraints,
                )
                answer_text = extracted.content.strip()
                total_cost = response.cost_usd + extracted.cost_usd
                total_latency = response.latency_ms + extracted.latency_ms
            except Exception as exc:  # noqa: BLE001
                return exc
        else:
            answer_text = raw.strip()
            total_cost = response.cost_usd
            total_latency = response.latency_ms
        return answer_text, total_cost, total_latency

    results = await gather_with_concurrency(
        concurrency,
        [_one_sample() for _ in range(samples)],
        return_exceptions=False,  # our task swallows its own exceptions
    )

    successful: list[str] = []
    total_cost = Decimal("0")
    max_latency = 0
    failed = 0
    for item in results:
        if isinstance(item, Exception):
            failed += 1
            _log.debug("solve_consistently.sample_failed", error=str(item)[:200])
            continue
        answer, cost, latency = item
        successful.append(answer)
        total_cost += cost
        max_latency = max(max_latency, latency)

    if not successful:
        raise ReasoningError(
            f"all {samples} sample(s) failed; last error: "
            f"{results[-1] if results else 'unknown'}"
        )

    # ---- Aggregate ----
    resolved_method = aggregate
    if resolved_method == "auto":
        resolved_method = "semantic" if embeddings is not None else "exact_match"

    if resolved_method == "semantic":
        if embeddings is None:
            _log.debug("solve_consistently.semantic_without_embeddings_fallback")
            winner, votes, counts, method_used = _exact_match_vote(successful)
        else:
            try:
                winner, votes, counts = await _semantic_medoid(successful, embeddings)
                method_used = "semantic"
            except (EmbeddingError, EmbeddingUnavailableError) as exc:
                _log.info(
                    "solve_consistently.embed_failed_fallback_exact",
                    error=str(exc)[:200],
                )
                winner, votes, counts, method_used = _exact_match_vote(successful)
    else:
        winner, votes, counts, method_used = _exact_match_vote(successful)

    confidence = votes / max(len(successful), 1)
    wall_time_ms = int((asyncio.get_event_loop().time() - start) * 1000)

    return ConsistencyResult(
        answer=winner,
        confidence=round(confidence, 3),
        samples=successful,
        vote_counts=counts,
        aggregate_method=method_used,
        successful_samples=len(successful),
        failed_samples=failed,
        total_cost_usd=total_cost,
        total_latency_ms=wall_time_ms,
    )


# ---------------------------------------------------------------------------
# Aggregation strategies
# ---------------------------------------------------------------------------


def _exact_match_vote(
    answers: list[str],
) -> tuple[str, int, dict[str, int], str]:
    """Count exact-string occurrences; return mode + counts.

    Case-insensitive matching after stripping surrounding whitespace, since
    ``"42"``, ``" 42 "``, and ``"42\\n"`` should tally together for a numeric
    prompt.  Ties are broken by first occurrence (Python dict insert order).
    """
    counts: dict[str, int] = {}
    canonical_of: dict[str, str] = {}
    for a in answers:
        key = a.strip().lower()
        # Remember the first surface form we saw for the canonical key —
        # that's what we display as the winner.
        if key not in canonical_of:
            canonical_of[key] = a.strip()
        counts[key] = counts.get(key, 0) + 1

    winner_key = max(counts, key=lambda k: counts[k])
    winner_answer = canonical_of[winner_key]
    display_counts = {canonical_of[k]: v for k, v in counts.items()}
    return winner_answer, counts[winner_key], display_counts, "exact_match"


async def _semantic_medoid(
    answers: list[str],
    embeddings: EmbeddingService,
) -> tuple[str, int, dict[str, int]]:
    """Pick the answer with highest mean cosine similarity to the others.

    Then count how many answers cluster with it (similarity above
    :data:`_CLUSTER_THRESHOLD`).  ``other`` collects everything below.

    Trivially degrades to a single-element vote when N=1.
    """
    if len(answers) == 1:
        return answers[0], 1, {answers[0]: 1}

    vectors = await embeddings.embed(answers)
    n = len(answers)
    means: list[float] = [0.0] * n
    # Compute pairwise similarities.  O(n^2) — fine at M2 scale (samples <= 20).
    for i in range(n):
        total = 0.0
        for j in range(n):
            if i == j:
                continue
            total += cosine_similarity(vectors[i], vectors[j])
        means[i] = total / (n - 1)

    # Winner: highest mean similarity to peers (the "typical" answer).
    winner_idx = max(range(n), key=lambda i: means[i])
    winner_vec = vectors[winner_idx]

    # Cluster size: how many peers cluster with the winner.
    cluster_size = 1  # itself
    other = 0
    for j in range(n):
        if j == winner_idx:
            continue
        if cosine_similarity(winner_vec, vectors[j]) >= _CLUSTER_THRESHOLD:
            cluster_size += 1
        else:
            other += 1

    counts: dict[str, int] = {answers[winner_idx]: cluster_size}
    if other:
        counts["<other>"] = other
    return answers[winner_idx], cluster_size, counts
