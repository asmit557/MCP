"""Speculative cascade — cheap-first, escalate on low verifier confidence.

Fires the smallest tier first, scores confidence via LLM-as-judge, escalates
to the next tier only when confidence is below the tier's threshold.  The
terminal tier is always accepted (no infinite escalation).

Value proposition
-----------------

For tasks that are genuinely easy, we pay only the small model's cost + one
tiny judge call.  For hard tasks, we still land on the frontier answer but
with the small model's aborted attempt logged as a trail entry — invaluable
for post-hoc analysis (which tasks turn out to be easy, which don't).

Design decisions
----------------

* **LLM-as-judge verifier**.  Portable, no model cooperation required.
  Log-prob-based and self-consistency-based verifiers are richer signals
  but require model support or multiple samples — deferred.
* **Terminal tier is always accepted.**  Even if the frontier answer scores
  low, we don't have a bigger stick.  Returning it is honest.
* **Verification failures escalate.**  If the judge itself errors or returns
  unparseable text, we treat it as low confidence.  Trade-off: one extra
  tier's cost in exchange for never returning an unverified answer as
  though it passed.
* **Uses :class:`RouterPipeline` internally.**  Each tier's generation goes
  through the pipeline so the fallback chain, cache, and trace attach all
  work naturally.  A tier failing to generate (bad model, network) falls
  back to the pipeline's own fallback, which typically keeps the request
  alive without visibly escalating.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

import structlog

from nexus.backends.base import GenerationResponse
from nexus.observability.tracing import current_trace, utcnow
from nexus.router.base import RouteConstraints
from nexus.router.pipeline import RouterPipeline

_log = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TierSpec:
    """One rung in the cascade ladder."""

    model: str
    """Qualified model string (``"ollama/llama3.2:3b"``)."""

    confidence_min: float = 0.0
    """Verifier score needed to accept this tier.  Set to 0.0 for the
    terminal tier (accepts unconditionally)."""


@dataclass(frozen=True, slots=True)
class TierResult:
    """Record of one tier's attempt.  Enters the cascade trail."""

    tier_index: int
    model: str
    confidence: float
    threshold: float
    accepted: bool
    content_length: int
    latency_ms: int
    tokens_in: int
    tokens_out: int
    cost_usd: Decimal
    error: str | None = None


@dataclass(frozen=True, slots=True)
class CascadeResult:
    """What :meth:`CascadePipeline.execute` returns."""

    response: GenerationResponse
    """The chosen response, from whichever tier accepted."""
    trail: list[TierResult]
    """One entry per attempted tier, in order."""
    winning_tier: int
    """Index into ``trail`` for the tier whose answer we returned."""
    total_cost_usd: Decimal
    """Sum of all tier generations + verifier calls."""
    total_latency_ms: int
    """End-to-end wall-clock, including verifier turns."""


# ---------------------------------------------------------------------------
# Judge prompt
# ---------------------------------------------------------------------------

_JUDGE_PROMPT_TEMPLATE = (
    "You are a strict grader. Rate on a scale from 0.0 to 1.0 how confident "
    "you are that the following answer is correct, complete, and helpful "
    "for the given question. Consider factual accuracy, completeness, and "
    "clarity. Respond with ONLY a single decimal number between 0.0 and 1.0. "
    "No explanation, no words, just the number.\n\n"
    "Question:\n{question}\n\n"
    "Answer:\n{answer}\n\n"
    "Confidence:"
)

# Loosely-permissive parser: grab the first sane decimal in [0, 1].  Handles
# outputs like ``"0.83"``, ``"Confidence: 0.9"``, ``"i'd say 0.72"``, ``"1"``.
_CONFIDENCE_PATTERN = re.compile(r"(?:^|[^\d.])((?:0(?:\.\d+)?)|(?:1(?:\.0+)?)|\.\d+)")


# ---------------------------------------------------------------------------
# The cascade
# ---------------------------------------------------------------------------


class CascadeError(Exception):
    """Raised when every tier fails to produce a response.

    Distinct from ``NoRouteError`` — a cascade specifically exhausts its
    tiers (which may include several fallback chains internally); the caller
    can look at ``trail`` for per-tier diagnostics.
    """

    def __init__(self, message: str, *, trail: list[TierResult]) -> None:
        super().__init__(message)
        self.trail = trail


class CascadePipeline:
    """Executor for speculative-cascade routing (F3)."""

    def __init__(
        self,
        pipeline: RouterPipeline,
        *,
        default_verifier: str | None = None,
    ) -> None:
        """
        Args:
            pipeline:         The base router pipeline used for every
                              generation (tier + verify).
            default_verifier: Qualified model to use as the judge when the
                              caller doesn't specify one.  Recommended: a
                              cheap local model (Qwen 0.5B, Llama 3.2 3B).
        """
        self._pipeline = pipeline
        self._default_verifier = default_verifier

    async def execute(
        self,
        prompt: str,
        tiers: list[TierSpec],
        *,
        system: str | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        verifier_model: str | None = None,
    ) -> CascadeResult:
        """Walk the cascade until a tier accepts (or the terminal fires)."""
        if not tiers:
            raise ValueError("cascade requires at least one tier")

        verifier = verifier_model or self._default_verifier or tiers[0].model
        started = utcnow()
        trail: list[TierResult] = []
        total_cost = Decimal("0")
        chosen: GenerationResponse | None = None
        winning_index = -1

        for i, tier in enumerate(tiers):
            is_terminal = i == len(tiers) - 1
            attempt_started = utcnow()

            # ---- Try to generate at this tier ----
            try:
                response = await self._pipeline.run(
                    prompt=prompt,
                    system=system,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    constraints=RouteConstraints(prefer_models=[tier.model]),
                )
            except Exception as exc:  # noqa: BLE001
                trail.append(
                    TierResult(
                        tier_index=i,
                        model=tier.model,
                        confidence=0.0,
                        threshold=tier.confidence_min,
                        accepted=False,
                        content_length=0,
                        latency_ms=int((utcnow() - attempt_started).total_seconds() * 1000),
                        tokens_in=0,
                        tokens_out=0,
                        cost_usd=Decimal("0"),
                        error=str(exc)[:200],
                    )
                )
                _log.info(
                    "cascade.tier_generate_failed",
                    tier_index=i,
                    model=tier.model,
                    error=str(exc)[:200],
                )
                continue

            total_cost += response.cost_usd

            # ---- Terminal tier: accept unconditionally ----
            if is_terminal:
                trail.append(
                    TierResult(
                        tier_index=i,
                        model=tier.model,
                        confidence=1.0,  # nominal — we didn't verify
                        threshold=tier.confidence_min,
                        accepted=True,
                        content_length=len(response.content),
                        latency_ms=int((utcnow() - attempt_started).total_seconds() * 1000),
                        tokens_in=response.usage.tokens_in,
                        tokens_out=response.usage.tokens_out,
                        cost_usd=response.cost_usd,
                    )
                )
                chosen = response
                winning_index = i
                break

            # ---- Non-terminal: verify + decide ----
            confidence, verify_cost = await self._verify(
                question=prompt,
                answer=response.content,
                verifier_model=verifier,
            )
            total_cost += verify_cost

            accepted = confidence >= tier.confidence_min
            trail.append(
                TierResult(
                    tier_index=i,
                    model=tier.model,
                    confidence=confidence,
                    threshold=tier.confidence_min,
                    accepted=accepted,
                    content_length=len(response.content),
                    latency_ms=int((utcnow() - attempt_started).total_seconds() * 1000),
                    tokens_in=response.usage.tokens_in,
                    tokens_out=response.usage.tokens_out,
                    cost_usd=response.cost_usd + verify_cost,
                )
            )

            if accepted:
                chosen = response
                winning_index = i
                break

            _log.debug(
                "cascade.escalating",
                tier_index=i,
                model=tier.model,
                confidence=round(confidence, 3),
                threshold=tier.confidence_min,
            )

        # ---- Result assembly ----
        if chosen is None:
            raise CascadeError(
                f"cascade exhausted all {len(tiers)} tier(s) without a response",
                trail=trail,
            )

        # Attach trail to the enclosing trace so the dashboard can render
        # "why did this cost $0.032?" without another lookup.
        _attach_cascade_to_trace(trail, winning_index, chosen)

        return CascadeResult(
            response=chosen,
            trail=trail,
            winning_tier=winning_index,
            total_cost_usd=total_cost,
            total_latency_ms=int((utcnow() - started).total_seconds() * 1000),
        )

    # ------------------------------------------------------------------
    # Verifier — LLM-as-judge
    # ------------------------------------------------------------------

    async def _verify(
        self,
        question: str,
        answer: str,
        verifier_model: str,
    ) -> tuple[float, Decimal]:
        """Ask the judge to score confidence.  Returns ``(confidence, cost_usd)``.

        Never raises.  A failure to reach the verifier returns
        ``(0.0, 0)`` — force-escalate policy.  An unparseable response
        returns the parsed value if any, else 0.0.
        """
        judge_prompt = _JUDGE_PROMPT_TEMPLATE.format(
            question=_truncate(question, 2000),
            answer=_truncate(answer, 2000),
        )
        try:
            response = await self._pipeline.run(
                prompt=judge_prompt,
                temperature=0.0,
                max_tokens=10,
                constraints=RouteConstraints(prefer_models=[verifier_model]),
            )
        except Exception as exc:  # noqa: BLE001
            _log.warning(
                "cascade.verify_failed",
                verifier=verifier_model,
                error=str(exc)[:200],
            )
            return 0.0, Decimal("0")

        value = _parse_confidence(response.content)
        return value, response.cost_usd


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parse_confidence(text: str) -> float:
    """Extract a confidence value from a judge's raw text output.

    Handles common patterns:  ``"0.83"``, ``"Confidence: 0.9"``,
    ``"i'd say 0.72"``, ``"1"``, ``".95"``.  Unparseable → 0.0 (safe:
    forces escalation).
    """
    if not text:
        return 0.0
    match = _CONFIDENCE_PATTERN.search(text)
    if not match:
        return 0.0
    try:
        value = float(match.group(1))
    except ValueError:
        return 0.0
    return max(0.0, min(1.0, value))


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "…"


def _attach_cascade_to_trace(
    trail: list[TierResult],
    winning_index: int,
    chosen: GenerationResponse,
) -> None:
    """Stamp cascade metadata on the enclosing trace."""
    tr = current_trace()
    if tr is None:
        return
    existing: dict[str, Any] = dict(tr.route_decision or {})
    existing.update(
        {
            "strategy": "cascade",
            "cascade_trail": [
                {
                    "tier_index": t.tier_index,
                    "model": t.model,
                    "confidence": round(t.confidence, 3),
                    "threshold": t.threshold,
                    "accepted": t.accepted,
                    "cost_usd": float(t.cost_usd),
                    "latency_ms": t.latency_ms,
                    "tokens_in": t.tokens_in,
                    "tokens_out": t.tokens_out,
                    "error": t.error,
                }
                for t in trail
            ],
            "winning_tier": winning_index,
            "winning_model": chosen.model_used,
        }
    )
    tr.route_decision = existing
