"""Chain-of-thought offloading — ``think_hard``.

Idea: Claude asks Nexus "reason hard about X".  We route to a reasoning-tuned
local model (DeepSeek-R1, QwQ, o1), let it burn tokens on internal
deliberation, then return **only the final answer** to Claude.  Claude's
context stays clean; the heavy thinking happens on a model built for it.

Reasoning models mark their internal chain-of-thought with one of two
conventions:

* **``<think>...</think>`` blocks** — DeepSeek-R1, some Qwen variants.
* **Free-form reasoning followed by an "Answer:" separator** — QwQ, some
  older reasoning fine-tunes.

:func:`strip_think_tags` recognises both and returns
``(final_answer, reasoning_trace)``.  Callers pass ``include_reasoning=True``
to :func:`think_hard` if they want the trace back (rare — usually only for
debugging).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal

import structlog

from nexus.backends.base import TokenUsage
from nexus.router.base import RouteConstraints
from nexus.router.pipeline import RouterPipeline

_log = structlog.get_logger(__name__)


class ReasoningError(Exception):
    """Base class for reasoning-tool failures.

    Wraps underlying :class:`~nexus.router.NoRouteError` and similar so
    callers can catch one exception type across all reasoning helpers.
    """


# ---------------------------------------------------------------------------
# Record
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ReasoningResult:
    """What :func:`think_hard` returns."""

    answer: str
    """The stripped final answer.  This is what callers surface to users."""

    reasoning_trace: str | None
    """The raw ``<think>`` content — populated only when
    ``include_reasoning=True`` was passed."""

    model_used: str
    """Qualified model that produced the response.  May differ from the
    caller's ``model`` argument if the pipeline fell back."""

    is_reasoning_model: bool
    """Whether the responding model matched the reasoning-family heuristic.
    ``False`` means the answer may lack the thought-out quality the tool
    implies — the caller was warned about this at request time."""

    usage: TokenUsage
    cost_usd: Decimal
    latency_ms: int
    reasoning_stripped_chars: int
    """How many characters of ``<think>`` content were stripped.  A big
    number = the model actually reasoned; small = it didn't scaffold
    or was interrupted early by the budget."""


# ---------------------------------------------------------------------------
# Patterns
# ---------------------------------------------------------------------------

# ``<think>...</think>`` block — non-greedy, dotall so it spans lines.
_THINK_BLOCK_PATTERN = re.compile(
    r"<think>(.*?)</think>",
    re.DOTALL | re.IGNORECASE,
)

# Fallback: reasoning followed by an "Answer:" / "Final answer:" separator.
# Requires the separator on its own line so we don't split mid-paragraph.
_ANSWER_SEPARATOR_PATTERN = re.compile(
    r"(?:^|\n)\s*(?:Final\s+answer|Answer|Conclusion|Therefore)\s*[:.]\s*\n?(?P<answer>.+?)\Z",
    re.DOTALL | re.IGNORECASE,
)

# Reasoning-model family sniff — matches on the qualified model name.
# Not exhaustive; new families get added as they ship.
_REASONING_MODEL_PATTERN = re.compile(
    r"(?:^|/|-)(?:r1|qwq|o1|o3|reasoner|reasoning)(?:$|-|:|\d)",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------


def is_reasoning_model(qualified_model: str) -> bool:
    """Return whether the model name looks like a reasoning-tuned variant.

    Matches ``ollama/deepseek-r1:14b``, ``ollama/qwq:32b``, ``openai/o1``,
    ``openai/o3-mini``, ``deepseek/deepseek-reasoner``, and similar.
    Heuristic; falls back to ``False`` on ambiguous names.
    """
    return bool(_REASONING_MODEL_PATTERN.search(qualified_model))


def strip_think_tags(text: str) -> tuple[str, str | None]:
    """Split reasoning-model output into ``(final_answer, reasoning_trace)``.

    Handles both conventions:

    * ``<think>...</think>`` blocks — extracted verbatim; the remainder is
      treated as the answer.  Multiple blocks concatenated.
    * ``Answer: ...`` separator — content before is reasoning, content after
      is answer.

    If neither pattern matches, the whole text is returned as the answer and
    trace is ``None`` — the model didn't scaffold its reasoning, so there's
    nothing structured to strip.
    """
    if not text:
        return "", None

    # Pattern 1: <think> blocks (may appear multiple times in a stream).
    think_matches = list(_THINK_BLOCK_PATTERN.finditer(text))
    if think_matches:
        reasoning = "\n\n".join(m.group(1).strip() for m in think_matches)
        # Remove every block from the text; what's left is the answer.
        answer = _THINK_BLOCK_PATTERN.sub("", text).strip()
        return answer, reasoning

    # Pattern 2: "Answer:" style separator.
    sep_match = _ANSWER_SEPARATOR_PATTERN.search(text)
    if sep_match:
        answer = sep_match.group("answer").strip()
        reasoning = text[: sep_match.start()].strip()
        # Guard: if there's no substantive reasoning before the separator,
        # treat as an unscaffolded response.
        if len(reasoning) < 20:
            return text.strip(), None
        return answer, reasoning

    # No structure — return the whole thing.
    return text.strip(), None


# ---------------------------------------------------------------------------
# Main entry — think_hard
# ---------------------------------------------------------------------------


async def think_hard(
    pipeline: RouterPipeline,
    problem: str,
    *,
    model: str | None = None,
    default_model: str = "ollama/deepseek-r1:14b",
    budget_tokens: int = 10000,
    include_reasoning: bool = False,
    system: str | None = None,
    temperature: float = 0.6,
) -> ReasoningResult:
    """Extended reasoning via a reasoning-tuned model.

    Args:
        pipeline:          The base router pipeline.
        problem:           The task/question to reason about.
        model:             Explicit qualified model to use.  When ``None``,
                           ``default_model`` is used.
        default_model:     Fallback model when ``model`` is unspecified.
                           Change per NexusApp default in wiring.
        budget_tokens:     Max output tokens.  Reasoning models eat *lots* —
                           default 10k gives room for multi-page scratchpads.
        include_reasoning: If True, the returned ``reasoning_trace`` is
                           populated with the stripped ``<think>`` content.
                           Default False: Claude's context stays clean.
        system:            Optional system prompt.  A gentle reasoning
                           instruction is appended.
        temperature:       Sampling temperature.  Reasoning models like
                           moderate temperatures (0.5-0.7); default 0.6.

    Returns:
        :class:`ReasoningResult` with the final answer + metadata.

    Raises:
        :class:`ReasoningError` if the underlying pipeline fails.  The raw
        exception is available via ``.__cause__``.
    """
    chosen_model = model or default_model

    is_reasoning = is_reasoning_model(chosen_model)
    if not is_reasoning:
        _log.warning(
            "think_hard.non_reasoning_model",
            model=chosen_model,
            hint="answer may lack scaffolded reasoning; pass model= to override",
        )

    # System prompt scaffolding — nudges even non-reasoning models toward
    # step-by-step behaviour.  Reasoning-tuned models mostly ignore this
    # (they scaffold regardless), but it doesn't hurt them.
    reasoning_instruction = (
        "Take your time. Think through the problem step by step before "
        "answering. Break the reasoning into small logical steps."
    )
    combined_system = (
        f"{system.rstrip()}\n\n{reasoning_instruction}" if system else reasoning_instruction
    )

    try:
        response = await pipeline.run(
            prompt=problem,
            system=combined_system,
            temperature=temperature,
            max_tokens=budget_tokens,
            constraints=RouteConstraints(prefer_models=[chosen_model]),
        )
    except Exception as exc:  # noqa: BLE001
        raise ReasoningError(f"think_hard pipeline failed: {exc}") from exc

    answer, reasoning = strip_think_tags(response.content)
    stripped_chars = (len(reasoning) if reasoning else 0)

    return ReasoningResult(
        answer=answer,
        reasoning_trace=reasoning if include_reasoning else None,
        model_used=response.model_used,
        is_reasoning_model=is_reasoning,
        usage=response.usage,
        cost_usd=response.cost_usd,
        latency_ms=response.latency_ms,
        reasoning_stripped_chars=stripped_chars,
    )
