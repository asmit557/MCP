"""Per-model pricing and cost estimation.

Every backend call records a ``cost_usd`` in its trace.  We compute this
locally from token counts × a per-model rate rather than trusting the
provider's response (many providers don't report cost at all, and their
sub-cent rounding differs).

Local models always cost ``0``.  This is what makes the "savings vs
all-cloud" number on the dashboard meaningful — we compare the actual local
run against the counterfactual "what would this have cost on GPT-4o".

Prices below are per **1M tokens** in USD, sourced from provider pricing pages
at the time of writing.  Updates:

- Prices change.  We treat this table as data that ships with the package but
  can be overridden via ``~/.nexus/config/pricing.yaml`` at runtime.  That
  loader is added in M1 alongside the rest of the config system.
- Unknown models fall back to ``UNKNOWN_PRICING`` (0.0), which under-estimates.
  We log a one-time warning per unknown model to nudge users to update the
  table.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

import structlog

_log = structlog.get_logger(__name__)


@dataclass(frozen=True, slots=True)
class ModelPricing:
    """Cost per 1M input / output tokens, in USD."""

    input_per_million: Decimal
    output_per_million: Decimal
    # Some providers charge different rates for cached vs uncached input tokens
    # (OpenAI, Anthropic prompt caching).  We record here but don't wire it in
    # until F4 semantic cache lands with the accounting hook.
    cached_input_per_million: Decimal | None = None


# ---------------------------------------------------------------------------
# Static pricing table (source of truth in M0/M1; overridable via YAML later)
# ---------------------------------------------------------------------------

_ZERO = Decimal("0")

# Prices as of early 2026.  Update in-place; add new models here rather than
# in provider-specific files so the table stays a single grep-able reference.
PRICING: dict[str, ModelPricing] = {
    # --- OpenAI ------------------------------------------------------------
    "openai/gpt-4o": ModelPricing(Decimal("2.50"), Decimal("10.00"), Decimal("1.25")),
    "openai/gpt-4o-mini": ModelPricing(Decimal("0.15"), Decimal("0.60"), Decimal("0.075")),
    "openai/o1": ModelPricing(Decimal("15.00"), Decimal("60.00")),
    "openai/o1-mini": ModelPricing(Decimal("3.00"), Decimal("12.00")),
    "openai/o3-mini": ModelPricing(Decimal("1.10"), Decimal("4.40")),
    # --- Anthropic ---------------------------------------------------------
    "anthropic/claude-opus-4-7": ModelPricing(Decimal("15.00"), Decimal("75.00")),
    "anthropic/claude-sonnet-4-6": ModelPricing(Decimal("3.00"), Decimal("15.00")),
    "anthropic/claude-haiku-4-5": ModelPricing(Decimal("0.80"), Decimal("4.00")),
    # --- Groq (very cheap; hosted OSS models) ------------------------------
    "groq/llama-3.3-70b-versatile": ModelPricing(Decimal("0.59"), Decimal("0.79")),
    "groq/llama-3.1-8b-instant": ModelPricing(Decimal("0.05"), Decimal("0.08")),
    "groq/mixtral-8x7b-32768": ModelPricing(Decimal("0.24"), Decimal("0.24")),
    # --- Together / Fireworks (indicative — many models, per-family rates) -
    "together/meta-llama/Llama-3.3-70B-Instruct-Turbo": ModelPricing(
        Decimal("0.88"), Decimal("0.88")
    ),
    "fireworks/accounts/fireworks/models/llama-v3p3-70b-instruct": ModelPricing(
        Decimal("0.90"), Decimal("0.90")
    ),
    # --- DeepSeek ----------------------------------------------------------
    "deepseek/deepseek-chat": ModelPricing(Decimal("0.27"), Decimal("1.10")),
    "deepseek/deepseek-reasoner": ModelPricing(Decimal("0.55"), Decimal("2.19")),
    # --- Google Gemini -----------------------------------------------------
    "gemini/gemini-2.0-flash": ModelPricing(Decimal("0.10"), Decimal("0.40")),
    "gemini/gemini-2.5-flash": ModelPricing(Decimal("0.15"), Decimal("0.60")),
    "gemini/gemini-2.5-pro": ModelPricing(Decimal("1.25"), Decimal("5.00")),
    # --- Mistral -----------------------------------------------------------
    "mistral/mistral-large-latest": ModelPricing(Decimal("2.00"), Decimal("6.00")),
    "mistral/mistral-small-latest": ModelPricing(Decimal("0.20"), Decimal("0.60")),
    # --- Cohere ------------------------------------------------------------
    "cohere/command-r-plus": ModelPricing(Decimal("2.50"), Decimal("10.00")),
    "cohere/command-r": ModelPricing(Decimal("0.15"), Decimal("0.60")),
}

# Any qualified model name starting with one of these prefixes is treated as
# free (local inference).  We match by prefix so users don't have to enumerate
# every fine-tune / quantisation.
FREE_PROVIDER_PREFIXES: tuple[str, ...] = (
    "ollama/",
    "lmstudio/",
    "llamacpp/",
    "vllm/",
    "mlx/",
)

UNKNOWN_PRICING = ModelPricing(_ZERO, _ZERO)

_UNKNOWN_WARNED: set[str] = set()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def get_pricing(model: str) -> ModelPricing:
    """Look up pricing for a qualified model string (``"provider/model"``)."""
    if model in PRICING:
        return PRICING[model]
    if any(model.startswith(p) for p in FREE_PROVIDER_PREFIXES):
        return UNKNOWN_PRICING  # local = free
    if model not in _UNKNOWN_WARNED:
        _UNKNOWN_WARNED.add(model)
        _log.warning(
            "cost.unknown_model",
            model=model,
            hint="Add pricing to nexus.utils.cost.PRICING or a runtime overrides file.",
        )
    return UNKNOWN_PRICING


def estimate_cost(model: str, tokens_in: int, tokens_out: int) -> Decimal:
    """Estimated USD cost for a completed generation.

    Returns ``Decimal("0")`` for local models and unknown models — never
    ``None`` and never raises, because this is called on every completion and
    downstream code assumes a numeric result.
    """
    pricing = get_pricing(model)
    million = Decimal("1000000")
    cost_in = (Decimal(tokens_in) / million) * pricing.input_per_million
    cost_out = (Decimal(tokens_out) / million) * pricing.output_per_million
    return (cost_in + cost_out).quantize(Decimal("0.000001"))


def counterfactual_cloud_cost(
    tokens_in: int,
    tokens_out: int,
    reference_model: str = "openai/gpt-4o",
) -> Decimal:
    """What this call *would* have cost on ``reference_model``.

    Used by the dashboard's "savings vs all-cloud baseline" metric — the
    single number that best captures Nexus's value proposition for a user
    routing to local models.
    """
    return estimate_cost(reference_model, tokens_in, tokens_out)
