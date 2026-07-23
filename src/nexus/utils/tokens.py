"""Token counting with graceful fallbacks per provider.

We count tokens in two places:

1. **Cost estimation** — the pricing table charges per 1M tokens, so we need
   an approximation of ``tokens_in + tokens_out`` even for models whose exact
   tokeniser we don't have (Ollama, Groq, Anthropic, etc.).
2. **Cache sizing** — bounding memory for the semantic cache means we skip
   caching entries whose ``response.length`` blows past a threshold.

Priority order for any request:

1. **Tiktoken by model name** (OpenAI, and often close-enough for others).
2. **Tiktoken with encoding fallback** — ``cl100k_base`` for older, ``o200k_base``
   for GPT-4o family.
3. **Character heuristic** — 4 characters ≈ 1 token for English/code.  Loose
   but never blows up.

Anthropic ships a proper tokeniser via their SDK, but it requires an API round
trip for exact counts.  We accept the tiktoken approximation for now — cost
math and cache sizing don't need cryptographic accuracy.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

import structlog
import tiktoken

_log = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Encoding resolution
# ---------------------------------------------------------------------------

# When the model name doesn't map to a known tiktoken encoding, use these
# defaults keyed by provider prefix.  Ordered — first match wins.
_PROVIDER_ENCODING_HINTS: list[tuple[str, str]] = [
    ("openai/gpt-4o", "o200k_base"),
    ("openai/o1", "o200k_base"),
    ("openai/o3", "o200k_base"),
    ("openai/", "cl100k_base"),
    # For non-OpenAI providers, cl100k is a decent approximation for English
    # text and code.  Local Llama/Qwen use SentencePiece with slightly
    # different token counts, but the delta is <10% for typical prompts.
    ("groq/", "cl100k_base"),
    ("together/", "cl100k_base"),
    ("fireworks/", "cl100k_base"),
    ("openrouter/", "cl100k_base"),
    ("deepseek/", "cl100k_base"),
    ("ollama/", "cl100k_base"),
    ("lmstudio/", "cl100k_base"),
    ("anthropic/", "cl100k_base"),
    ("gemini/", "cl100k_base"),
]

_DEFAULT_ENCODING = "cl100k_base"


@lru_cache(maxsize=32)
def _get_encoding(model_or_encoding: str) -> tiktoken.Encoding:
    """Return the best tiktoken encoding for the given qualified model name.

    Cached — encoding objects are heavy (~2 MB of tables).
    """
    # If caller already passed a known encoding name, use it directly.
    try:
        return tiktoken.get_encoding(model_or_encoding)
    except (ValueError, KeyError):
        pass

    # Try exact model lookup (works for OpenAI-native names).
    try:
        # tiktoken expects bare model names, not "openai/gpt-4o"
        bare_name = model_or_encoding.split("/", 1)[-1]
        return tiktoken.encoding_for_model(bare_name)
    except (ValueError, KeyError):
        pass

    # Provider-hint fallback.
    for prefix, encoding_name in _PROVIDER_ENCODING_HINTS:
        if model_or_encoding.startswith(prefix):
            return tiktoken.get_encoding(encoding_name)

    _log.debug(
        "tokens.encoding_fallback",
        model=model_or_encoding,
        fallback=_DEFAULT_ENCODING,
    )
    return tiktoken.get_encoding(_DEFAULT_ENCODING)


# ---------------------------------------------------------------------------
# Public counting API
# ---------------------------------------------------------------------------


def count_tokens(text: str, model: str = _DEFAULT_ENCODING) -> int:
    """Best-effort token count for a single string."""
    if not text:
        return 0
    try:
        return len(_get_encoding(model).encode(text))
    except Exception as exc:  # noqa: BLE001 — never let counting crash callers
        _log.warning("tokens.count_failed", model=model, error=str(exc))
        return _character_approximation(text)


def count_message_tokens(messages: list[dict[str, Any]], model: str = _DEFAULT_ENCODING) -> int:
    """Approximate token count for a chat-formatted message list.

    OpenAI's spec is roughly ``sum(len(content)) + 4 tokens per message + 2``
    for the priming overhead; we use that heuristic across all providers.
    Off by a few percent for local models but predictable enough for budgets.
    """
    if not messages:
        return 0
    enc = _get_encoding(model)
    total = 0
    per_message_overhead = 4  # <role> + <content> + separator tokens
    for msg in messages:
        total += per_message_overhead
        for value in msg.values():
            if isinstance(value, str):
                total += len(enc.encode(value))
            elif isinstance(value, list):
                # Multimodal content parts: [{type: "text", text: ...}, ...]
                for part in value:
                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                        total += len(enc.encode(part["text"]))
    total += 2  # assistant priming
    return total


# ---------------------------------------------------------------------------
# Fallback heuristic
# ---------------------------------------------------------------------------

_WHITESPACE = re.compile(r"\s+")


def _character_approximation(text: str) -> int:
    """When tiktoken itself dies, fall back to a character heuristic.

    Roughly 4 chars / token for English + code, so ``len(text) // 4`` is a
    conservative floor.  We nudge upward slightly for whitespace-heavy inputs.
    """
    stripped = _WHITESPACE.sub("", text)
    return max(1, len(stripped) // 3 + 1)
