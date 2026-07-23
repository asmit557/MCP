"""Groq adapter — fast hosted OSS models.

Groq serves Llama / Mixtral / Gemma / Qwen / DeepSeek at very high throughput
via its OpenAI-compatible endpoint at ``https://api.groq.com/openai``.  The
adapter is a thin subclass of :class:`OpenAICompatibleBackend`.

Notable differences from OpenAI:

* No embeddings — Groq is chat-only.
* Vision support depends on the model (Llama 3.2 Vision, LLaVA).  We flag
  ``supports_vision = True`` at the adapter level and let per-model
  filtering happen via name sniffing.
* Groq's ``finish_reason`` sometimes comes back as ``"eos_token"`` instead
  of the OpenAI ``"stop"``.  The base's ``_normalise_finish`` already
  handles that.
"""

from __future__ import annotations

from typing import ClassVar

from nexus.backends.base import ModelInfo
from nexus.backends.openai_compat import OpenAICompatibleBackend


class GroqBackend(OpenAICompatibleBackend):
    """Adapter for api.groq.com/openai."""

    name: ClassVar[str] = "groq"
    kind: ClassVar = "cloud"
    supports_tools: ClassVar = True
    supports_structured_output: ClassVar = True
    supports_streaming: ClassVar = True
    supports_embeddings: ClassVar = False
    supports_vision: ClassVar = True

    default_base_url: ClassVar[str] = "https://api.groq.com/openai"

    async def list_models(self) -> list[ModelInfo]:
        raw = await super().list_models()
        out: list[ModelInfo] = []
        for m in raw:
            bare = m.name.split("/", 1)[-1]
            family = _guess_family(bare)
            out.append(
                ModelInfo(
                    name=m.name,
                    provider=self.name,
                    family=family,
                    supports_tools=_model_supports_tools(bare),
                    supports_vision=_model_supports_vision(bare),
                    supports_embeddings=False,
                    parameters_b=_guess_parameters_b(bare),
                )
            )
        return out


# ---------------------------------------------------------------------------
# Model-name heuristics — same "hints, not truth" contract as Ollama.
# ---------------------------------------------------------------------------


def _guess_family(name: str) -> str | None:
    n = name.lower()
    if "llama" in n:
        return "llama"
    if "mixtral" in n:
        return "mixtral"
    if "gemma" in n:
        return "gemma"
    if "qwen" in n:
        return "qwen"
    if "deepseek" in n:
        return "deepseek"
    if "whisper" in n:
        return "whisper"
    return None


def _model_supports_tools(name: str) -> bool:
    n = name.lower()
    # Groq's tool-use model list evolves; these are the currently well-supported
    # families.  Non-listed models still work but may hallucinate arguments.
    return any(
        fam in n
        for fam in ("llama-3.3", "llama-3.1", "mixtral", "qwen", "deepseek")
    )


def _model_supports_vision(name: str) -> bool:
    n = name.lower()
    return "vision" in n or "llava" in n or "llama-3.2" in n and "vision" in n


def _guess_parameters_b(name: str) -> float | None:
    """Pull a ``-70b-`` / ``-8b-`` / ``-405b-`` style token out of the name."""
    import re

    m = re.search(r"(\d+(?:\.\d+)?)\s*[bB]\b", name)
    if not m:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None
