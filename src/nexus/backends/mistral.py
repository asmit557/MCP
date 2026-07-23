"""Mistral AI adapter.

Mistral's own hosted API at ``https://api.mistral.ai`` speaks
OpenAI-compatible chat completions.  It hosts Mistral's frontier models
(``mistral-large-latest``, ``mistral-small-latest``, ``ministral-*``),
the Codestral code models, and an embedding model.

Streaming, tools, and JSON mode are all supported through the base
adapter.  Mistral uses ``x-api-key`` for some legacy endpoints but the
newer OpenAI-compat surface accepts ``Authorization: Bearer``, so no
header override is needed.
"""

from __future__ import annotations

from typing import ClassVar

from nexus.backends.openai_compat import OpenAICompatibleBackend


class MistralBackend(OpenAICompatibleBackend):
    """Adapter for api.mistral.ai."""

    name: ClassVar[str] = "mistral"
    supports_tools: ClassVar = True
    supports_structured_output: ClassVar = True
    supports_streaming: ClassVar = True
    supports_embeddings: ClassVar = True
    supports_vision: ClassVar = True
    """Pixtral models accept image inputs; text-only Mistral models
    reject them at the provider layer."""

    default_base_url: ClassVar[str] = "https://api.mistral.ai"
