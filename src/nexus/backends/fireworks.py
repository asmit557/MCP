"""Fireworks AI adapter.

Fireworks serves open-weights models (Llama, Mixtral, Qwen, DeepSeek,
FireFunction) via an OpenAI-compatible API at
``https://api.fireworks.ai/inference``.  Chat, streaming, tools, JSON
mode, and embeddings all pass through the base adapter.

Model names are prefixed with ``accounts/fireworks/models/`` in the
Fireworks catalogue.  Callers can pass either the full path
(``fireworks/accounts/fireworks/models/llama-v3p3-70b-instruct``) or the
short form; the API accepts both.
"""

from __future__ import annotations

from typing import ClassVar

from nexus.backends.openai_compat import OpenAICompatibleBackend


class FireworksBackend(OpenAICompatibleBackend):
    """Adapter for api.fireworks.ai/inference."""

    name: ClassVar[str] = "fireworks"
    supports_tools: ClassVar = True
    supports_structured_output: ClassVar = True
    supports_streaming: ClassVar = True
    supports_embeddings: ClassVar = True
    supports_vision: ClassVar = True

    default_base_url: ClassVar[str] = "https://api.fireworks.ai/inference"
