"""DeepSeek adapter.

DeepSeek serves its own frontier reasoning + chat models
(``deepseek-chat``, ``deepseek-reasoner``) via an OpenAI-compatible API
at ``https://api.deepseek.com``.  Chat, streaming, tools, and JSON mode
work through the base adapter.  No embeddings.

The ``deepseek-reasoner`` model returns an extra ``reasoning_content``
field in its response; the base adapter ignores it (we don't surface
chain-of-thought via :class:`GenerationResponse` in Nexus).  Callers
who want reasoning traces can read the ``raw`` payload on the response.
"""

from __future__ import annotations

from typing import ClassVar

from nexus.backends.openai_compat import OpenAICompatibleBackend


class DeepSeekBackend(OpenAICompatibleBackend):
    """Adapter for api.deepseek.com."""

    name: ClassVar[str] = "deepseek"
    supports_tools: ClassVar = True
    supports_structured_output: ClassVar = True
    supports_streaming: ClassVar = True
    supports_embeddings: ClassVar = False
    supports_vision: ClassVar = False

    default_base_url: ClassVar[str] = "https://api.deepseek.com"
