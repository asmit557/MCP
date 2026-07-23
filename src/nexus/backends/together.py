"""Together AI adapter.

Together hosts a broad catalogue of open-weights models (Llama, Mixtral,
DeepSeek, Qwen, WizardLM, StripedHyena, etc.) behind an OpenAI-compatible
API at ``https://api.together.xyz/v1``.  Chat, streaming, tools, JSON
mode, and embeddings all work through the base adapter.

Notable quirks:

* Together's ``/v1/models`` list is huge — hundreds of models across
  many families.  We surface everything the base adapter returns and
  let the router filter by capability.
* Tool use is supported on Llama-3.1 / 3.3 and Mixtral-8x22b.  Other
  models will hallucinate arguments; ``supports_tools`` is left True
  and callers should stick to known-tool-use models.
"""

from __future__ import annotations

from typing import ClassVar

from nexus.backends.openai_compat import OpenAICompatibleBackend


class TogetherBackend(OpenAICompatibleBackend):
    """Adapter for api.together.xyz."""

    name: ClassVar[str] = "together"
    supports_tools: ClassVar = True
    supports_structured_output: ClassVar = True
    supports_streaming: ClassVar = True
    supports_embeddings: ClassVar = True
    supports_vision: ClassVar = True

    default_base_url: ClassVar[str] = "https://api.together.xyz"
