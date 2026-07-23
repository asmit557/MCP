"""vLLM adapter.

vLLM's OpenAI-compatible server runs on ``http://localhost:8000/v1`` by
default.  vLLM is the production-grade serving option: PagedAttention,
continuous batching, tensor parallelism across GPUs, high throughput.

Notable differences:

* No API key by default (users can enable one via ``--api-key`` at
  server start; the ``Authorization: Bearer`` header then flows
  through the base adapter's ``api_key_env`` config).
* Model catalogue reflects the ``--served-model-name`` arguments the
  server was launched with — typically one or a few models.
* Tools + JSON mode work when the served model has a tool-use template
  (Llama-3.1, Qwen2.5, DeepSeek-V3, etc.).
* Speculative decoding, prefix caching, and LoRA hot-swap all live at
  the server level — Nexus benefits transparently, no adapter changes
  needed.
"""

from __future__ import annotations

from typing import ClassVar

from nexus.backends.openai_compat import OpenAICompatibleBackend


class VLLMBackend(OpenAICompatibleBackend):
    """Adapter for a locally-hosted vLLM OpenAI-compatible server."""

    name: ClassVar[str] = "vllm"
    kind: ClassVar = "local"
    supports_tools: ClassVar = True
    supports_structured_output: ClassVar = True
    supports_streaming: ClassVar = True
    supports_embeddings: ClassVar = True
    supports_vision: ClassVar = True

    default_base_url: ClassVar[str] = "http://localhost:8000"
