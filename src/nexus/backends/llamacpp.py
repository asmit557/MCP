"""llama.cpp server adapter.

The ``llama-server`` binary from llama.cpp exposes an OpenAI-compatible
API at ``http://localhost:8080/v1``.  Single model per process — the
one you launched the server with — so ``/v1/models`` returns exactly
one entry.

Notable differences:

* No API key.
* Streaming, tools (limited by GGUF template), JSON mode via
  ``response_format={"type": "json_object"}``.
* Embeddings supported when the model is loaded with ``--embedding``.
* ``supports_vision`` depends on the loaded GGUF; we flag ``False`` to
  be conservative — users can override in the model info if they
  loaded a Llava-style model.
"""

from __future__ import annotations

from typing import ClassVar

from nexus.backends.openai_compat import OpenAICompatibleBackend


class LlamaCppBackend(OpenAICompatibleBackend):
    """Adapter for the llama-server (llama.cpp) HTTP endpoint."""

    name: ClassVar[str] = "llamacpp"
    kind: ClassVar = "local"
    supports_tools: ClassVar = True
    supports_structured_output: ClassVar = True
    supports_streaming: ClassVar = True
    supports_embeddings: ClassVar = True
    supports_vision: ClassVar = False

    default_base_url: ClassVar[str] = "http://localhost:8080"
