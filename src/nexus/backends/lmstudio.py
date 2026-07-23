"""LM Studio adapter.

LM Studio serves loaded models via an OpenAI-compatible server at
``http://localhost:1234/v1``.  Chat, streaming, tools (limited to
supported models), JSON mode, and embeddings all work through the base
adapter.

Notable differences from cloud OpenAI:

* No API key.  The base class's :meth:`_get_api_key` returns ``None``
  when ``api_key_env`` isn't set, and the base adapter omits the
  ``Authorization`` header entirely in that case.
* ``/v1/models`` reflects what's currently loaded, so the model
  catalogue is dynamic.  Health polling refreshes it periodically via
  the registry loop.
* Tool support depends on the loaded model.  We advertise ``True``
  optimistically; users targeting a non-tool-use model will get a
  runtime error on tool calls (surfaces as
  :class:`BackendBadRequestError`).
"""

from __future__ import annotations

from typing import ClassVar

from nexus.backends.openai_compat import OpenAICompatibleBackend


class LMStudioBackend(OpenAICompatibleBackend):
    """Adapter for LM Studio's local OpenAI-compatible server."""

    name: ClassVar[str] = "lmstudio"
    kind: ClassVar = "local"
    supports_tools: ClassVar = True
    supports_structured_output: ClassVar = True
    supports_streaming: ClassVar = True
    supports_embeddings: ClassVar = True
    supports_vision: ClassVar = True

    default_base_url: ClassVar[str] = "http://localhost:1234"
