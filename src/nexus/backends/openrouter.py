"""OpenRouter adapter.

OpenRouter is a meta-provider: one OpenAI-compatible endpoint
(``https://openrouter.ai/api/v1``) that fans out to hundreds of models
across every provider (OpenAI, Anthropic, Google, DeepSeek, Groq,
Together, Fireworks, Mistral, Cohere, open-source hosts).

Two request headers help OpenRouter route + attribute usage:

* ``HTTP-Referer`` — the site making the request.  Optional but
  recommended so OpenRouter can show attribution in its dashboard.
* ``X-Title`` — the app name.  Also optional, also recommended.

Both default to Nexus values; users can override via
``backend.request_headers`` in YAML.

OpenRouter model names use the ``provider/model`` convention with a
double prefix through Nexus: ``openrouter/anthropic/claude-3.5-sonnet``.
The base adapter's :meth:`_strip_prefix` correctly peels only the first
segment, leaving ``anthropic/claude-3.5-sonnet`` for the wire payload.
"""

from __future__ import annotations

from typing import ClassVar

from nexus.backends.openai_compat import OpenAICompatibleBackend


class OpenRouterBackend(OpenAICompatibleBackend):
    """Adapter for openrouter.ai/api."""

    name: ClassVar[str] = "openrouter"
    supports_tools: ClassVar = True
    supports_structured_output: ClassVar = True
    supports_streaming: ClassVar = True
    supports_embeddings: ClassVar = False
    supports_vision: ClassVar = True

    default_base_url: ClassVar[str] = "https://openrouter.ai/api"

    # Defaults for OpenRouter's attribution headers.  Users can override
    # via ``request_headers`` in YAML.
    _DEFAULT_REFERER: ClassVar[str] = "https://github.com/asmit557/nexus"
    _DEFAULT_TITLE: ClassVar[str] = "Nexus MCP"

    def _default_headers(self) -> dict[str, str]:
        headers = super()._default_headers()
        # Only inject defaults if the user didn't already set them via
        # request_headers.  Case-insensitive match on the key.
        lower = {k.lower() for k in headers}
        if "http-referer" not in lower:
            headers["HTTP-Referer"] = self._DEFAULT_REFERER
        if "x-title" not in lower:
            headers["X-Title"] = self._DEFAULT_TITLE
        return headers
