"""Google Gemini adapter — via the OpenAI-compat endpoint.

Google exposes Gemini through an OpenAI-compatible surface at
``https://generativelanguage.googleapis.com/v1beta/openai``.  Under this
endpoint chat completions, streaming, tools, JSON mode, and embeddings
all work with the standard OpenAI wire format — no need to touch
Google's native ``:generateContent`` API.

Notes:

* API key is passed as ``Authorization: Bearer <GOOGLE_API_KEY>``.
* Model names are the bare Gemini identifier (``gemini-2.0-flash``,
  ``gemini-1.5-pro``, ``text-embedding-004``).
* The compat layer covers the Gemini 1.5+ generation.  For older
  ``gemini-pro`` / ``gemini-pro-vision`` (Bard-era) you'd need the
  native API — deferred to a future revision.
* Vision is supported on the Gemini 1.5+ generation.  Images are
  attached as ``image_url`` content parts, same as OpenAI.
"""

from __future__ import annotations

from typing import ClassVar

from nexus.backends.openai_compat import OpenAICompatibleBackend


class GeminiBackend(OpenAICompatibleBackend):
    """Adapter for generativelanguage.googleapis.com/v1beta/openai."""

    name: ClassVar[str] = "gemini"
    supports_tools: ClassVar = True
    supports_structured_output: ClassVar = True
    supports_streaming: ClassVar = True
    supports_embeddings: ClassVar = True
    supports_vision: ClassVar = True

    default_base_url: ClassVar[str] = (
        "https://generativelanguage.googleapis.com/v1beta/openai"
    )

    # The compat layer's ``/models`` returns Gemini + PaLM + legacy
    # ``chat-bison`` snapshots.  We don't filter here — the router will
    # drop unsupported models when it can't match a task type.
