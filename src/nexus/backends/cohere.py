"""Cohere adapter — via the OpenAI-compat endpoint.

Cohere exposes an OpenAI-compatible surface at
``https://api.cohere.ai/compatibility/v1``.  Chat, streaming, and tools
all work through the base adapter.  Cohere's Command R+ + Command A
models are strong at tool use and RAG-style tasks.

Cohere embeddings live on the native ``/v2/embed`` endpoint (not the
compat layer).  We flag ``supports_embeddings = False`` here so the
router doesn't pick this backend for embeds — users who want Cohere
Embed can register a separate adapter subclass in a future revision.

The compat layer does not currently expose ``/v1/models`` — health
checks fall back to hitting ``/compatibility/v1/models`` which returns
403 for anon requests but 200 with a key.  We treat any non-network
error as "reachable but check auth", consistent with other providers.
"""

from __future__ import annotations

from typing import ClassVar

from nexus.backends.openai_compat import OpenAICompatibleBackend


class CohereBackend(OpenAICompatibleBackend):
    """Adapter for api.cohere.ai/compatibility."""

    name: ClassVar[str] = "cohere"
    supports_tools: ClassVar = True
    supports_structured_output: ClassVar = True
    supports_streaming: ClassVar = True
    supports_embeddings: ClassVar = False
    """Cohere Embed is on a separate native endpoint; enable via a
    future subclass if needed."""
    supports_vision: ClassVar = False

    default_base_url: ClassVar[str] = "https://api.cohere.ai/compatibility"
