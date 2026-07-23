"""OpenAI adapter.

Thin subclass of :class:`OpenAICompatibleBackend` — OpenAI *is* the reference
implementation of the wire format, so almost everything lives in the base.
This file exists to:

1. Set the canonical ``default_base_url`` (``https://api.openai.com``) so
   users don't have to configure it explicitly.
2. Advertise the capability flags OpenAI supports (vision, embeddings, tools,
   structured output all yes).
3. Filter the ``/v1/models`` catalogue down to models we actually route to.
   OpenAI's ``list_models`` endpoint returns *every* model account has access
   to — dozens of fine-tunes, deprecated snapshots, audio and image variants
   we don't handle here.  We keep chat-completion-capable text models only.
"""

from __future__ import annotations

from typing import ClassVar

from nexus.backends.base import ModelInfo
from nexus.backends.openai_compat import OpenAICompatibleBackend


class OpenAIBackend(OpenAICompatibleBackend):
    """Adapter for api.openai.com."""

    name: ClassVar[str] = "openai"
    kind: ClassVar = "cloud"
    supports_vision: ClassVar = True
    supports_tools: ClassVar = True
    supports_embeddings: ClassVar = True
    supports_structured_output: ClassVar = True
    supports_streaming: ClassVar = True

    default_base_url: ClassVar[str] = "https://api.openai.com"

    # ------------------------------------------------------------------
    # Model catalogue — filter to chat/embedding models only
    # ------------------------------------------------------------------

    # Prefixes we *want* to surface.  Everything else (dalle, tts, whisper,
    # deprecated fine-tunes) gets dropped so the router doesn't try to route
    # a text prompt to Whisper.
    _CHAT_PREFIXES: ClassVar[tuple[str, ...]] = (
        "gpt-4",
        "gpt-4o",
        "gpt-4.1",
        "gpt-4.5",
        "gpt-4-turbo",
        "gpt-3.5",
        "o1",
        "o3",
        "chatgpt-4o",
    )
    _EMBED_PREFIXES: ClassVar[tuple[str, ...]] = (
        "text-embedding-",
    )

    async def list_models(self) -> list[ModelInfo]:
        raw = await super().list_models()
        out: list[ModelInfo] = []
        for m in raw:
            bare = m.name.split("/", 1)[-1]
            is_chat = any(bare.startswith(p) for p in self._CHAT_PREFIXES)
            is_embed = any(bare.startswith(p) for p in self._EMBED_PREFIXES)
            if not (is_chat or is_embed):
                continue
            out.append(
                ModelInfo(
                    name=m.name,
                    provider=self.name,
                    family="gpt" if is_chat else "text-embedding",
                    supports_tools=is_chat,
                    supports_vision=is_chat and self._model_supports_vision(bare),
                    supports_embeddings=is_embed,
                )
            )
        return out

    @staticmethod
    def _model_supports_vision(bare_name: str) -> bool:
        """GPT-4o family + gpt-4-turbo all accept image inputs.

        Older ``gpt-4`` and ``gpt-3.5`` variants don't; we skip them.  This is
        a hint — passing an image to a non-vision model will error at the
        provider, which surfaces cleanly as a :class:`BackendBadRequestError`.
        """
        n = bare_name.lower()
        return (
            n.startswith("gpt-4o")
            or n.startswith("chatgpt-4o")
            or n.startswith("gpt-4.1")
            or n.startswith("gpt-4.5")
            or n.startswith("gpt-4-turbo")
        )
