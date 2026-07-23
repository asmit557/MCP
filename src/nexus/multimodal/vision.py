"""Vision service — describe / analyse images via a vision-capable LLM.

Routing
-------

We pick the target model in this order:

1. Caller-supplied ``model`` argument (must be a vision-capable backend).
2. ``config.multimodal.vision_cloud_model`` (typically ``openai/gpt-4o``).
3. ``config.multimodal.vision_local_model`` (typically ``ollama/llava:13b``).
4. The first ``supports_vision=True`` backend the registry returns.

The chosen model is passed as an explicit ``model`` hint to
:meth:`RouterPipeline.run_messages`, bypassing the router's task-type
classifier (a vision task with no vision-capable candidate would
otherwise fail routing).

Wire format
-----------

The image goes into a single :class:`Message` with multi-part content:

    [{type: text, text: prompt},
     {type: image_url, image_url: data:image/png;base64,<...>}]

Each :class:`BaseBackend` translator (OpenAI-compat, Anthropic, Gemini)
already handles this shape — no per-provider glue needed here.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING

import structlog

from nexus.backends.base import Message, MessageContentPart
from nexus.multimodal.images import (
    ImageInput,
    LoadedImage,
    MultimodalError,
    load_image,
)

if TYPE_CHECKING:
    from nexus.backends.registry import BackendRegistry
    from nexus.router.pipeline import RouterPipeline

_log = structlog.get_logger(__name__)


@dataclass(frozen=True, slots=True)
class ImageDescription:
    """Result of :meth:`VisionService.describe`."""

    text: str
    model_used: str
    image_source: str
    """Free-form label for the input (path / URL / ``"bytes"``)."""
    tokens_in: int
    tokens_out: int
    cost_usd: Decimal
    latency_ms: int


class VisionService:
    """Vision LLM front-end."""

    _DEFAULT_PROMPT = (
        "Describe this image in detail.  Note any text, key objects, "
        "spatial relationships, and anything unusual."
    )

    def __init__(
        self,
        pipeline: "RouterPipeline",
        registry: "BackendRegistry",
        *,
        preferred_cloud: str | None = None,
        preferred_local: str | None = None,
    ) -> None:
        self._pipeline = pipeline
        self._registry = registry
        self._preferred_cloud = preferred_cloud
        self._preferred_local = preferred_local

    async def describe(
        self,
        image: ImageInput,
        prompt: str | None = None,
        *,
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = 1024,
        prefer_local: bool = False,
    ) -> ImageDescription:
        """Send ``image`` + ``prompt`` to a vision model.  Returns the reply."""
        loaded = load_image(image)
        target = model or self._pick_model(prefer_local=prefer_local)
        if target is None:
            raise MultimodalError(
                "no vision-capable backend available.  configure "
                "config.multimodal.vision_cloud_model or enable a vision "
                "backend (openai / anthropic / gemini / ollama+llava)."
            )
        content_parts = [
            MessageContentPart(type="text", text=prompt or self._DEFAULT_PROMPT),
            MessageContentPart(
                type="image_url",
                image_url=self._image_to_data_url(loaded),
            ),
        ]
        messages = [Message(role="user", content=content_parts)]
        start = time.time()
        response = await self._pipeline.run_messages(
            messages,
            model=target,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        latency_ms = int((time.time() - start) * 1000)
        _log.info(
            "vision.describe",
            model=target,
            image_source=loaded.source[:120],
            tokens_out=response.usage.tokens_out,
            latency_ms=latency_ms,
        )
        return ImageDescription(
            text=(response.content or "").strip(),
            model_used=response.model_used,
            image_source=loaded.source,
            tokens_in=response.usage.tokens_in,
            tokens_out=response.usage.tokens_out,
            cost_usd=response.cost_usd,
            latency_ms=latency_ms,
        )

    # ------------------------------------------------------------------
    # Model selection
    # ------------------------------------------------------------------

    def _pick_model(self, *, prefer_local: bool) -> str | None:
        """Choose a vision model based on preference + registry state."""
        candidates: list[str] = []
        if prefer_local:
            if self._preferred_local:
                candidates.append(self._preferred_local)
            if self._preferred_cloud:
                candidates.append(self._preferred_cloud)
        else:
            if self._preferred_cloud:
                candidates.append(self._preferred_cloud)
            if self._preferred_local:
                candidates.append(self._preferred_local)

        for model in candidates:
            backend_name = model.split("/", 1)[0]
            backend = self._registry.get(backend_name)
            if backend is not None and getattr(
                backend, "supports_vision", False
            ):
                return model

        # Registry fallback — first vision-capable backend with any model.
        for backend in self._registry.enabled_backends():
            if getattr(backend, "supports_vision", False):
                # Pick the backend's default model if we know one.
                default = self._default_model_for(backend)
                if default:
                    return default
        return None

    @staticmethod
    def _default_model_for(backend: object) -> str | None:
        """Best-effort default model for a backend, using its config."""
        cfg = getattr(backend, "config", None)
        if cfg is None:
            return None
        defaults = getattr(cfg, "default_models", None)
        if defaults is None:
            return None
        vision = getattr(defaults, "vision", None) or getattr(
            defaults, "general", None
        )
        if not vision:
            return None
        name = getattr(backend, "name", None)
        if not name:
            return None
        return f"{name}/{vision}"

    @staticmethod
    def _image_to_data_url(loaded: LoadedImage) -> str:
        return f"data:{loaded.mime_type};base64,{loaded.base64_data}"
