"""Image generation — DALL-E-style via OpenAI-compat endpoints.

Direct HTTP to ``POST /v1/images/generations`` on the target backend.
OpenAI itself works out of the box; Together AI + Fireworks also serve
image models via the same endpoint (with different model names).

Response formats
----------------

We always request ``response_format=b64_json`` so we get the image
bytes back in the same HTTP response — no follow-up URL fetch, no
signed-URL expiry to worry about.  Callers can optionally save the
result to disk via the ``save_to`` argument.

Cost tracking is not integrated into :class:`RouterPipeline`'s
per-token accounting since image models are priced per image.  Emitted
via the service's structured log; downstream billing can hook the
:class:`GeneratedImage.model_used` + count to lookup tables.
"""

from __future__ import annotations

import base64
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import structlog

from nexus.multimodal.images import MultimodalError

if TYPE_CHECKING:
    from nexus.backends.registry import BackendRegistry

_log = structlog.get_logger(__name__)


@dataclass(frozen=True, slots=True)
class GeneratedImage:
    """One generated image."""

    data: bytes
    base64_data: str
    mime_type: str
    revised_prompt: str | None
    """DALL-E rewrites prompts for safety + quality; the rewrite is
    surfaced here.  ``None`` for providers that don't return it."""
    model_used: str
    saved_to: str | None
    latency_ms: int


class ImageGenerationService:
    """DALL-E via the OpenAI-compat endpoint."""

    def __init__(
        self,
        registry: "BackendRegistry",
        *,
        default_model: str = "openai/dall-e-3",
    ) -> None:
        self._registry = registry
        self._default_model = default_model

    async def generate(
        self,
        prompt: str,
        *,
        model: str | None = None,
        size: str = "1024x1024",
        quality: str = "standard",
        style: str | None = None,
        n: int = 1,
        save_to: str | Path | None = None,
    ) -> GeneratedImage:
        """Generate an image from ``prompt``.

        Returns the first image only.  If ``n`` > 1 the additional images
        are discarded — most callers only want one.  ``save_to`` writes
        the bytes to that path (parent directories created).
        """
        if not prompt.strip():
            raise MultimodalError("prompt cannot be empty")

        target = model or self._default_model
        backend_name, bare_model = _split_model(target)
        backend = self._registry.get(backend_name)
        if backend is None:
            raise MultimodalError(
                f"image-gen model {target!r} references unknown backend "
                f"{backend_name!r}"
            )
        client = backend._get_client()  # noqa: SLF001
        headers = _auth_headers(backend)

        payload: dict[str, Any] = {
            "model": bare_model,
            "prompt": prompt,
            "n": max(1, int(n)),
            "size": size,
            "response_format": "b64_json",
        }
        if quality:
            payload["quality"] = quality
        if style:
            payload["style"] = style

        start = time.time()
        try:
            resp = await client.post(
                "/v1/images/generations",
                headers=headers,
                json=payload,
                timeout=120.0,
            )
        except (httpx.NetworkError, httpx.TimeoutException) as exc:
            raise MultimodalError(f"image-gen HTTP error: {exc}") from exc
        latency_ms = int((time.time() - start) * 1000)

        if resp.status_code >= 400:
            body = resp.text[:500] if resp.text else ""
            raise MultimodalError(
                f"image generation failed ({resp.status_code}): {body}"
            )
        try:
            body = resp.json()
        except ValueError as exc:
            raise MultimodalError(
                f"image-gen returned non-JSON: {exc}"
            ) from exc

        items = body.get("data") or []
        if not items:
            raise MultimodalError("image-gen returned no images")
        first = items[0]
        b64 = first.get("b64_json")
        if not b64:
            raise MultimodalError(
                "image-gen response missing b64_json (did the provider "
                "ignore response_format?)"
            )
        try:
            raw = base64.b64decode(b64)
        except (ValueError, TypeError) as exc:
            raise MultimodalError(
                f"invalid base64 in image-gen response: {exc}"
            ) from exc

        saved: str | None = None
        if save_to is not None:
            p = Path(save_to).expanduser()
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(raw)
            saved = str(p)

        _log.info(
            "imagegen.done",
            model=target,
            size=size,
            latency_ms=latency_ms,
            saved_to=saved,
        )
        return GeneratedImage(
            data=raw,
            base64_data=b64,
            mime_type="image/png",
            revised_prompt=first.get("revised_prompt"),
            model_used=target,
            saved_to=saved,
            latency_ms=latency_ms,
        )


# ---------------------------------------------------------------------------
# Helpers — shared with audio module conceptually; duplicated to avoid a
# cross-module import that would create a shallow dependency chain.
# ---------------------------------------------------------------------------


def _split_model(qualified: str) -> tuple[str, str]:
    if "/" not in qualified:
        raise MultimodalError(
            f"model must be qualified (provider/name); got {qualified!r}"
        )
    a, b = qualified.split("/", 1)
    return a, b


def _auth_headers(backend: Any) -> dict[str, str]:
    try:
        key = backend._get_api_key()  # noqa: SLF001
    except Exception:  # noqa: BLE001
        key = None
    headers: dict[str, str] = {}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    return headers
