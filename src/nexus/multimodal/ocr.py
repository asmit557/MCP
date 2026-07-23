"""OCR — text extraction from images.

Two engines, tried in order:

1. **Tesseract** (via ``pytesseract``) — pure OCR, no LLM tokens.
   Fastest + cheapest.  Requires the ``tesseract`` binary on PATH.
2. **Vision LLM fallback** — asks a vision model to read the image.
   Slower but zero-install and often better on stylised / low-quality
   scans.

Callers can force one path via ``engine='tesseract'`` /
``engine='vision'``.  ``engine='auto'`` (default) tries Tesseract first
and falls back on any failure.

The vision fallback uses a prompt that constrains the model to output
raw text only, so the result can be fed straight into downstream code
(``.split("\\n")``, embedding, indexing) without post-processing.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import structlog

from nexus.multimodal.images import (
    ImageInput,
    LoadedImage,
    MultimodalError,
    load_image,
)

if TYPE_CHECKING:
    from nexus.multimodal.vision import VisionService

_log = structlog.get_logger(__name__)


_OCR_PROMPT = (
    "Extract ALL visible text from this image, preserving line breaks. "
    "Return only the raw text — no commentary, no bullet points, no "
    "descriptions of layout.  If there is no text, return an empty string."
)


@dataclass(frozen=True, slots=True)
class OCRResult:
    text: str
    engine: str
    """``"tesseract"`` or ``"vision"``."""
    source: str
    latency_ms: int
    model_used: str | None = None
    """Populated for the vision-LLM fallback; ``None`` for Tesseract."""


class OCRService:
    """OCR with Tesseract-first, vision-LLM fallback."""

    def __init__(
        self,
        vision: "VisionService | None" = None,
        *,
        tesseract_lang: str = "eng",
    ) -> None:
        self._vision = vision
        self._tesseract_lang = tesseract_lang

    async def extract_text(
        self,
        image: ImageInput,
        *,
        engine: str = "auto",
    ) -> OCRResult:
        """Run OCR on ``image``.

        ``engine`` selects the backend:
        * ``"tesseract"`` — Tesseract only; raises if unavailable.
        * ``"vision"``    — vision-LLM only; raises if no vision service.
        * ``"auto"``      — Tesseract first, vision fallback on failure.
        """
        if engine not in ("auto", "tesseract", "vision"):
            raise MultimodalError(f"unknown OCR engine {engine!r}")

        loaded = load_image(image)

        if engine in ("tesseract", "auto"):
            try:
                start = time.time()
                text = _tesseract_extract(loaded, lang=self._tesseract_lang)
                latency_ms = int((time.time() - start) * 1000)
                _log.info(
                    "ocr.tesseract",
                    source=loaded.source[:120],
                    chars=len(text),
                    latency_ms=latency_ms,
                )
                return OCRResult(
                    text=text,
                    engine="tesseract",
                    source=loaded.source,
                    latency_ms=latency_ms,
                )
            except MultimodalError:
                if engine == "tesseract":
                    raise
                _log.info("ocr.tesseract_unavailable_falling_back")

        # Vision LLM path.
        if self._vision is None:
            raise MultimodalError(
                "vision LLM fallback unavailable — configure a vision-capable "
                "backend or install pytesseract + the tesseract binary."
            )
        start = time.time()
        desc = await self._vision.describe(
            image=loaded.data, prompt=_OCR_PROMPT, temperature=0.0
        )
        latency_ms = int((time.time() - start) * 1000)
        return OCRResult(
            text=desc.text,
            engine="vision",
            source=loaded.source,
            latency_ms=latency_ms,
            model_used=desc.model_used,
        )


def _tesseract_extract(image: LoadedImage, *, lang: str) -> str:
    """Run Tesseract on an in-memory image.  Raises if unavailable."""
    try:
        from PIL import Image  # type: ignore[import-not-found]
    except ImportError as exc:
        raise MultimodalError(
            "PIL (Pillow) is required for Tesseract OCR — "
            "install with `pip install Pillow pytesseract`."
        ) from exc
    try:
        import pytesseract  # type: ignore[import-not-found]
    except ImportError as exc:
        raise MultimodalError(
            "pytesseract not installed — install with `pip install pytesseract`."
        ) from exc

    import io

    try:
        img = Image.open(io.BytesIO(image.data))
    except Exception as exc:  # noqa: BLE001
        raise MultimodalError(f"could not decode image for OCR: {exc}") from exc
    try:
        return pytesseract.image_to_string(img, lang=lang).strip()
    except pytesseract.TesseractNotFoundError as exc:
        raise MultimodalError(
            "tesseract binary not found on PATH — "
            "install Tesseract OCR (https://github.com/tesseract-ocr/tesseract)."
        ) from exc
    except Exception as exc:  # noqa: BLE001
        raise MultimodalError(f"tesseract error: {exc}") from exc
