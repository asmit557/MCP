"""Multimodal capabilities (F14-F17).

Four services, all optional and independent:

* :class:`VisionService` — describe / analyse images.  Routes through
  the shared :class:`RouterPipeline` so guardrails + cost tracking + cache
  apply.  Prefers a vision-capable backend picked from the registry.
* :class:`TranscriptionService` — Whisper over local audio files, via
  OpenAI or Groq's ``/v1/audio/transcriptions`` endpoints.
* :class:`OCRService` — text extraction.  Uses ``pytesseract`` when
  installed; falls back to :class:`VisionService` (asking a vision LLM
  to read the image).
* :class:`ImageGenerationService` — DALL-E-style image generation via
  OpenAI's ``/v1/images/generations``.

All services share :class:`ImageInput` / :class:`AudioInput` for input
normalisation — a caller can pass a file path, HTTP URL, raw bytes, or
a base64 string and the service converts to whichever wire format the
target backend needs.
"""

from __future__ import annotations

from nexus.multimodal.audio import (
    AudioInput,
    TranscriptionResult,
    TranscriptionService,
)
from nexus.multimodal.images import (
    ImageInput,
    LoadedImage,
    MultimodalError,
    guess_mime_type,
    load_image,
)
from nexus.multimodal.imagegen import (
    GeneratedImage,
    ImageGenerationService,
)
from nexus.multimodal.ocr import OCRResult, OCRService
from nexus.multimodal.vision import ImageDescription, VisionService

__all__ = [
    "AudioInput",
    "GeneratedImage",
    "ImageDescription",
    "ImageGenerationService",
    "ImageInput",
    "LoadedImage",
    "MultimodalError",
    "OCRResult",
    "OCRService",
    "TranscriptionResult",
    "TranscriptionService",
    "VisionService",
    "guess_mime_type",
    "load_image",
]
