"""Local Whisper transcription via ``faster-whisper``.

Runs the Whisper weights in-process — no HTTP, no API key, no cost.
Ships as an optional engine because the CTranslate2 wheel (the guts of
``faster-whisper``) is chunky and not every user needs it.

Design
------

* **Lazy import.**  ``faster-whisper`` is only imported inside
  :meth:`LocalWhisperEngine.transcribe`; startup never touches it.  A
  missing extra surfaces as a clean :class:`MultimodalError` at first
  call, not at server boot.
* **Model cache.**  Each model name is loaded once and pinned on the
  engine for the process lifetime.  Loading is expensive (100s of MB
  onto GPU/RAM) so we cache aggressively; users who want to swap
  weights can restart Nexus.
* **Blocking work off-thread.**  Model loading + inference are CPU/GPU
  heavy and would starve the event loop.  Both are wrapped in
  :func:`asyncio.to_thread`.
"""

from __future__ import annotations

import asyncio
import io
import time
from typing import Any

import structlog

from nexus.multimodal.audio import TranscriptionResult
from nexus.multimodal.images import MultimodalError

_log = structlog.get_logger(__name__)


# Aliases understood by :class:`LocalWhisperEngine`.  The value goes
# straight to ``WhisperModel(name)`` — faster-whisper maps unknown
# strings to a Hugging Face hub identifier, so custom fine-tunes work
# with no extra plumbing.
_MODEL_ALIASES: dict[str, str] = {
    "tiny": "tiny",
    "tiny.en": "tiny.en",
    "base": "base",
    "base.en": "base.en",
    "small": "small",
    "small.en": "small.en",
    "medium": "medium",
    "medium.en": "medium.en",
    "large": "large-v3",
    "large-v2": "large-v2",
    "large-v3": "large-v3",
    "distil-large-v3": "distil-large-v3",
}


class LocalWhisperEngine:
    """In-process transcription — one model cache per instance.

    ``compute_type`` controls precision + device auto-selection.  The
    default ``"auto"`` lets faster-whisper pick FP16 on GPU / INT8 on
    CPU, which is the right choice on almost every machine.
    """

    def __init__(
        self,
        *,
        device: str = "auto",
        compute_type: str = "auto",
        num_workers: int = 1,
    ) -> None:
        self._device = device
        self._compute_type = compute_type
        self._num_workers = num_workers
        self._models: dict[str, Any] = {}
        self._load_lock = asyncio.Lock()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def transcribe(
        self,
        audio: bytes,
        *,
        model: str = "base",
        language: str | None = None,
        source_label: str = "bytes",
        beam_size: int = 5,
        vad_filter: bool = True,
    ) -> TranscriptionResult:
        """Transcribe raw audio bytes.

        ``audio`` may be any container faster-whisper handles (WAV, MP3,
        FLAC, M4A, OGG, WebM…) — the underlying ffmpeg-linked decoder
        sniffs by header.

        ``vad_filter`` (voice-activity detection) trims silence before
        transcription; on for realistic push-to-talk recordings.
        """
        if not audio:
            raise MultimodalError("empty audio bytes")
        target_model = _MODEL_ALIASES.get(model, model)
        loaded = await self._get_model(target_model)

        def _run() -> tuple[str, str | None, float | None]:
            # ``faster-whisper`` accepts a file-like object; wrap the
            # bytes so no temp file is required.
            buf = io.BytesIO(audio)
            segments, info = loaded.transcribe(
                buf,
                language=language,
                beam_size=beam_size,
                vad_filter=vad_filter,
            )
            # ``segments`` is a generator — materialise then join.
            parts = [seg.text for seg in segments]
            text = "".join(parts).strip()
            duration = float(info.duration) if info.duration is not None else None
            detected = getattr(info, "language", None)
            return text, detected, duration

        start = time.time()
        text, detected, duration = await asyncio.to_thread(_run)
        latency_ms = int((time.time() - start) * 1000)

        _log.info(
            "transcription.local_done",
            model=target_model,
            chars=len(text),
            duration_s=duration,
            latency_ms=latency_ms,
        )
        return TranscriptionResult(
            text=text,
            model_used=f"faster-whisper/{target_model}",
            language=detected,
            duration_s=duration,
            source=source_label,
            latency_ms=latency_ms,
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    async def _get_model(self, name: str) -> Any:
        """Return a loaded ``WhisperModel``, loading it the first time."""
        cached = self._models.get(name)
        if cached is not None:
            return cached
        async with self._load_lock:
            # Re-check after acquiring the lock — someone else may have
            # loaded while we were waiting.
            cached = self._models.get(name)
            if cached is not None:
                return cached
            try:
                from faster_whisper import WhisperModel  # type: ignore
            except ImportError as exc:
                raise MultimodalError(
                    "local Whisper requires the [personal] extras "
                    '(pip install "nexus-mcp[personal]")'
                ) from exc
            start = time.time()
            model = await asyncio.to_thread(
                WhisperModel,
                name,
                device=self._device,
                compute_type=self._compute_type,
                num_workers=self._num_workers,
            )
            _log.info(
                "transcription.local_model_loaded",
                model=name,
                latency_ms=int((time.time() - start) * 1000),
            )
            self._models[name] = model
            return model


# ---------------------------------------------------------------------------
# Module-level singleton — cheap to keep even when unused.
# ---------------------------------------------------------------------------

_singleton: LocalWhisperEngine | None = None


def default_local_engine() -> LocalWhisperEngine:
    """Return the process-wide :class:`LocalWhisperEngine`, creating on demand."""
    global _singleton
    if _singleton is None:
        _singleton = LocalWhisperEngine()
    return _singleton


__all__ = [
    "LocalWhisperEngine",
    "default_local_engine",
]
