"""Audio transcription — Whisper via OpenAI or Groq.

Both providers expose an OpenAI-compat ``POST /v1/audio/transcriptions``
endpoint that takes ``multipart/form-data`` with an ``audio`` file part.
Groq is generally faster + cheaper for the same Whisper weights.

Design
------

Direct HTTP call bypassing :class:`RouterPipeline` because:

* The pipeline is built around chat-completions, not file uploads.
* Whisper models don't produce token usage in the OpenAI schema, so
  cost tracking + guardrails don't have anything meaningful to do.

Backend selection order:

1. Caller-supplied ``model`` argument (e.g. ``"groq/whisper-large-v3"``).
2. ``config.multimodal.transcription_cloud_model`` if set.
3. First backend that advertises a whisper model in its
   ``default_models`` (best-effort — we don't currently persist a
   transcription-specific slot).
4. Hardcoded fallback: ``"openai/whisper-1"`` — the most stable default.

The chosen backend supplies base URL + API key.  We reuse its
``httpx.AsyncClient`` so timeouts + connection pools are shared.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Union

import httpx
import structlog

from nexus.multimodal.images import MultimodalError

if TYPE_CHECKING:
    from nexus.backends.registry import BackendRegistry

_log = structlog.get_logger(__name__)

AudioInput = Union[str, bytes, Path]

_MAX_BYTES_DEFAULT = 25 * 1024 * 1024  # 25 MB — OpenAI's whisper cap


@dataclass(frozen=True, slots=True)
class TranscriptionResult:
    """One transcription reply."""

    text: str
    model_used: str
    language: str | None
    duration_s: float | None
    source: str
    latency_ms: int


class TranscriptionService:
    """Whisper transcription over local files or bytes."""

    def __init__(
        self,
        registry: "BackendRegistry",
        *,
        default_model: str | None = None,
    ) -> None:
        self._registry = registry
        self._default_model = default_model

    async def transcribe(
        self,
        audio: AudioInput,
        *,
        model: str | None = None,
        language: str | None = None,
        prompt: str | None = None,
        temperature: float | None = None,
        max_bytes: int = _MAX_BYTES_DEFAULT,
    ) -> TranscriptionResult:
        """Transcribe ``audio`` via a hosted Whisper endpoint or a local engine.

        Model names prefixed with ``faster-whisper/`` or ``local/`` route
        to the in-process :class:`LocalWhisperEngine` instead of hitting
        an HTTP API — same return shape, no auth or cost.
        """
        data, filename, source_label = _load_audio(audio, max_bytes=max_bytes)

        target = model or self._default_model or self._auto_pick()
        if target is None:
            raise MultimodalError(
                "no transcription-capable backend available.  "
                "set config.multimodal.transcription_cloud_model or "
                "enable openai / groq."
            )
        backend_name, bare_model = _split_model(target)

        # Local dispatch — bypass the HTTP path entirely.
        if backend_name in ("faster-whisper", "local"):
            from nexus.multimodal.audio_local import default_local_engine

            engine = default_local_engine()
            return await engine.transcribe(
                data,
                model=bare_model,
                language=language,
                source_label=source_label,
            )

        backend = self._registry.get(backend_name)
        if backend is None:
            raise MultimodalError(
                f"transcription model {target!r} references unknown backend "
                f"{backend_name!r}"
            )

        client = backend._get_client()  # noqa: SLF001 — same package, deliberate
        headers = _auth_headers(backend)
        form: dict[str, Any] = {"model": bare_model}
        if language:
            form["language"] = language
        if prompt:
            form["prompt"] = prompt
        if temperature is not None:
            form["temperature"] = str(temperature)
        form["response_format"] = "verbose_json"

        start = time.time()
        try:
            resp = await client.post(
                "/v1/audio/transcriptions",
                headers=headers,
                data=form,
                files={"file": (filename, data, "application/octet-stream")},
                timeout=120.0,
            )
        except (httpx.NetworkError, httpx.TimeoutException) as exc:
            raise MultimodalError(
                f"transcription HTTP error: {exc}"
            ) from exc
        latency_ms = int((time.time() - start) * 1000)

        if resp.status_code >= 400:
            body = resp.text[:500] if resp.text else ""
            raise MultimodalError(
                f"transcription failed ({resp.status_code}): {body}"
            )
        try:
            payload = resp.json()
        except ValueError as exc:
            raise MultimodalError(
                f"transcription returned non-JSON: {exc}"
            ) from exc

        text = payload.get("text") or ""
        duration = _to_float(payload.get("duration"))
        detected = payload.get("language")
        _log.info(
            "transcription.done",
            model=target,
            source=source_label[:120],
            duration_s=duration,
            latency_ms=latency_ms,
        )
        return TranscriptionResult(
            text=text.strip(),
            model_used=target,
            language=detected,
            duration_s=duration,
            source=source_label,
            latency_ms=latency_ms,
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _auto_pick(self) -> str | None:
        """Best-effort default: prefer groq (fast) then openai."""
        for candidate in ("groq/whisper-large-v3", "openai/whisper-1"):
            backend_name = candidate.split("/", 1)[0]
            b = self._registry.get(backend_name)
            if b is not None and getattr(b, "config", None):
                if getattr(b.config, "enabled", False):
                    return candidate
        return None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_audio(
    audio: AudioInput, *, max_bytes: int
) -> tuple[bytes, str, str]:
    """Return ``(data, filename, source_label)``."""
    if isinstance(audio, bytes):
        if len(audio) > max_bytes:
            raise MultimodalError(
                f"audio too large ({len(audio)} > {max_bytes})"
            )
        return audio, "audio.wav", "bytes"
    p = Path(audio).expanduser() if isinstance(audio, (str, Path)) else None
    if p is None:
        raise MultimodalError(
            f"unsupported audio source type {type(audio).__name__}"
        )
    if not p.exists():
        raise MultimodalError(f"audio path does not exist: {p}")
    try:
        data = p.read_bytes()
    except OSError as exc:
        raise MultimodalError(f"could not read {p}: {exc}") from exc
    if len(data) > max_bytes:
        raise MultimodalError(f"audio too large ({len(data)} > {max_bytes})")
    return data, p.name, str(p)


def _split_model(qualified: str) -> tuple[str, str]:
    if "/" not in qualified:
        raise MultimodalError(
            f"model must be qualified (provider/name); got {qualified!r}"
        )
    a, b = qualified.split("/", 1)
    return a, b


def _auth_headers(backend: Any) -> dict[str, str]:
    """Build auth headers for a backend without invoking its full
    ``_default_headers`` (which sets Content-Type: application/json —
    wrong for multipart)."""
    try:
        key = backend._get_api_key()  # noqa: SLF001
    except Exception:  # noqa: BLE001
        key = None
    headers: dict[str, str] = {}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    # Anthropic auth style, if a caller ever routes transcription there.
    if getattr(backend, "name", "") == "anthropic" and key:
        headers.pop("Authorization", None)
        headers["x-api-key"] = key
    return headers


def _to_float(v: Any) -> float | None:
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None
