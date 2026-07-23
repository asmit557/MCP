"""Multimodal MCP tools (F14-F17).

* :func:`describe_image`         — vision LLM description.
* :func:`transcribe_audio`       — Whisper transcription.
* :func:`extract_text_from_image` — OCR (Tesseract → vision fallback).
* :func:`generate_image`         — DALL-E-style image generation.

Every tool routes bytes / paths / URLs through
:func:`nexus.multimodal.images.load_image` so callers can hand in any of
them uniformly.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from nexus.multimodal import MultimodalError
from nexus.observability import trace

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from nexus.server import NexusApp


def register(mcp: "FastMCP", app: "NexusApp") -> None:
    """Register multimodal tools."""

    @mcp.tool()
    async def describe_image(
        image: str,
        prompt: str | None = None,
        model: str | None = None,
        prefer_local: bool = False,
    ) -> dict[str, Any]:
        """Describe or analyse an image with a vision LLM.

        ``image`` can be a filesystem path, HTTP(S) URL, ``data:`` URI, or
        raw base64 string.  ``prompt`` defaults to a generic "describe
        this image" — override with a targeted question.  ``model`` pins
        a specific backend (e.g. ``"anthropic/claude-3-5-sonnet-20241022"``);
        omitted picks from config.media.vision_cloud_model /
        vision_local_model based on ``prefer_local``.
        """
        async with trace(
            "describe_image",
            {"prompt": (prompt or "")[:120], "prefer_local": prefer_local},
        ) as tr:
            if app.vision is None:
                out: dict[str, Any] = {"error": "vision service disabled"}
                tr.output = out
                return out
            try:
                desc = await app.vision.describe(
                    image, prompt=prompt, model=model, prefer_local=prefer_local
                )
            except MultimodalError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = {
                "description": desc.text,
                "model_used": desc.model_used,
                "image_source": desc.image_source,
                "tokens_in": desc.tokens_in,
                "tokens_out": desc.tokens_out,
                "cost_usd": str(desc.cost_usd),
                "latency_ms": desc.latency_ms,
            }
            tr.output = out
            return out

    @mcp.tool()
    async def transcribe_audio(
        audio: str,
        model: str | None = None,
        language: str | None = None,
        prompt: str | None = None,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        """Transcribe an audio file via Whisper.

        ``audio`` is a filesystem path.  ``model`` should be a qualified
        model like ``"groq/whisper-large-v3"`` or ``"openai/whisper-1"``.
        ``language`` is an ISO-639-1 code (``"en"``, ``"es"``); omit for
        auto-detect.  ``prompt`` gives Whisper a stylistic hint for
        proper nouns / jargon in the transcript.
        """
        async with trace(
            "transcribe_audio", {"model": model, "language": language}
        ) as tr:
            if app.transcription is None:
                out: dict[str, Any] = {"error": "transcription disabled"}
                tr.output = out
                return out
            try:
                result = await app.transcription.transcribe(
                    audio,
                    model=model,
                    language=language,
                    prompt=prompt,
                    temperature=temperature,
                )
            except MultimodalError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = {
                "text": result.text,
                "model_used": result.model_used,
                "language": result.language,
                "duration_s": result.duration_s,
                "source": result.source,
                "latency_ms": result.latency_ms,
            }
            tr.output = out
            return out

    @mcp.tool()
    async def extract_text_from_image(
        image: str, engine: str = "auto"
    ) -> dict[str, Any]:
        """OCR: extract text from an image.

        ``engine``:
        * ``"tesseract"`` — Tesseract only (requires the binary + pytesseract).
        * ``"vision"``    — vision-LLM only (routes through describe_image).
        * ``"auto"``      — Tesseract first, vision fallback (default).
        """
        async with trace(
            "extract_text_from_image",
            {"engine": engine},
        ) as tr:
            if app.ocr is None:
                out: dict[str, Any] = {"error": "OCR disabled"}
                tr.output = out
                return out
            try:
                result = await app.ocr.extract_text(image, engine=engine)
            except MultimodalError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = {
                "text": result.text,
                "engine": result.engine,
                "source": result.source,
                "model_used": result.model_used,
                "latency_ms": result.latency_ms,
            }
            tr.output = out
            return out

    @mcp.tool()
    async def generate_image(
        prompt: str,
        model: str | None = None,
        size: str = "1024x1024",
        quality: str = "standard",
        style: str | None = None,
        save_to: str | None = None,
    ) -> dict[str, Any]:
        """Generate an image via DALL-E (or any OpenAI-compat image endpoint).

        Returns the image as base64.  If ``save_to`` is set, also writes
        the bytes to that path.  Common sizes: ``1024x1024``,
        ``1024x1792`` (portrait), ``1792x1024`` (landscape).
        ``quality``: ``"standard"`` or ``"hd"``.  ``style``:
        ``"vivid"`` or ``"natural"`` (DALL-E-3 only).
        """
        async with trace(
            "generate_image",
            {"size": size, "quality": quality, "model": model},
        ) as tr:
            if app.imagegen is None:
                out: dict[str, Any] = {"error": "image generation disabled"}
                tr.output = out
                return out
            try:
                result = await app.imagegen.generate(
                    prompt,
                    model=model,
                    size=size,
                    quality=quality,
                    style=style,
                    save_to=save_to,
                )
            except MultimodalError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = {
                "base64_data": result.base64_data,
                "mime_type": result.mime_type,
                "revised_prompt": result.revised_prompt,
                "model_used": result.model_used,
                "saved_to": result.saved_to,
                "latency_ms": result.latency_ms,
            }
            tr.output = out
            return out
