"""Image loading + normalisation.

Callers can supply an image five ways:

1. A **filesystem path** (``str`` or :class:`Path`).
2. An **HTTP(S) URL** — fetched via ``urllib``.
3. A **``data:`` URL** — decoded in place, no network.
4. A **base64 string** — decoded.  Content type sniffed from the header
   bytes; falls back to ``image/png`` on failure.
5. Raw **``bytes``** — used as-is with sniffed MIME.

The :func:`load_image` helper normalises any of these to a
:class:`LoadedImage` (bytes + mime + base64) that downstream services
can hand to the right wire format:

* OpenAI / Anthropic / Gemini vision → ``image/png;base64,<b64>`` data URL
  or a native base64 block.
* Whisper transcription — n/a, uses :class:`AudioInput`.
* OCR fallback via a vision LLM — data URL.

Size cap (default 20 MB) rejects oversize inputs early so bad callers
can't OOM the process.
"""

from __future__ import annotations

import base64
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Union

ImageInput = Union[str, bytes, Path]


class MultimodalError(Exception):
    """Raised on image / audio loading + service failures."""


@dataclass(frozen=True, slots=True)
class LoadedImage:
    """Normalised in-memory image."""

    data: bytes
    mime_type: str
    base64_data: str
    source: str
    """Free-form description of where the image came from (path, URL,
    ``"bytes"``, ``"data-uri"``, ``"base64"``) for logging."""


_MAX_BYTES_DEFAULT = 20 * 1024 * 1024  # 20 MB


_DATA_URI_RE = re.compile(
    r"^data:(?P<mime>[^;,]+)?(?:;charset=[^;,]+)?(?:;base64)?,(?P<data>.*)$",
    re.DOTALL,
)


def load_image(
    source: ImageInput, *, max_bytes: int = _MAX_BYTES_DEFAULT
) -> LoadedImage:
    """Load an image from any supported source into memory."""
    if isinstance(source, bytes):
        return _from_bytes(source, source_label="bytes", max_bytes=max_bytes)

    if isinstance(source, Path):
        return _from_path(source, max_bytes=max_bytes)

    if not isinstance(source, str):
        raise MultimodalError(
            f"unsupported image source type {type(source).__name__}"
        )

    text = source.strip()
    if not text:
        raise MultimodalError("empty image source")

    if text.startswith("data:"):
        return _from_data_uri(text, max_bytes=max_bytes)

    if text.startswith(("http://", "https://")):
        return _from_url(text, max_bytes=max_bytes)

    # Try filesystem first — a user-supplied path is far more common
    # than a bare base64 blob of exactly the right shape.
    p = Path(text).expanduser()
    if p.exists():
        return _from_path(p, max_bytes=max_bytes)

    # Fall through to base64.  Reject anything obviously not b64 to give
    # a clearer error than base64.b64decode's cryptic ``binascii.Error``.
    if _looks_like_base64(text):
        return _from_base64(text, max_bytes=max_bytes)

    raise MultimodalError(
        f"could not resolve image source (not a path, URL, data URI, or base64): "
        f"{text[:60]!r}"
    )


# ---------------------------------------------------------------------------
# Concrete loaders
# ---------------------------------------------------------------------------


def _from_path(path: Path, *, max_bytes: int) -> LoadedImage:
    if not path.exists():
        raise MultimodalError(f"image path does not exist: {path}")
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise MultimodalError(f"could not read {path}: {exc}") from exc
    if len(data) > max_bytes:
        raise MultimodalError(
            f"image too large ({len(data)} bytes > {max_bytes} cap)"
        )
    return LoadedImage(
        data=data,
        mime_type=guess_mime_type(data, filename=path.name),
        base64_data=base64.b64encode(data).decode("ascii"),
        source=str(path),
    )


def _from_url(url: str, *, max_bytes: int) -> LoadedImage:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise MultimodalError(f"unsupported URL scheme: {parsed.scheme}")
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "NexusMCP/0.1 (image-loader)"},
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            declared_mime = resp.headers.get_content_type() or ""
            data = resp.read(max_bytes + 1)
    except Exception as exc:  # noqa: BLE001
        raise MultimodalError(f"could not fetch {url}: {exc}") from exc
    if len(data) > max_bytes:
        raise MultimodalError(
            f"image too large ({len(data)} bytes > {max_bytes} cap)"
        )
    mime = declared_mime or guess_mime_type(data)
    return LoadedImage(
        data=data,
        mime_type=mime,
        base64_data=base64.b64encode(data).decode("ascii"),
        source=url,
    )


def _from_data_uri(uri: str, *, max_bytes: int) -> LoadedImage:
    m = _DATA_URI_RE.match(uri)
    if not m:
        raise MultimodalError("malformed data URI")
    mime = (m.group("mime") or "").strip() or "application/octet-stream"
    payload = m.group("data") or ""
    if ";base64," in uri.split(",", 1)[0] + ",":
        # Base64 form.
        b64 = payload
        data = _decode_b64(b64)
    else:
        # URL-encoded form — decode percent-escapes then treat as bytes.
        data = urllib.parse.unquote_to_bytes(payload)
        b64 = base64.b64encode(data).decode("ascii")
    if len(data) > max_bytes:
        raise MultimodalError(
            f"image too large ({len(data)} bytes > {max_bytes} cap)"
        )
    return LoadedImage(
        data=data, mime_type=mime, base64_data=b64, source="data-uri"
    )


def _from_bytes(data: bytes, *, source_label: str, max_bytes: int) -> LoadedImage:
    if len(data) > max_bytes:
        raise MultimodalError(
            f"image too large ({len(data)} bytes > {max_bytes} cap)"
        )
    return LoadedImage(
        data=data,
        mime_type=guess_mime_type(data),
        base64_data=base64.b64encode(data).decode("ascii"),
        source=source_label,
    )


def _from_base64(payload: str, *, max_bytes: int) -> LoadedImage:
    # Strip any accidental "data:xxx;base64," prefix.
    if payload.startswith("data:"):
        return _from_data_uri(payload, max_bytes=max_bytes)
    data = _decode_b64(payload)
    if len(data) > max_bytes:
        raise MultimodalError(
            f"image too large ({len(data)} bytes > {max_bytes} cap)"
        )
    return LoadedImage(
        data=data,
        mime_type=guess_mime_type(data),
        base64_data=payload.replace("\n", "").replace(" ", ""),
        source="base64",
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _decode_b64(payload: str) -> bytes:
    clean = payload.replace("\n", "").replace(" ", "")
    try:
        return base64.b64decode(clean, validate=False)
    except (ValueError, TypeError) as exc:  # binascii.Error subclasses ValueError
        raise MultimodalError(f"invalid base64 payload: {exc}") from exc


def _looks_like_base64(text: str) -> bool:
    """Very loose base64 sniffer.  Rejects obvious non-b64 strings."""
    # Base64 uses A-Za-z0-9+/= (or -_ = for URL-safe).  Allow whitespace.
    if len(text) < 24:  # Even tiny images are much larger encoded.
        return False
    stripped = re.sub(r"\s+", "", text)
    return bool(re.fullmatch(r"[A-Za-z0-9+/=\-_]+", stripped))


_MAGIC = [
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
    (b"BM", "image/bmp"),
    (b"RIFF", "image/webp"),  # WEBP starts with RIFF....WEBP; approximation
    (b"\x00\x00\x01\x00", "image/x-icon"),
]

_EXT_MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
    ".webp": "image/webp",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
    ".ico": "image/x-icon",
    ".svg": "image/svg+xml",
}


def guess_mime_type(data: bytes, *, filename: str | None = None) -> str:
    """Best-effort MIME detection.

    Magic-byte sniff first; falls back to the filename extension; then to
    ``image/png``.  Good enough for the OpenAI / Anthropic / Gemini
    vision endpoints which are permissive about ``image/*`` prefixes.
    """
    for magic, mime in _MAGIC:
        if data.startswith(magic):
            if mime == "image/webp" and b"WEBP" not in data[:16]:
                continue
            return mime
    if filename:
        ext = Path(filename).suffix.lower()
        if ext in _EXT_MIME:
            return _EXT_MIME[ext]
    return "image/png"
