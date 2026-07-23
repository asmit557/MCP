"""HTML → plain text extraction.

Two tiers:

1. **``readability-lxml``** (optional) — strips nav / footer / sidebar
   clutter and returns just the main content.  Best quality when
   available.
2. **Stdlib fallback** — strips ``<script>`` / ``<style>`` / ``<noscript>``
   blocks then removes remaining tags.  Collapses whitespace.  Good
   enough that the LLM can still find the answer, but includes some
   navigation noise.

Both tiers ignore markup structure — the LLM handles that.  Titles are
extracted separately from the ``<title>`` tag or the first ``<h1>``.
"""

from __future__ import annotations

import re

_SCRIPT_STYLE_RE = re.compile(
    r"<(script|style|noscript)[^>]*>.*?</\1>", re.DOTALL | re.IGNORECASE
)
_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.DOTALL | re.IGNORECASE)
_H1_RE = re.compile(r"<h1[^>]*>(.*?)</h1>", re.DOTALL | re.IGNORECASE)

_HTML_ENTITIES = {
    "&amp;": "&",
    "&lt;": "<",
    "&gt;": ">",
    "&quot;": '"',
    "&#39;": "'",
    "&apos;": "'",
    "&nbsp;": " ",
    "&mdash;": "—",
    "&ndash;": "–",
    "&hellip;": "…",
    "&rsquo;": "’",
    "&lsquo;": "‘",
    "&ldquo;": "“",
    "&rdquo;": "”",
}


def clean_html_to_text(html: str, *, max_chars: int | None = None) -> str:
    """Return readable text from ``html``.  ``max_chars`` truncates output."""
    if not html:
        return ""

    text = _try_readability(html) or _stdlib_extract(html)
    text = _decode_entities(text)
    text = _WS_RE.sub(" ", text).strip()
    if max_chars is not None and len(text) > max_chars:
        text = text[:max_chars].rstrip() + "…"
    return text


def extract_title(html: str) -> str:
    """First ``<title>`` (or ``<h1>``) contents, or empty string."""
    m = _TITLE_RE.search(html)
    if m:
        return _decode_entities(_TAG_RE.sub("", m.group(1)).strip())
    m = _H1_RE.search(html)
    if m:
        return _decode_entities(_TAG_RE.sub("", m.group(1)).strip())
    return ""


def _try_readability(html: str) -> str | None:
    """Return readability's article text, or ``None`` if unavailable."""
    try:
        from readability import Document  # type: ignore[import-not-found]
    except ImportError:
        return None
    try:
        doc = Document(html)
        summary_html = doc.summary(html_partial=True) or ""
    except Exception:  # noqa: BLE001
        return None
    return _stdlib_extract(summary_html)


def _stdlib_extract(html: str) -> str:
    """Strip scripts / styles / tags — good enough baseline."""
    html = _SCRIPT_STYLE_RE.sub(" ", html)
    html = _COMMENT_RE.sub(" ", html)
    text = _TAG_RE.sub(" ", html)
    return text


def _decode_entities(text: str) -> str:
    for entity, char in _HTML_ENTITIES.items():
        text = text.replace(entity, char)
    # Numeric entities: &#NN; and &#xNN;
    text = re.sub(
        r"&#(\d+);",
        lambda m: chr(int(m.group(1))) if int(m.group(1)) < 0x110000 else m.group(0),
        text,
    )
    text = re.sub(
        r"&#x([0-9A-Fa-f]+);",
        lambda m: chr(int(m.group(1), 16)) if int(m.group(1), 16) < 0x110000 else m.group(0),
        text,
    )
    return text
