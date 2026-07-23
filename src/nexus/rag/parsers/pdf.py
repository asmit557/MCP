"""PDF parser.

Two backend implementations, tried in order:

1. **PyMuPDF (``fitz``)** — fastest, best text extraction quality.
2. **pdfplumber** — pure Python, more permissive with malformed PDFs.

Both are optional deps (``pip install "nexus-mcp[rag]"``).  Missing both →
:class:`ParserError` with an install hint.

Emits one :class:`ParsedSegment` per page with ``metadata={"page": N}``
(1-based).  Blank pages are dropped — they'd otherwise add noise chunks
that always score zero.
"""

from __future__ import annotations

import io

from nexus.rag.parsers.base import ParsedDocument, ParsedSegment, ParserError


def parse_pdf(content: bytes) -> ParsedDocument:
    """Extract text per page.  Skips blank pages."""
    if not isinstance(content, (bytes, bytearray)):
        raise ParserError("PDF parser needs bytes input")

    text_per_page, backend = _extract_pages(bytes(content))

    segments: list[ParsedSegment] = []
    for i, page_text in enumerate(text_per_page, start=1):
        clean = page_text.strip()
        if not clean:
            continue
        segments.append(
            ParsedSegment(text=clean, metadata={"page": i})
        )

    return ParsedDocument(
        segments=segments,
        format="pdf",
        metadata={
            "backend": backend,
            "total_pages": len(text_per_page),
            "text_pages": len(segments),
        },
    )


def _extract_pages(pdf_bytes: bytes) -> tuple[list[str], str]:
    """Return ``(pages, backend_name)``.  Tries pymupdf, then pdfplumber."""
    # --- pymupdf (fitz) ---
    try:
        import fitz  # type: ignore[import-not-found]
    except ImportError:
        fitz = None
    if fitz is not None:
        try:
            pages: list[str] = []
            with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
                for page in doc:
                    pages.append(page.get_text("text"))
            return pages, "pymupdf"
        except Exception as exc:  # noqa: BLE001
            # Try pdfplumber before giving up.
            _last_exc = exc

    # --- pdfplumber ---
    try:
        import pdfplumber  # type: ignore[import-not-found]
    except ImportError:
        pdfplumber = None
    if pdfplumber is not None:
        try:
            pages = []
            with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
                for page in pdf.pages:
                    pages.append(page.extract_text() or "")
            return pages, "pdfplumber"
        except Exception as exc:  # noqa: BLE001
            raise ParserError(f"pdfplumber failed: {exc}") from exc

    raise ParserError(
        "no PDF backend installed.  "
        'install with `pip install "nexus-mcp[rag]"` '
        "(provides pymupdf + pdfplumber)."
    )


class PdfParser:
    """Class wrapper for :func:`parse_pdf`."""

    format = "pdf"

    def parse(self, content: bytes) -> ParsedDocument:
        return parse_pdf(content)
