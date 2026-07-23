"""Plain-text parser — the trivial fallback.

Used for ``.txt``, ``.md``, and any extension without a dedicated parser.
Emits the whole file as a single segment; the RAG chunker splits it into
retrievable pieces downstream.
"""

from __future__ import annotations

from nexus.rag.parsers.base import ParsedDocument, ParsedSegment, ParserError


def parse_text(content: bytes | str, *, encoding: str = "utf-8") -> ParsedDocument:
    """Decode as text and return a single segment."""
    if isinstance(content, bytes):
        try:
            text = content.decode(encoding)
        except UnicodeDecodeError:
            # Common fallback for Windows-authored files.
            try:
                text = content.decode("cp1252")
            except UnicodeDecodeError as exc:
                raise ParserError(f"could not decode as text: {exc}") from exc
    else:
        text = content

    return ParsedDocument(
        segments=[ParsedSegment(text=text, metadata={})],
        format="text",
        metadata={"chars": len(text)},
    )


class TextParser:
    """Class wrapper for :func:`parse_text` — keeps the interface uniform."""

    format = "text"

    def parse(self, content: bytes | str) -> ParsedDocument:
        return parse_text(content)
