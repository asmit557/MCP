"""File parsers for :class:`RAGService`.

Each parser turns file bytes (or a path) into a list of
:class:`ParsedSegment` records — the smallest citable unit for the source
format.  For PDFs that's a page; for code it's a function or class
definition; for CSVs it's a row.  Segments carry format-specific metadata
(``page``, ``function``, ``row_index``) so retrieved chunks can point back
at exactly where they came from.

Optional dependencies are checked lazily.  Missing deps raise
:class:`ParserError` with a hint on which extra to install — the RAG
service never crashes at import time just because ``duckdb`` is missing.

Dispatch is by file extension; see :func:`parse_file` for the mapping.
"""

from __future__ import annotations

from nexus.rag.parsers.base import (
    ParsedDocument,
    ParsedSegment,
    ParserError,
)
from nexus.rag.parsers.code import CodeParser, parse_code
from nexus.rag.parsers.csv import CsvParser, parse_csv
from nexus.rag.parsers.dispatch import parse_file, parser_for
from nexus.rag.parsers.pdf import PdfParser, parse_pdf
from nexus.rag.parsers.text import TextParser, parse_text

__all__ = [
    "CodeParser",
    "CsvParser",
    "ParsedDocument",
    "ParsedSegment",
    "ParserError",
    "PdfParser",
    "TextParser",
    "parse_code",
    "parse_csv",
    "parse_file",
    "parse_pdf",
    "parse_text",
    "parser_for",
]
