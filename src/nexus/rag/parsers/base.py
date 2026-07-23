"""Shared parser types.

A :class:`ParsedSegment` is one citable unit of a source document — its
``text`` is what gets indexed, and its ``metadata`` describes where in the
source it came from (page number for PDFs, function name + line span for
code, row index + primary key for CSVs).  The RAG service stores this
metadata on each chunk so retrieval hits can point back at the exact
region.

Parsers must be pure and stateless.  Callers are responsible for reading
bytes from disk; parsers accept ``bytes`` (or ``str``) plus an optional
filename hint and return a :class:`ParsedDocument`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class ParserError(Exception):
    """Raised on parser failures — missing dependency, malformed input, etc."""


@dataclass(frozen=True, slots=True)
class ParsedSegment:
    """One citable region of the source document."""

    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ParsedDocument:
    """The result of parsing one file."""

    segments: list[ParsedSegment]
    format: str
    """Short label: ``'pdf'``, ``'code'``, ``'csv'``, ``'text'``."""
    metadata: dict[str, Any] = field(default_factory=dict)
    """Document-level metadata: page count, language, row count, etc."""

    @property
    def joined_text(self) -> str:
        """All segments concatenated — used for content-hash dedup."""
        return "\n\n".join(s.text for s in self.segments)
