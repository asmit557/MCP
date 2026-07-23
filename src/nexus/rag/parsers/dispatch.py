"""File-extension → parser dispatch.

Mapping:

* ``.pdf`` → :func:`parse_pdf`
* ``.py``, ``.js``, ``.ts``, ``.go``, ``.rs``, ``.java``, ``.c``, ``.h``,
  ``.cpp``, ``.cc``, ``.hpp`` (etc.) → :func:`parse_code`
* ``.csv``, ``.tsv`` → :func:`parse_csv`
* everything else (``.md``, ``.txt``, no extension) → :func:`parse_text`

Extension matching is case-insensitive and uses the last suffix only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from nexus.rag.parsers.base import ParsedDocument, ParserError
from nexus.rag.parsers.code import parse_code
from nexus.rag.parsers.csv import parse_csv
from nexus.rag.parsers.pdf import parse_pdf
from nexus.rag.parsers.text import parse_text

# Extensions → parser callable + kwargs kind hint.  ``kind`` is folded
# into RAG document metadata so downstream tools can filter by format.
_DISPATCH: dict[str, tuple[Callable[..., ParsedDocument], str]] = {
    ".pdf": (parse_pdf, "pdf"),
    ".csv": (parse_csv, "csv"),
    ".tsv": (parse_csv, "csv"),
    ".py": (parse_code, "code"),
    ".pyi": (parse_code, "code"),
    ".js": (parse_code, "code"),
    ".mjs": (parse_code, "code"),
    ".jsx": (parse_code, "code"),
    ".ts": (parse_code, "code"),
    ".tsx": (parse_code, "code"),
    ".go": (parse_code, "code"),
    ".rs": (parse_code, "code"),
    ".java": (parse_code, "code"),
    ".c": (parse_code, "code"),
    ".h": (parse_code, "code"),
    ".cpp": (parse_code, "code"),
    ".cc": (parse_code, "code"),
    ".hpp": (parse_code, "code"),
}


def parser_for(filename: str) -> tuple[Callable[..., ParsedDocument], str]:
    """Return ``(parser_fn, kind)`` for a given filename."""
    ext = Path(filename).suffix.lower()
    if ext in _DISPATCH:
        return _DISPATCH[ext]
    return (parse_text, "text")


def parse_file(
    path: str | Path,
    *,
    content: bytes | None = None,
    **kwargs: Any,
) -> ParsedDocument:
    """Parse a file by path.  ``content`` overrides disk read (for tests)."""
    p = Path(path)
    if content is None:
        try:
            content = p.read_bytes()
        except OSError as exc:
            raise ParserError(f"could not read {p}: {exc}") from exc

    parser_fn, _ = parser_for(p.name)

    # Route filename to code/csv parsers that use it for language / delimiter
    # detection.  parse_pdf / parse_text ignore it.
    if parser_fn is parse_code:
        return parser_fn(content, filename=p.name, **kwargs)
    if parser_fn is parse_csv:
        return parser_fn(content, filename=p.name, **kwargs)
    return parser_fn(content, **kwargs)
