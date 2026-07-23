"""Source-code parser.

Semantic-aware: one segment per top-level function or class, so retrieval
returns a whole definition instead of the middle 500 chars of it.  Each
segment carries ``metadata={"name": ..., "kind": ..., "line": start_line,
"language": lang}``.

Backends (auto-selected):

* **tree-sitter** with pre-built grammars via ``tree-sitter-languages`` —
  proper AST parsing.  Handles nested functions, decorators, etc.
* **Regex fallback** — recognises ``def``/``class``/``function``/``func``
  boundaries for the common languages (Python, JS/TS, Go, Rust, Java).
  Good enough that most retrievals still cite the containing function.
* **Line-chunker fallback** — if the language isn't recognised at all,
  splits into ~50-line blocks.  Everything indexes; nothing crashes.
"""

from __future__ import annotations

import re

from nexus.rag.parsers.base import ParsedDocument, ParsedSegment, ParserError

# Extension → language mapping.  Only languages we have regex patterns for
# are listed; everything else falls back to line-chunking.
_EXT_TO_LANG: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".js": "javascript",
    ".mjs": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".hpp": "cpp",
}


def parse_code(
    content: bytes | str,
    *,
    filename: str | None = None,
    language: str | None = None,
) -> ParsedDocument:
    """Split source code into semantic segments.

    ``language`` overrides detection.  ``filename`` is used only for the
    extension → language guess.
    """
    text = _decode(content)
    lang = language or _detect_language(filename)

    # Try tree-sitter for accuracy.  Fall back to regex if unavailable.
    segments = _segment_with_tree_sitter(text, lang) if lang else None
    if segments is None:
        segments = _segment_with_regex(text, lang)

    if not segments:
        # Neither strategy found any defs — chunk by line blocks so the
        # file still indexes at all.
        segments = _segment_by_lines(text, block_lines=50, language=lang)

    for seg in segments:
        if lang and "language" not in seg.metadata:
            seg.metadata.setdefault("language", lang)

    return ParsedDocument(
        segments=segments,
        format="code",
        metadata={
            "language": lang or "unknown",
            "lines": text.count("\n") + 1,
            "segments": len(segments),
        },
    )


def _decode(content: bytes | str) -> str:
    if isinstance(content, str):
        return content
    for enc in ("utf-8", "cp1252", "latin-1"):
        try:
            return content.decode(enc)
        except UnicodeDecodeError:
            continue
    raise ParserError("could not decode source as text")


def _detect_language(filename: str | None) -> str | None:
    if not filename:
        return None
    fn = filename.lower()
    for ext, lang in _EXT_TO_LANG.items():
        if fn.endswith(ext):
            return lang
    return None


# ---------------------------------------------------------------------------
# tree-sitter backend (optional)
# ---------------------------------------------------------------------------


def _segment_with_tree_sitter(
    text: str, language: str
) -> list[ParsedSegment] | None:
    """Return segments via tree-sitter, or ``None`` if unavailable."""
    try:
        from tree_sitter_languages import get_parser  # type: ignore[import-not-found]
    except ImportError:
        try:
            # Newer package that replaced tree-sitter-languages.
            from tree_sitter_language_pack import get_parser  # type: ignore[import-not-found]
        except ImportError:
            return None

    try:
        parser = get_parser(language)
    except Exception:  # noqa: BLE001
        # Language grammar missing; caller falls back.
        return None

    tree = parser.parse(text.encode("utf-8"))
    # Node types that define a "top-level chunk" across the languages we
    # support.  Order matters; earlier matches win on nested defs.
    target_types = {
        "function_definition",
        "function_declaration",
        "method_definition",
        "method_declaration",
        "class_definition",
        "class_declaration",
        "impl_item",  # rust
        "struct_item",  # rust
    }

    segments: list[ParsedSegment] = []
    src_bytes = text.encode("utf-8")

    def walk(node) -> None:
        if node.type in target_types:
            name = _tree_sitter_name(node)
            start_line = node.start_point[0] + 1
            segments.append(
                ParsedSegment(
                    text=src_bytes[node.start_byte : node.end_byte].decode(
                        "utf-8", errors="replace"
                    ),
                    metadata={
                        "kind": node.type,
                        "name": name,
                        "line": start_line,
                    },
                )
            )
            # Don't recurse into methods of already-captured class — keeps
            # the class whole.  For top-level fns this is a no-op.
            return
        for child in node.children:
            walk(child)

    walk(tree.root_node)
    return segments if segments else None


def _tree_sitter_name(node) -> str:
    """Best-effort identifier extraction from a tree-sitter node."""
    for child in node.children:
        if child.type == "identifier" or child.type.endswith("_identifier"):
            return child.text.decode("utf-8", errors="replace")
    for child in node.children:
        for grand in child.children:
            if grand.type == "identifier":
                return grand.text.decode("utf-8", errors="replace")
    return "<anonymous>"


# ---------------------------------------------------------------------------
# Regex fallback
# ---------------------------------------------------------------------------

# Match top-level function/class/method definitions per language.  Keeps
# multi-line signatures together via `[^{:\n]*?` and lookaheads.
_REGEX_PATTERNS: dict[str, list[tuple[str, re.Pattern[str]]]] = {
    "python": [
        (
            "function",
            re.compile(r"^(?:async\s+)?def\s+(\w+)\s*\(", re.MULTILINE),
        ),
        ("class", re.compile(r"^class\s+(\w+)\s*[(:]", re.MULTILINE)),
    ],
    "javascript": [
        ("function", re.compile(r"^\s*function\s+(\w+)\s*\(", re.MULTILINE)),
        ("class", re.compile(r"^\s*class\s+(\w+)\s*[{<]", re.MULTILINE)),
        (
            "arrow",
            re.compile(
                r"^\s*(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s+)?"
                r"(?:\([^)]*\)|[a-zA-Z_$][\w$]*)\s*=>",
                re.MULTILINE,
            ),
        ),
    ],
    "typescript": None,  # populated below (same as javascript + interfaces)
    "go": [
        (
            "function",
            re.compile(r"^func\s+(?:\([^)]+\)\s+)?(\w+)\s*\(", re.MULTILINE),
        ),
        ("type", re.compile(r"^type\s+(\w+)\s+(?:struct|interface)", re.MULTILINE)),
    ],
    "rust": [
        (
            "function",
            re.compile(r"^\s*(?:pub\s+)?(?:async\s+)?fn\s+(\w+)", re.MULTILINE),
        ),
        (
            "struct",
            re.compile(r"^\s*(?:pub\s+)?struct\s+(\w+)", re.MULTILINE),
        ),
        ("impl", re.compile(r"^\s*impl(?:<[^>]+>)?\s+(\w+)", re.MULTILINE)),
    ],
    "java": [
        (
            "method",
            re.compile(
                r"^\s*(?:public|private|protected|static|\s)+[\w<>[\],\s]+\s+"
                r"(\w+)\s*\([^)]*\)\s*(?:throws\s+[\w,\s]+)?\s*\{",
                re.MULTILINE,
            ),
        ),
        (
            "class",
            re.compile(
                r"^\s*(?:public|private|protected|abstract|final|\s)*"
                r"class\s+(\w+)",
                re.MULTILINE,
            ),
        ),
    ],
    "c": [
        (
            "function",
            re.compile(
                r"^[\w\s\*]+\s+(\w+)\s*\([^)]*\)\s*(?:\{|$)", re.MULTILINE
            ),
        ),
    ],
    "cpp": [
        (
            "function",
            re.compile(
                r"^[\w\s\*:&<>,]+\s+(\w+)\s*\([^)]*\)\s*(?:\{|$)", re.MULTILINE
            ),
        ),
        ("class", re.compile(r"^\s*class\s+(\w+)", re.MULTILINE)),
    ],
}
_REGEX_PATTERNS["typescript"] = _REGEX_PATTERNS["javascript"] + [
    ("interface", re.compile(r"^\s*(?:export\s+)?interface\s+(\w+)", re.MULTILINE)),
    (
        "type",
        re.compile(r"^\s*(?:export\s+)?type\s+(\w+)\s*=", re.MULTILINE),
    ),
]


def _segment_with_regex(
    text: str, language: str | None
) -> list[ParsedSegment]:
    """Split by regex-detected top-level definitions."""
    if not language or language not in _REGEX_PATTERNS:
        return []

    boundaries: list[tuple[int, str, str]] = []  # (start_offset, kind, name)
    for kind, pattern in _REGEX_PATTERNS[language]:
        for m in pattern.finditer(text):
            boundaries.append((m.start(), kind, m.group(1)))

    if not boundaries:
        return []

    # Dedup on offset, sort ascending.  Adjacent matches collapse to one.
    boundaries.sort(key=lambda b: b[0])
    unique: list[tuple[int, str, str]] = []
    seen: set[int] = set()
    for start, kind, name in boundaries:
        if start in seen:
            continue
        seen.add(start)
        unique.append((start, kind, name))

    segments: list[ParsedSegment] = []
    # Prologue — imports, module docstring, etc. — becomes its own segment
    # only if there's meaningful non-whitespace before the first def.
    first_start = unique[0][0]
    if first_start > 0 and text[:first_start].strip():
        segments.append(
            ParsedSegment(
                text=text[:first_start].rstrip(),
                metadata={
                    "kind": "prologue",
                    "name": "<module>",
                    "line": 1,
                },
            )
        )

    for i, (start, kind, name) in enumerate(unique):
        end = unique[i + 1][0] if i + 1 < len(unique) else len(text)
        chunk = text[start:end].rstrip()
        if not chunk:
            continue
        line = text.count("\n", 0, start) + 1
        segments.append(
            ParsedSegment(
                text=chunk,
                metadata={"kind": kind, "name": name, "line": line},
            )
        )

    return segments


# ---------------------------------------------------------------------------
# Line-block fallback
# ---------------------------------------------------------------------------


def _segment_by_lines(
    text: str, *, block_lines: int = 50, language: str | None
) -> list[ParsedSegment]:
    """Last-ditch fallback: split into N-line blocks."""
    lines = text.split("\n")
    if not lines:
        return []
    segments: list[ParsedSegment] = []
    for i in range(0, len(lines), block_lines):
        block = "\n".join(lines[i : i + block_lines]).strip()
        if not block:
            continue
        segments.append(
            ParsedSegment(
                text=block,
                metadata={
                    "kind": "block",
                    "line": i + 1,
                    "language": language or "unknown",
                },
            )
        )
    return segments


class CodeParser:
    """Class wrapper for :func:`parse_code`."""

    format = "code"

    def parse(
        self,
        content: bytes | str,
        *,
        filename: str | None = None,
        language: str | None = None,
    ) -> ParsedDocument:
        return parse_code(content, filename=filename, language=language)
