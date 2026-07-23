"""CSV / TSV parser.

Backends:

* **DuckDB** (optional) — proper quoted-field parsing, handles
  multi-line values, sniffs delimiter and encoding.
* **stdlib ``csv``** (always available) — the fallback.  Robust enough for
  well-formed files.

Rows are grouped ``rows_per_segment`` at a time (default 10) so a 10k-row
CSV becomes ~1000 retrievable chunks instead of 10k tiny ones.  Each
segment carries a rendered header line so the LLM can interpret column
values without needing another chunk.

Format::

    columns: name | age | city
    ---
    Alice | 30 | NYC
    Bob   | 25 | LA
    ...
"""

from __future__ import annotations

import csv as _csv
import io

from nexus.rag.parsers.base import ParsedDocument, ParsedSegment, ParserError


def parse_csv(
    content: bytes | str,
    *,
    delimiter: str | None = None,
    rows_per_segment: int = 10,
    filename: str | None = None,
) -> ParsedDocument:
    """Group rows into text segments.  First row is treated as the header."""
    if rows_per_segment < 1:
        raise ValueError("rows_per_segment must be >= 1")

    header, rows, backend = _read_csv(content, delimiter=delimiter, filename=filename)

    if not header and not rows:
        return ParsedDocument(
            segments=[],
            format="csv",
            metadata={"backend": backend, "rows": 0, "columns": 0},
        )

    header = header or [f"col{i}" for i in range(len(rows[0]) if rows else 0)]

    segments: list[ParsedSegment] = []
    for start in range(0, len(rows), rows_per_segment):
        block = rows[start : start + rows_per_segment]
        body = _render_block(header, block)
        segments.append(
            ParsedSegment(
                text=body,
                metadata={
                    "row_start": start,
                    "row_end": start + len(block) - 1,
                    "columns": list(header),
                },
            )
        )

    return ParsedDocument(
        segments=segments,
        format="csv",
        metadata={
            "backend": backend,
            "rows": len(rows),
            "columns": len(header),
            "column_names": list(header),
        },
    )


def _render_block(header: list[str], rows: list[list[str]]) -> str:
    """Render one row block as human-readable text."""
    header_line = "columns: " + " | ".join(header)
    body_lines = [" | ".join(_stringify(cell) for cell in row) for row in rows]
    return header_line + "\n---\n" + "\n".join(body_lines)


def _stringify(cell: object) -> str:
    if cell is None:
        return ""
    return str(cell).replace("\n", " ").replace("\r", " ")


def _read_csv(
    content: bytes | str,
    *,
    delimiter: str | None,
    filename: str | None,
) -> tuple[list[str], list[list[str]], str]:
    """Return ``(header, rows, backend_name)``."""
    is_tsv = bool(filename and filename.lower().endswith(".tsv"))
    default_delim = "\t" if is_tsv else ","

    # --- DuckDB backend (optional) ---
    try:
        import duckdb as _duckdb  # noqa: F401  # type: ignore[import-not-found]
    except ImportError:
        pass
    else:
        try:
            return _read_with_duckdb(content, delimiter or default_delim)
        except Exception:  # noqa: BLE001
            # DuckDB is picky about malformed rows; fall through cleanly
            # rather than surfacing the error.
            pass

    # --- stdlib csv fallback ---
    return _read_with_stdlib(content, delimiter or default_delim)


def _read_with_duckdb(
    content: bytes | str, delimiter: str
) -> tuple[list[str], list[list[str]], str]:
    """DuckDB read via a temporary CSV file.

    ``read_csv_auto`` only accepts file paths, so we materialise the input
    into a NamedTemporaryFile.  ``all_varchar=True`` keeps values as
    strings — the RAG use case is text embedding, not analytics.
    """
    import os
    import tempfile

    import duckdb  # type: ignore[import-not-found]

    if isinstance(content, bytes):
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError:
            text = content.decode("cp1252", errors="replace")
    else:
        text = content

    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", suffix=".csv", delete=False
    ) as tmp:
        tmp.write(text)
        tmp_path = tmp.name

    con = duckdb.connect(":memory:")
    try:
        result = con.execute(
            "SELECT * FROM read_csv_auto(?, delim=?, header=True, "
            "all_varchar=True)",
            [tmp_path, delimiter],
        )
        header = [d[0] for d in result.description or []]
        rows = [[_stringify(v) for v in row] for row in result.fetchall()]
        return header, rows, "duckdb"
    finally:
        con.close()
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def _read_with_stdlib(
    content: bytes | str, delimiter: str
) -> tuple[list[str], list[list[str]], str]:
    """Robust stdlib fallback."""
    if isinstance(content, bytes):
        for enc in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
            try:
                text = content.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        else:
            raise ParserError("could not decode CSV bytes")
    else:
        text = content

    reader = _csv.reader(io.StringIO(text), delimiter=delimiter)
    all_rows = [row for row in reader]
    if not all_rows:
        return [], [], "stdlib"
    header = all_rows[0]
    rows = all_rows[1:]
    return header, rows, "stdlib"


class CsvParser:
    """Class wrapper for :func:`parse_csv`."""

    format = "csv"

    def parse(
        self,
        content: bytes | str,
        *,
        delimiter: str | None = None,
        rows_per_segment: int = 10,
        filename: str | None = None,
    ) -> ParsedDocument:
        return parse_csv(
            content,
            delimiter=delimiter,
            rows_per_segment=rows_per_segment,
            filename=filename,
        )
