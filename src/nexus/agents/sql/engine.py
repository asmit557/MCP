"""SQL execution engines.

Two implementations, same interface:

* :class:`DuckDBEngine` — the primary.  Handles CSV, Parquet, JSON, and
  SQLite files natively (via the ``sqlite_scanner`` extension when
  loadable).  Chosen when ``duckdb`` is importable.
* :class:`SqliteEngine` — stdlib fallback.  ``sqlite3`` for real SQLite
  files; CSVs are read via ``csv.DictReader`` and loaded into in-memory
  temp tables.  No Parquet support.

Both engines expose ``attach()``, ``list_tables()``, ``describe()``,
``execute()``, and ``close()``.  All execution goes through the safety
layer (:func:`ensure_read_only`) — the engine assumes SQL has already
been validated.
"""

from __future__ import annotations

import csv
import io
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


class SQLEngine(Protocol):
    """Uniform surface: attach sources, inspect them, run queries."""

    name: str

    def attach(self, alias: str, path: str, kind: str) -> None: ...
    def list_tables(self) -> list[tuple[str, str]]: ...
    def describe(self, table: str) -> list[tuple[str, str]]: ...
    def execute(
        self, sql: str, *, max_rows: int
    ) -> tuple[list[str], list[list[Any]], bool]: ...
    def close(self) -> None: ...


class SQLEngineError(Exception):
    """Raised on engine-level failures."""


def build_default_engine() -> "SQLEngine":
    """Return the best engine available: DuckDB if importable, else SQLite."""
    try:
        import duckdb  # noqa: F401
    except ImportError:
        return SqliteEngine()
    return DuckDBEngine()


# ---------------------------------------------------------------------------
# DuckDB
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _Attachment:
    alias: str
    path: str
    kind: str
    """One of ``sqlite``, ``csv``, ``tsv``, ``parquet``, ``json``."""


class DuckDBEngine:
    """In-memory DuckDB catalog with attached sources."""

    name = "duckdb"

    def __init__(self) -> None:
        try:
            import duckdb  # type: ignore[import-not-found]
        except ImportError as exc:
            raise SQLEngineError(
                "duckdb is not installed.  "
                'install with `pip install "nexus-mcp[rag]"`.'
            ) from exc
        self._duckdb = duckdb
        self._con = duckdb.connect(":memory:")
        self._attached: dict[str, _Attachment] = {}
        self._sqlite_extension_ok = self._load_sqlite_extension()

    # --------------------------------------------------------------
    # Attach
    # --------------------------------------------------------------

    def attach(self, alias: str, path: str, kind: str) -> None:
        alias = _validate_alias(alias)
        p = Path(path).expanduser()
        if not p.exists() and kind != "csv_bytes":
            raise SQLEngineError(f"path does not exist: {p}")

        if kind == "sqlite":
            self._attach_sqlite(alias, str(p))
        elif kind in ("csv", "tsv"):
            self._attach_csv(alias, str(p), kind)
        elif kind == "parquet":
            self._attach_parquet(alias, str(p))
        elif kind == "json":
            self._attach_json(alias, str(p))
        else:
            raise SQLEngineError(f"unknown source kind {kind!r}")

        self._attached[alias] = _Attachment(
            alias=alias, path=str(p), kind=kind
        )

    def _attach_sqlite(self, alias: str, path: str) -> None:
        if not self._sqlite_extension_ok:
            # Fallback: read every table into a DuckDB table one-shot.
            self._copy_sqlite_via_stdlib(alias, path)
            return
        try:
            self._con.execute(
                f"ATTACH ? AS \"{alias}\" (TYPE sqlite, READ_ONLY)",
                [path],
            )
        except Exception:
            # Extension present but ATTACH failed — fall back to copy.
            self._copy_sqlite_via_stdlib(alias, path)

    def _copy_sqlite_via_stdlib(self, alias: str, path: str) -> None:
        """Copy every SQLite table into DuckDB as ``alias__<table>``.

        Used when the ``sqlite_scanner`` extension is unavailable.  Runs
        one ``CREATE TABLE`` + parameterised ``INSERT`` per source table
        — fine at M3 scale (thousands of rows), noticeably slow beyond
        that.  All values land as ``VARCHAR`` since SQLite is dynamically
        typed and we're not paying to sniff.
        """
        sq = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            cur = sq.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name NOT LIKE 'sqlite_%'"
            )
            tables = [row[0] for row in cur.fetchall()]
            for tbl in tables:
                cols = [row[1] for row in sq.execute(f'PRAGMA table_info("{tbl}")')]
                if not cols:
                    continue
                target = f'"{alias}__{tbl}"'
                col_defs = ", ".join(f'"{c}" VARCHAR' for c in cols)
                self._con.execute(
                    f"CREATE OR REPLACE TABLE {target} ({col_defs})"
                )
                placeholders = ", ".join(["?"] * len(cols))
                insert_sql = f"INSERT INTO {target} VALUES ({placeholders})"
                rows = sq.execute(f'SELECT * FROM "{tbl}"').fetchall()
                if rows:
                    self._con.executemany(
                        insert_sql,
                        [tuple(_stringify_cell(v) for v in r) for r in rows],
                    )
        finally:
            sq.close()

    def _attach_csv(self, alias: str, path: str, kind: str) -> None:
        delim = "\t" if kind == "tsv" else ","
        self._con.execute(
            f'CREATE OR REPLACE VIEW "{alias}" AS '
            f"SELECT * FROM read_csv_auto(?, delim=?, header=True)",
            [path, delim],
        )

    def _attach_parquet(self, alias: str, path: str) -> None:
        self._con.execute(
            f'CREATE OR REPLACE VIEW "{alias}" AS SELECT * FROM read_parquet(?)',
            [path],
        )

    def _attach_json(self, alias: str, path: str) -> None:
        self._con.execute(
            f'CREATE OR REPLACE VIEW "{alias}" AS SELECT * FROM read_json_auto(?)',
            [path],
        )

    def _load_sqlite_extension(self) -> bool:
        try:
            self._con.execute("INSTALL sqlite")
            self._con.execute("LOAD sqlite")
            return True
        except Exception:  # noqa: BLE001
            return False

    # --------------------------------------------------------------
    # Inspect
    # --------------------------------------------------------------

    def list_tables(self) -> list[tuple[str, str]]:
        """Return ``[(qualified_name, kind)]``.

        For SQLite attachments the qualified name is ``alias.table``; for
        CSV/Parquet views it's just the alias.
        """
        result: list[tuple[str, str]] = []
        rows = self._con.execute(
            "SELECT table_schema, table_name FROM information_schema.tables "
            "WHERE table_schema NOT IN ('information_schema', 'pg_catalog')"
        ).fetchall()
        for schema, name in rows:
            if schema in (None, "main", "temp"):
                qname = name
            else:
                qname = f"{schema}.{name}"
            kind = self._attached.get(schema, self._attached.get(name))
            result.append((qname, kind.kind if kind else "view"))
        return result

    def describe(self, table: str) -> list[tuple[str, str]]:
        # Split alias.table if present.
        if "." in table:
            schema, name = table.split(".", 1)
            rows = self._con.execute(
                "SELECT column_name, data_type FROM information_schema.columns "
                "WHERE table_schema = ? AND table_name = ? ORDER BY ordinal_position",
                [schema, name],
            ).fetchall()
        else:
            rows = self._con.execute(
                "SELECT column_name, data_type FROM information_schema.columns "
                "WHERE table_name = ? ORDER BY ordinal_position",
                [table],
            ).fetchall()
        return [(r[0], r[1]) for r in rows]

    # --------------------------------------------------------------
    # Execute
    # --------------------------------------------------------------

    def execute(
        self, sql: str, *, max_rows: int
    ) -> tuple[list[str], list[list[Any]], bool]:
        result = self._con.execute(sql)
        columns = [d[0] for d in result.description or []]
        # Fetch max_rows + 1 to detect truncation.
        raw = result.fetchmany(max_rows + 1)
        truncated = len(raw) > max_rows
        rows = [list(r) for r in raw[:max_rows]]
        return columns, rows, truncated

    def close(self) -> None:
        try:
            self._con.close()
        except Exception:  # noqa: BLE001
            pass


def _stringify_cell(value: Any) -> str | None:
    """Coerce a SQLite value to text — keeps ``None`` for NULL."""
    if value is None:
        return None
    if isinstance(value, (bytes, bytearray)):
        try:
            return bytes(value).decode("utf-8")
        except UnicodeDecodeError:
            return bytes(value).decode("latin-1", errors="replace")
    return str(value)


# ---------------------------------------------------------------------------
# SQLite (stdlib fallback)
# ---------------------------------------------------------------------------


class SqliteEngine:
    """Read-only stdlib SQLite catalog.

    Real SQLite files attach as ``ATTACH DATABASE ... AS alias``; CSVs
    are loaded into in-memory tables named after the alias.
    """

    name = "sqlite"

    def __init__(self) -> None:
        # ``uri=True`` on the main connection propagates URI support to
        # ATTACH statements, letting us enforce read-only mode per-source.
        # ``check_same_thread=False`` lets :meth:`SQLAgent.ask` execute
        # queries via ``asyncio.to_thread`` — safe because the agent
        # holds an ``asyncio.Lock`` around every call.
        self._con = sqlite3.connect(
            ":memory:", uri=True, check_same_thread=False
        )
        self._con.row_factory = sqlite3.Row
        self._attached: dict[str, _Attachment] = {}

    def attach(self, alias: str, path: str, kind: str) -> None:
        alias = _validate_alias(alias)
        p = Path(path).expanduser()
        if kind in ("parquet", "json"):
            raise SQLEngineError(
                f"{kind} sources require duckdb; install with `pip install duckdb`"
            )
        if not p.exists():
            raise SQLEngineError(f"path does not exist: {p}")

        if kind == "sqlite":
            # ``Path.as_uri`` produces the correct ``file:///C:/...`` form
            # on Windows.  Appending ``?mode=ro`` puts SQLite into
            # read-only mode — belt-and-braces on top of the safety layer.
            uri = p.as_uri() + "?mode=ro"
            self._con.execute(f'ATTACH DATABASE ? AS "{alias}"', [uri])
        elif kind in ("csv", "tsv"):
            self._load_csv(alias, str(p), delimiter="\t" if kind == "tsv" else ",")
        else:
            raise SQLEngineError(f"unknown source kind {kind!r}")

        self._attached[alias] = _Attachment(
            alias=alias, path=str(p), kind=kind
        )

    def _load_csv(self, alias: str, path: str, *, delimiter: str) -> None:
        with open(path, newline="", encoding="utf-8", errors="replace") as fh:
            reader = csv.reader(fh, delimiter=delimiter)
            header = next(reader, None)
            if not header:
                raise SQLEngineError(f"CSV {path!r} is empty")
            columns = [_sanitize_ident(c) for c in header]
            col_defs = ", ".join(f'"{c}" TEXT' for c in columns)
            self._con.execute(f'CREATE TABLE "{alias}" ({col_defs})')
            placeholder = ",".join(["?"] * len(columns))
            insert_sql = f'INSERT INTO "{alias}" VALUES ({placeholder})'
            batch: list[tuple[Any, ...]] = []
            for row in reader:
                # Pad/truncate row to header length so ragged CSVs still load.
                if len(row) < len(columns):
                    row = row + [""] * (len(columns) - len(row))
                elif len(row) > len(columns):
                    row = row[: len(columns)]
                batch.append(tuple(row))
                if len(batch) >= 500:
                    self._con.executemany(insert_sql, batch)
                    batch.clear()
            if batch:
                self._con.executemany(insert_sql, batch)
        self._con.commit()

    def list_tables(self) -> list[tuple[str, str]]:
        cur = self._con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name NOT LIKE 'sqlite_%'"
        )
        tables = [(row[0], "table") for row in cur.fetchall()]
        # Attached databases: each has its own sqlite_master.
        for alias, att in self._attached.items():
            if att.kind != "sqlite":
                continue
            cur = self._con.execute(
                f"SELECT name FROM \"{alias}\".sqlite_master "
                f"WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            )
            for row in cur.fetchall():
                tables.append((f"{alias}.{row[0]}", "table"))
        return tables

    def describe(self, table: str) -> list[tuple[str, str]]:
        if "." in table:
            alias, name = table.split(".", 1)
            cur = self._con.execute(f'PRAGMA "{alias}".table_info("{name}")')
        else:
            cur = self._con.execute(f'PRAGMA table_info("{table}")')
        return [(row[1], row[2] or "TEXT") for row in cur.fetchall()]

    def execute(
        self, sql: str, *, max_rows: int
    ) -> tuple[list[str], list[list[Any]], bool]:
        cur = self._con.execute(sql)
        columns = [d[0] for d in cur.description or []]
        raw = cur.fetchmany(max_rows + 1)
        truncated = len(raw) > max_rows
        rows = [list(r) for r in raw[:max_rows]]
        return columns, rows, truncated

    def close(self) -> None:
        try:
            self._con.close()
        except Exception:  # noqa: BLE001
            pass


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

import re as _re

_IDENT_RE = _re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _validate_alias(alias: str) -> str:
    """Alias must be a plain identifier — it goes into SQL unquoted."""
    if not _IDENT_RE.match(alias):
        raise SQLEngineError(
            f"alias {alias!r} must match ^[A-Za-z_][A-Za-z0-9_]*$"
        )
    return alias


def _sanitize_ident(name: str) -> str:
    """Coerce a CSV header into a safe SQL identifier.

    Falls back to ``col`` + index when the header is empty.
    """
    s = _re.sub(r"[^A-Za-z0-9_]", "_", (name or "").strip())
    if not s or s[0].isdigit():
        s = "c_" + s
    return s
