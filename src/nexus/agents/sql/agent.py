"""SQL-over-local-data agent.

Registers sources → snapshots their schema → asks the router pipeline to
translate a natural-language question into a SQL query → validates it →
executes it against the engine → returns rows.

The LLM only ever sees column names, types, and 3 sample rows per table;
never the full data.  The generated SQL is validated by
:func:`ensure_read_only` before it hits the engine — so even if the model
tries to write a ``DELETE`` (e.g. via prompt injection through indexed
content), it never runs.

Failure modes surface as :class:`SQLAgentError` — one exception type for
registration, schema, generation, and execution errors.  Callers can log
the ``sql`` field on the raised error to inspect what the LLM produced.
"""

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any, TYPE_CHECKING

import structlog

from nexus.agents.sql.engine import (
    SQLEngine,
    SQLEngineError,
    build_default_engine,
)
from nexus.agents.sql.safety import SQLSafetyError, ensure_read_only

if TYPE_CHECKING:
    from nexus.router.pipeline import RouterPipeline

_log = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SourceInfo:
    alias: str
    path: str
    kind: str


@dataclass(frozen=True, slots=True)
class TableSchema:
    name: str
    columns: list[tuple[str, str]]
    """``[(column_name, sql_type), ...]``."""
    sample_rows: list[list[Any]] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class SQLResult:
    question: str
    sql: str
    columns: list[str]
    rows: list[list[Any]]
    row_count: int
    truncated: bool
    latency_ms: int
    tokens_in: int
    tokens_out: int
    cost_usd: Decimal


class SQLAgentError(Exception):
    """Raised on registration, generation, safety, or execution failure.

    The offending SQL (when generation ran) is exposed as ``sql`` so
    callers can log it without needing to reparse the message.
    """

    def __init__(self, message: str, *, sql: str | None = None) -> None:
        super().__init__(message)
        self.sql = sql


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_NL_TO_SQL_PROMPT = (
    "You are a SQL expert.  Translate the user's question into a single "
    "read-only SQL query for the engine described below.  Rules:\n"
    "- ONLY output SQL.  No markdown fences, no prose, no comments.\n"
    "- SELECT / WITH only.  Never INSERT / UPDATE / DELETE / DDL.\n"
    "- Use the exact table + column names from the schema.\n"
    "- Add a LIMIT clause (<= {max_rows}) unless the query is an "
    "aggregate returning a single row.\n"
    "- When multiple tables could answer, pick the most specific one.\n\n"
    "Engine: {engine}\n\n"
    "Schema:\n{schema}\n\n"
    "Question: {question}\n\n"
    "SQL:"
)


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


_SQL_FENCE_RE = re.compile(
    r"```(?:sql)?\s*(.*?)```", re.DOTALL | re.IGNORECASE
)


class SQLAgent:
    """Ask questions of your local SQL / CSV / Parquet data."""

    def __init__(
        self,
        pipeline: "RouterPipeline",
        *,
        engine: SQLEngine | None = None,
        max_rows: int = 100,
        sample_rows: int = 3,
    ) -> None:
        self._pipeline = pipeline
        self._engine = engine or build_default_engine()
        self._max_rows = max_rows
        self._sample_rows = sample_rows
        self._sources: dict[str, SourceInfo] = {}
        self._exec_lock = asyncio.Lock()

    # ------------------------------------------------------------------
    # Sources
    # ------------------------------------------------------------------

    def register_source(
        self,
        alias: str,
        path: str,
        *,
        kind: str | None = None,
    ) -> SourceInfo:
        """Attach a source under ``alias``.  ``kind`` auto-detected by extension."""
        if alias in self._sources:
            raise SQLAgentError(f"source {alias!r} already registered")
        resolved_kind = kind or _detect_kind(path)
        try:
            self._engine.attach(alias, path, resolved_kind)
        except SQLEngineError as exc:
            raise SQLAgentError(str(exc)) from exc
        info = SourceInfo(alias=alias, path=str(path), kind=resolved_kind)
        self._sources[alias] = info
        _log.info(
            "sql.source_registered",
            alias=alias,
            kind=resolved_kind,
            path=str(path),
        )
        return info

    def list_sources(self) -> list[SourceInfo]:
        return list(self._sources.values())

    def list_tables(self) -> list[str]:
        return [name for name, _kind in self._engine.list_tables()]

    def describe_table(self, table: str) -> TableSchema:
        cols = self._engine.describe(table)
        if not cols:
            raise SQLAgentError(f"unknown table {table!r}")
        # Sample a few rows for the LLM context.
        try:
            _, rows, _ = self._engine.execute(
                f'SELECT * FROM "{table}" LIMIT {self._sample_rows}'
                if "." not in table
                else f"SELECT * FROM {_quote_qualified(table)} LIMIT {self._sample_rows}",
                max_rows=self._sample_rows,
            )
        except Exception:  # noqa: BLE001
            rows = []
        return TableSchema(name=table, columns=cols, sample_rows=rows)

    # ------------------------------------------------------------------
    # Ask
    # ------------------------------------------------------------------

    async def ask(
        self,
        question: str,
        *,
        tables: list[str] | None = None,
        max_rows: int | None = None,
    ) -> SQLResult:
        """Translate ``question`` to SQL and execute it."""
        start = time.time()
        max_rows = max_rows or self._max_rows

        # Pick tables to expose to the LLM.  Default: everything attached.
        available = self.list_tables()
        if not available:
            raise SQLAgentError(
                "no tables registered — call register_source() first"
            )
        target_tables = tables or available
        for t in target_tables:
            if t not in available:
                raise SQLAgentError(f"table {t!r} not registered")

        # Build a compact schema description.
        schema_blob = self._render_schema(target_tables)
        prompt = _NL_TO_SQL_PROMPT.format(
            engine=self._engine.name,
            schema=schema_blob,
            question=question,
            max_rows=max_rows,
        )

        response = await self._pipeline.run(prompt=prompt, temperature=0.0)
        raw_sql = _strip_sql_fences(response.content).strip()

        try:
            clean_sql = ensure_read_only(raw_sql)
        except SQLSafetyError as exc:
            raise SQLAgentError(
                f"unsafe SQL from model: {exc}", sql=raw_sql
            ) from exc

        # Execute.  Wrap in the shared lock so concurrent callers don't
        # race on the cursor state of stdlib sqlite3.
        try:
            async with self._exec_lock:
                columns, rows, truncated = await asyncio.to_thread(
                    self._engine.execute, clean_sql, max_rows=max_rows
                )
        except Exception as exc:  # noqa: BLE001
            raise SQLAgentError(
                f"engine error: {exc}", sql=clean_sql
            ) from exc

        latency_ms = int((time.time() - start) * 1000)
        _log.info(
            "sql.query",
            question=question[:120],
            rows=len(rows),
            truncated=truncated,
            latency_ms=latency_ms,
        )
        return SQLResult(
            question=question,
            sql=clean_sql,
            columns=columns,
            rows=rows,
            row_count=len(rows),
            truncated=truncated,
            latency_ms=latency_ms,
            tokens_in=response.usage.tokens_in,
            tokens_out=response.usage.tokens_out,
            cost_usd=response.cost_usd,
        )

    def close(self) -> None:
        self._engine.close()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _render_schema(self, tables: list[str]) -> str:
        """LLM-facing schema summary: tables + columns + sample rows."""
        parts: list[str] = []
        for t in tables:
            try:
                schema = self.describe_table(t)
            except SQLAgentError:
                continue
            cols = ", ".join(f"{c[0]}:{c[1]}" for c in schema.columns)
            samples: list[str] = []
            for row in schema.sample_rows[: self._sample_rows]:
                samples.append(" | ".join(_safe_str(v) for v in row))
            block = f'Table "{t}"\n  columns: {cols}'
            if samples:
                block += "\n  sample rows:\n    " + "\n    ".join(samples)
            parts.append(block)
        return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _detect_kind(path: str) -> str:
    ext = Path(path).suffix.lower()
    return {
        ".db": "sqlite",
        ".sqlite": "sqlite",
        ".sqlite3": "sqlite",
        ".csv": "csv",
        ".tsv": "tsv",
        ".parquet": "parquet",
        ".pq": "parquet",
        ".json": "json",
        ".ndjson": "json",
        ".jsonl": "json",
    }.get(ext, "csv")


def _strip_sql_fences(text: str) -> str:
    """Model sometimes wraps SQL in ```sql``` fences despite the prompt."""
    m = _SQL_FENCE_RE.search(text)
    if m:
        return m.group(1).strip()
    return text.strip()


def _quote_qualified(table: str) -> str:
    if "." not in table:
        return f'"{table}"'
    a, b = table.split(".", 1)
    return f'"{a}"."{b}"'


def _safe_str(value: Any) -> str:
    if value is None:
        return "NULL"
    s = str(value)
    if len(s) > 60:
        return s[:57] + "..."
    return s.replace("\n", " ").replace("\r", " ")
