"""SQL-over-local-data agent (F35).

Public surface:

* :class:`SQLAgent` — register local sources (SQLite files, CSVs,
  Parquet, JSON), inspect schemas, ask natural-language questions that
  get translated into SQL and executed.
* :class:`SQLResult` — one query result: SQL text, columns, rows,
  truncation flag, LLM usage.
* :class:`SQLAgentError` — raised on registration / query / safety
  failures.
* Engine implementations: :class:`DuckDBEngine` (default when installed)
  and :class:`SqliteEngine` (stdlib-only fallback).

Safety: every query is parsed and rejected unless it starts with
``SELECT`` or ``WITH`` and contains no writes/DDL/PRAGMA/ATTACH.
"""

from __future__ import annotations

from nexus.agents.sql.agent import (
    SourceInfo,
    SQLAgent,
    SQLAgentError,
    SQLResult,
    TableSchema,
)
from nexus.agents.sql.engine import (
    DuckDBEngine,
    SQLEngine,
    SqliteEngine,
    build_default_engine,
)
from nexus.agents.sql.safety import (
    SQLSafetyError,
    ensure_read_only,
)

__all__ = [
    "DuckDBEngine",
    "SourceInfo",
    "SQLAgent",
    "SQLAgentError",
    "SQLEngine",
    "SQLResult",
    "SQLSafetyError",
    "SqliteEngine",
    "TableSchema",
    "build_default_engine",
    "ensure_read_only",
]
