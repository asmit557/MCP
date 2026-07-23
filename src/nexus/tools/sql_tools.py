"""SQL-over-local-data MCP tools (F35).

Register SQLite / CSV / Parquet / JSON sources, inspect schemas, ask
natural-language questions that get translated to safe read-only SQL.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from nexus.agents.sql import SQLAgentError
from nexus.observability import trace

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from nexus.server import NexusApp


def register(mcp: "FastMCP", app: "NexusApp") -> None:
    """Register SQL tools."""

    @mcp.tool()
    async def sql_register_source(
        alias: str,
        path: str,
        kind: str | None = None,
    ) -> dict[str, Any]:
        """Attach a local data source under ``alias``.

        ``kind`` auto-detected from extension when omitted:
        ``.db``/``.sqlite`` → sqlite, ``.csv`` → csv, ``.parquet`` → parquet,
        ``.jsonl`` → json.  Aliases must match ``^[A-Za-z_]\\w*$``.
        """
        async with trace(
            "sql_register_source", {"alias": alias, "path": path, "kind": kind}
        ) as tr:
            if app.sql is None:
                out: dict[str, Any] = {"error": "sql agent disabled"}
                tr.output = out
                return out
            try:
                info = app.sql.register_source(alias, path, kind=kind)
            except SQLAgentError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = {"alias": info.alias, "path": info.path, "kind": info.kind}
            tr.output = out
            return out

    @mcp.tool()
    async def sql_list_sources() -> dict[str, Any]:
        """Enumerate registered sources."""
        async with trace("sql_list_sources", {}) as tr:
            if app.sql is None:
                out: dict[str, Any] = {"error": "sql agent disabled"}
                tr.output = out
                return out
            sources = app.sql.list_sources()
            out = {
                "sources": [
                    {"alias": s.alias, "path": s.path, "kind": s.kind}
                    for s in sources
                ]
            }
            tr.output = out
            return out

    @mcp.tool()
    async def sql_list_tables() -> dict[str, Any]:
        """Enumerate every table available across all registered sources."""
        async with trace("sql_list_tables", {}) as tr:
            if app.sql is None:
                out: dict[str, Any] = {"error": "sql agent disabled"}
                tr.output = out
                return out
            out = {"tables": app.sql.list_tables()}
            tr.output = out
            return out

    @mcp.tool()
    async def sql_describe_table(table: str) -> dict[str, Any]:
        """Return columns + types + up to 3 sample rows for ``table``.

        Use ``alias.table`` for tables from attached SQLite databases.
        """
        async with trace("sql_describe_table", {"table": table}) as tr:
            if app.sql is None:
                out: dict[str, Any] = {"error": "sql agent disabled"}
                tr.output = out
                return out
            try:
                schema = app.sql.describe_table(table)
            except SQLAgentError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = {
                "name": schema.name,
                "columns": [
                    {"name": c[0], "type": c[1]} for c in schema.columns
                ],
                "sample_rows": schema.sample_rows,
            }
            tr.output = out
            return out

    @mcp.tool()
    async def sql_ask(
        question: str,
        tables: list[str] | None = None,
        max_rows: int = 100,
    ) -> dict[str, Any]:
        """Translate ``question`` into SQL and execute it.

        The generated SQL is validated as SELECT/WITH only — writes,
        DDL, PRAGMA, ATTACH, and stacked queries are rejected before
        the query hits the engine.  The offending SQL is surfaced on
        the ``error`` field when a safety check trips.
        """
        async with trace(
            "sql_ask", {"question": question[:120], "max_rows": max_rows}
        ) as tr:
            if app.sql is None:
                out: dict[str, Any] = {"error": "sql agent disabled"}
                tr.output = out
                return out
            try:
                result = await app.sql.ask(
                    question, tables=tables, max_rows=max_rows
                )
            except SQLAgentError as exc:
                out = {"error": str(exc), "sql": getattr(exc, "sql", None)}
                tr.output = out
                return out
            out = {
                "question": result.question,
                "sql": result.sql,
                "columns": result.columns,
                "rows": result.rows,
                "row_count": result.row_count,
                "truncated": result.truncated,
                "latency_ms": result.latency_ms,
                "tokens_in": result.tokens_in,
                "tokens_out": result.tokens_out,
                "cost_usd": str(result.cost_usd),
            }
            tr.output = out
            return out
