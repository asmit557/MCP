"""TracesDB migration + connection lifecycle."""

from __future__ import annotations

from typing import Any

import pytest

from nexus.observability.traces_db import _CURRENT_SCHEMA_VERSION


class TestConnect:
    async def test_connect_sets_schema_version(self, traces_db: Any) -> None:
        async with traces_db.conn.execute(
            "SELECT value FROM _meta WHERE key = 'schema_version'"
        ) as cur:
            row = await cur.fetchone()
        assert row is not None
        assert row["value"] == _CURRENT_SCHEMA_VERSION

    async def test_all_core_tables_present(self, traces_db: Any) -> None:
        async with traces_db.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ) as cur:
            names = {r["name"] for r in await cur.fetchall()}

        required = {
            "traces", "backend_calls",                     # M1
            "cache_exact", "cache_semantic",               # M2
            "memory_items", "sessions", "session_messages",  # M3
            "rag_collections", "rag_documents", "rag_chunks",
            "scheduled_jobs",                               # M3
            "kg_entities", "kg_relations",                  # M4
            "personas", "persona_versions",                 # M5
            "firewall_rules", "firewall_events",            # M5
        }
        missing = required - names
        assert not missing, f"missing tables: {sorted(missing)}"

    async def test_write_lock_serialises_writes(self, traces_db: Any) -> None:
        # Exercise the write path to make sure the write_lock context works.
        async with traces_db.write_lock:
            await traces_db.conn.execute(
                "INSERT INTO _meta(key, value, updated_at) VALUES (?, ?, ?)",
                ("smoke", "test-value", "2026-07-21T00:00:00Z"),
            )
            await traces_db.conn.commit()
        async with traces_db.conn.execute(
            "SELECT value FROM _meta WHERE key = 'smoke'"
        ) as cur:
            row = await cur.fetchone()
        assert row["value"] == "test-value"
