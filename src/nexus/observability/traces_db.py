"""Async SQLite backbone for observability + persistence.

This module owns:

* **The schema** — every table Nexus will ever persist to.  We create them
  all upfront (idempotently) rather than migrating incrementally, because
  empty tables cost nothing and additive migrations later are much easier
  than getting migration tooling right today.
* **Connection lifecycle** — one long-lived async connection per process,
  WAL-mode for concurrent reads while writes proceed.
* **CRUD helpers** — ``persist_trace``, ``get_trace``, ``list_traces``,
  ``stats``.

Concurrency notes
-----------------
SQLite in WAL mode allows exactly one writer at a time but any number of
concurrent readers.  We serialise writes with an :class:`asyncio.Lock` so
callers never hit ``SQLITE_BUSY``.  Reads run without the lock — WAL
guarantees they see a consistent snapshot.

We also bump ``busy_timeout`` to 5 s as a safety net for concurrent processes
(e.g. dashboard + MCP server running against the same DB).
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import aiosqlite
import structlog

from nexus.observability.tracing import (
    BackendCall,
    CacheLookupResult,
    GuardrailResult,
    Trace,
)
from nexus.utils.hashing import _json_default

_log = structlog.get_logger(__name__)

# Rows serialised as JSON that exceed this size are logged and replaced with
# a stub.  Protects the DB from megabyte-scale tool payloads (huge bulk jobs
# with 10k items, etc.).  Full payload lives in the tool's own output path.
_MAX_JSON_BYTES: int = 1_000_000


# =============================================================================
# Schema DDL — one big idempotent script
# =============================================================================
#
# Ordering matters where FKs are declared.  We create parent tables first so
# CREATE TABLE ... REFERENCES parent(id) doesn't error on missing referent.
# All timestamps are stored as ISO-8601 TEXT (SQLite's canonical form).
# All monetary amounts are stored as REAL — SQLite has no Decimal type;
# accuracy at USD-micro level is preserved in Python via Decimal at
# read/write.

_SCHEMA_DDL: str = """
-- ============================================================================
-- meta: schema version + freeform key/value config
-- ============================================================================
CREATE TABLE IF NOT EXISTS _meta (
    key         TEXT PRIMARY KEY,
    value       TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);

-- ============================================================================
-- Traces (F10 observability core)
-- ============================================================================
CREATE TABLE IF NOT EXISTS traces (
    trace_id            TEXT PRIMARY KEY,
    parent_trace_id     TEXT,
    tool                TEXT NOT NULL,
    started_at          TEXT NOT NULL,
    ended_at            TEXT,
    status              TEXT NOT NULL,
    input_json          TEXT NOT NULL,
    output_json         TEXT,
    error               TEXT,
    cache_lookup_json   TEXT,
    route_decision_json TEXT,
    total_tokens_in     INTEGER DEFAULT 0,
    total_tokens_out    INTEGER DEFAULT 0,
    total_cost_usd      REAL    DEFAULT 0,
    total_latency_ms    INTEGER,
    user_feedback       TEXT,
    tags_json           TEXT,
    FOREIGN KEY (parent_trace_id) REFERENCES traces(trace_id)
);
CREATE INDEX IF NOT EXISTS idx_traces_started  ON traces(started_at DESC);
CREATE INDEX IF NOT EXISTS idx_traces_tool     ON traces(tool);
CREATE INDEX IF NOT EXISTS idx_traces_status   ON traces(status);
CREATE INDEX IF NOT EXISTS idx_traces_parent   ON traces(parent_trace_id);

-- ============================================================================
-- Backend calls — per-trace detail (1 trace → N backend_calls)
-- ============================================================================
CREATE TABLE IF NOT EXISTS backend_calls (
    call_id            TEXT PRIMARY KEY,
    trace_id           TEXT NOT NULL,
    backend            TEXT NOT NULL,
    model              TEXT NOT NULL,
    started_at         TEXT NOT NULL,
    ended_at           TEXT,
    latency_ms         INTEGER,
    tokens_in          INTEGER DEFAULT 0,
    tokens_out         INTEGER DEFAULT 0,
    cost_usd           REAL    DEFAULT 0,
    cached             INTEGER DEFAULT 0,
    status             TEXT NOT NULL,
    error              TEXT,
    request_summary    TEXT,
    response_summary   TEXT,
    FOREIGN KEY (trace_id) REFERENCES traces(trace_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_backend_calls_trace   ON backend_calls(trace_id);
CREATE INDEX IF NOT EXISTS idx_backend_calls_model   ON backend_calls(model);
CREATE INDEX IF NOT EXISTS idx_backend_calls_started ON backend_calls(started_at DESC);

-- ============================================================================
-- Guardrail results
-- ============================================================================
CREATE TABLE IF NOT EXISTS guardrail_results (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    trace_id          TEXT NOT NULL,
    guardrail_name    TEXT NOT NULL,
    stage             TEXT NOT NULL,
    passed            INTEGER NOT NULL,
    action            TEXT NOT NULL,
    findings_json     TEXT,
    reason            TEXT,
    modified_content  TEXT,
    FOREIGN KEY (trace_id) REFERENCES traces(trace_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_guardrails_trace ON guardrail_results(trace_id);
CREATE INDEX IF NOT EXISTS idx_guardrails_name  ON guardrail_results(guardrail_name);

-- ============================================================================
-- Cache — exact-match layer (F4 primary)
-- ============================================================================
CREATE TABLE IF NOT EXISTS cache_exact (
    hash          TEXT PRIMARY KEY,
    prompt        TEXT NOT NULL,
    system        TEXT,
    model         TEXT NOT NULL,
    response      TEXT NOT NULL,
    tokens_in     INTEGER,
    tokens_out    INTEGER,
    created_at    TEXT NOT NULL,
    expires_at    TEXT,
    hit_count     INTEGER DEFAULT 0,
    last_hit_at   TEXT
);
CREATE INDEX IF NOT EXISTS idx_cache_exact_expires ON cache_exact(expires_at);
CREATE INDEX IF NOT EXISTS idx_cache_exact_model   ON cache_exact(model);

-- ============================================================================
-- Cache — semantic layer pointers (F4 second layer, embeddings live in LanceDB)
-- ============================================================================
CREATE TABLE IF NOT EXISTS cache_semantic (
    cache_id             TEXT PRIMARY KEY,
    prompt               TEXT NOT NULL,
    response             TEXT NOT NULL,
    model                TEXT NOT NULL,
    similarity_threshold REAL NOT NULL,
    created_at           TEXT NOT NULL,
    expires_at           TEXT,
    hit_count            INTEGER DEFAULT 0,
    vector               BLOB
);
CREATE INDEX IF NOT EXISTS idx_cache_semantic_model ON cache_semantic(model);

-- ============================================================================
-- Long-term memory (F7)
-- ============================================================================
CREATE TABLE IF NOT EXISTS memory_items (
    id                TEXT PRIMARY KEY,
    kind              TEXT NOT NULL,
    content           TEXT NOT NULL,
    importance        REAL DEFAULT 0.5,
    created_at        TEXT NOT NULL,
    last_accessed_at  TEXT NOT NULL,
    access_count      INTEGER DEFAULT 0,
    source_trace_id   TEXT,
    tags_json         TEXT,
    ttl_days          INTEGER,
    embedded          INTEGER DEFAULT 0,
    vector            BLOB,
    embedding_model   TEXT
);
CREATE INDEX IF NOT EXISTS idx_memory_kind        ON memory_items(kind);
CREATE INDEX IF NOT EXISTS idx_memory_importance  ON memory_items(importance DESC);
CREATE INDEX IF NOT EXISTS idx_memory_last_access ON memory_items(last_accessed_at DESC);

-- ============================================================================
-- Sessions (F18)
-- ============================================================================
CREATE TABLE IF NOT EXISTS sessions (
    session_id     TEXT PRIMARY KEY,
    name           TEXT UNIQUE NOT NULL,
    backend        TEXT NOT NULL,
    model          TEXT NOT NULL,
    system         TEXT,
    created_at     TEXT NOT NULL,
    last_used_at   TEXT NOT NULL,
    metadata_json  TEXT
);

CREATE TABLE IF NOT EXISTS session_messages (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id        TEXT NOT NULL,
    role              TEXT NOT NULL,
    content           TEXT NOT NULL,
    tool_calls_json   TEXT,
    created_at        TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_session_msgs ON session_messages(session_id, id);

-- ============================================================================
-- Jobs (F8 bulk, F14 finetune, RAG index, etc.)
-- ============================================================================
CREATE TABLE IF NOT EXISTS jobs (
    job_id            TEXT PRIMARY KEY,
    kind              TEXT NOT NULL,
    status            TEXT NOT NULL,
    created_at        TEXT NOT NULL,
    started_at        TEXT,
    completed_at      TEXT,
    total_items       INTEGER,
    processed_items   INTEGER DEFAULT 0,
    failed_items      INTEGER DEFAULT 0,
    input_ref         TEXT,
    output_ref        TEXT,
    checkpoint_json   TEXT,
    error_log_json    TEXT,
    metadata_json     TEXT
);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);
CREATE INDEX IF NOT EXISTS idx_jobs_kind   ON jobs(kind);

CREATE TABLE IF NOT EXISTS job_items (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id        TEXT NOT NULL,
    item_index    INTEGER NOT NULL,
    input_json    TEXT NOT NULL,
    output_json   TEXT,
    status        TEXT NOT NULL,
    error         TEXT,
    retries       INTEGER DEFAULT 0,
    FOREIGN KEY (job_id) REFERENCES jobs(job_id) ON DELETE CASCADE,
    UNIQUE (job_id, item_index)
);
CREATE INDEX IF NOT EXISTS idx_job_items_status ON job_items(job_id, status);

-- ============================================================================
-- Router state (F52 bandit, F2 exemplars)
-- ============================================================================
CREATE TABLE IF NOT EXISTS router_bandit (
    task_type      TEXT NOT NULL,
    model          TEXT NOT NULL,
    reward_sum     REAL DEFAULT 0,
    trial_count    INTEGER DEFAULT 0,
    last_updated   TEXT,
    PRIMARY KEY (task_type, model)
);

CREATE TABLE IF NOT EXISTS router_exemplars (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    task_type    TEXT NOT NULL,
    example_text TEXT NOT NULL,
    added_at     TEXT NOT NULL,
    active       INTEGER DEFAULT 1,
    vector       BLOB,
    embedding_model TEXT
);
CREATE INDEX IF NOT EXISTS idx_exemplars_task ON router_exemplars(task_type, active);

-- ============================================================================
-- Scheduled tasks (F32)
-- ============================================================================
CREATE TABLE IF NOT EXISTS scheduled_tasks (
    id                       TEXT PRIMARY KEY,
    name                     TEXT UNIQUE NOT NULL,
    cron                     TEXT NOT NULL,
    task_definition_json     TEXT NOT NULL,
    active                   INTEGER DEFAULT 1,
    last_run_at              TEXT,
    next_run_at              TEXT,
    created_at               TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS scheduled_runs (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id      TEXT NOT NULL,
    started_at   TEXT NOT NULL,
    ended_at     TEXT,
    status       TEXT NOT NULL,
    result_json  TEXT,
    error        TEXT,
    FOREIGN KEY (task_id) REFERENCES scheduled_tasks(id)
);
CREATE INDEX IF NOT EXISTS idx_sched_runs_task ON scheduled_runs(task_id, started_at DESC);

-- ============================================================================
-- Data stream subscriptions (F36)
-- ============================================================================
CREATE TABLE IF NOT EXISTS subscriptions (
    id               TEXT PRIMARY KEY,
    source_type      TEXT NOT NULL,
    config_json      TEXT NOT NULL,
    filter_expr      TEXT,
    active           INTEGER DEFAULT 1,
    created_at       TEXT NOT NULL,
    last_polled_at   TEXT
);

CREATE TABLE IF NOT EXISTS stream_items (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    subscription_id   TEXT NOT NULL,
    external_id       TEXT,
    content_json      TEXT NOT NULL,
    fetched_at        TEXT NOT NULL,
    delivered         INTEGER DEFAULT 0,
    FOREIGN KEY (subscription_id) REFERENCES subscriptions(id) ON DELETE CASCADE,
    UNIQUE (subscription_id, external_id)
);
CREATE INDEX IF NOT EXISTS idx_stream_items_sub ON stream_items(subscription_id, fetched_at DESC);

-- ============================================================================
-- Guardrail configuration (mutable at runtime; ships defaults from YAML)
-- ============================================================================
CREATE TABLE IF NOT EXISTS guardrail_configs (
    name         TEXT PRIMARY KEY,
    config_json  TEXT NOT NULL,
    enabled      INTEGER DEFAULT 1,
    updated_at   TEXT NOT NULL
);

-- ============================================================================
-- Evals (F51)
-- ============================================================================
CREATE TABLE IF NOT EXISTS evals (
    name                  TEXT PRIMARY KEY,
    dataset_ref           TEXT NOT NULL,
    metric_config_json    TEXT NOT NULL,
    trigger_config_json   TEXT,
    created_at            TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS eval_runs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    eval_name   TEXT NOT NULL,
    started_at  TEXT NOT NULL,
    ended_at    TEXT,
    score       REAL,
    detail_json TEXT,
    FOREIGN KEY (eval_name) REFERENCES evals(name)
);
CREATE INDEX IF NOT EXISTS idx_eval_runs_eval ON eval_runs(eval_name, started_at DESC);

-- ============================================================================
-- A/B tests (F43)
-- ============================================================================
CREATE TABLE IF NOT EXISTS ab_tests (
    name           TEXT PRIMARY KEY,
    prompt_a       TEXT NOT NULL,
    prompt_b       TEXT NOT NULL,
    traffic_split  REAL DEFAULT 0.5,
    metric         TEXT NOT NULL,
    sample_target  INTEGER,
    status         TEXT NOT NULL,
    winner         TEXT,
    created_at     TEXT NOT NULL,
    concluded_at   TEXT
);

-- ============================================================================
-- Prompt templates (F42)
-- ============================================================================
CREATE TABLE IF NOT EXISTS templates (
    name           TEXT PRIMARY KEY,
    category       TEXT,
    template_text  TEXT NOT NULL,
    variables_json TEXT,
    metadata_json  TEXT,
    created_at     TEXT NOT NULL,
    updated_at     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_templates_category ON templates(category);

-- ============================================================================
-- RAG (F6) — collections, documents, chunks
-- ============================================================================
CREATE TABLE IF NOT EXISTS rag_collections (
    name             TEXT PRIMARY KEY,
    description      TEXT,
    embedding_model  TEXT,
    chunker          TEXT DEFAULT 'hierarchical',
    created_at       TEXT NOT NULL,
    updated_at       TEXT NOT NULL,
    metadata_json    TEXT
);

CREATE TABLE IF NOT EXISTS rag_documents (
    id             TEXT PRIMARY KEY,
    collection     TEXT NOT NULL,
    source         TEXT NOT NULL,
    kind           TEXT DEFAULT 'text',
    title          TEXT,
    content_hash   TEXT NOT NULL,
    metadata_json  TEXT,
    indexed_at     TEXT NOT NULL,
    FOREIGN KEY (collection) REFERENCES rag_collections(name) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_rag_documents_collection ON rag_documents(collection);
CREATE INDEX IF NOT EXISTS idx_rag_documents_hash       ON rag_documents(content_hash);

CREATE TABLE IF NOT EXISTS rag_chunks (
    id             TEXT PRIMARY KEY,
    doc_id         TEXT NOT NULL,
    collection     TEXT NOT NULL,
    content        TEXT NOT NULL,
    position       INTEGER,
    metadata_json  TEXT,
    vector         BLOB,
    tokens_json    TEXT,
    FOREIGN KEY (doc_id) REFERENCES rag_documents(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_rag_chunks_collection ON rag_chunks(collection);
CREATE INDEX IF NOT EXISTS idx_rag_chunks_doc        ON rag_chunks(doc_id);

-- ============================================================================
-- Privacy budget accounting (F54)
-- ============================================================================
CREATE TABLE IF NOT EXISTS privacy_budget_log (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    trace_id          TEXT NOT NULL,
    bytes_to_cloud    INTEGER NOT NULL,
    backend           TEXT NOT NULL,
    at                TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_privacy_at ON privacy_budget_log(at);

-- ============================================================================
-- Scheduled jobs (F32)
-- ============================================================================
CREATE TABLE IF NOT EXISTS scheduled_jobs (
    id            TEXT PRIMARY KEY,
    name          TEXT NOT NULL,
    kind          TEXT NOT NULL,
    payload_json  TEXT NOT NULL,
    run_at        TEXT,
    cron_expr     TEXT,
    status        TEXT NOT NULL DEFAULT 'scheduled',
    created_at    TEXT NOT NULL,
    next_run_at   TEXT,
    last_run_at   TEXT,
    last_error    TEXT,
    run_count     INTEGER NOT NULL DEFAULT 0,
    metadata_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_sched_status  ON scheduled_jobs(status);
CREATE INDEX IF NOT EXISTS idx_sched_next_at ON scheduled_jobs(next_run_at);

-- ============================================================================
-- Knowledge graph (F19-F22)
-- ============================================================================
CREATE TABLE IF NOT EXISTS kg_entities (
    id             TEXT PRIMARY KEY,
    name           TEXT NOT NULL,
    normalized     TEXT NOT NULL,
    kind           TEXT DEFAULT 'entity',
    description    TEXT,
    aliases_json   TEXT,
    created_at     TEXT NOT NULL,
    updated_at     TEXT NOT NULL,
    source         TEXT,
    metadata_json  TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_kg_entities_normalized ON kg_entities(normalized);
CREATE INDEX IF NOT EXISTS idx_kg_entities_kind ON kg_entities(kind);

CREATE TABLE IF NOT EXISTS kg_relations (
    id             TEXT PRIMARY KEY,
    subject_id     TEXT NOT NULL,
    predicate      TEXT NOT NULL,
    object_id      TEXT NOT NULL,
    weight         REAL DEFAULT 1.0,
    source         TEXT,
    created_at     TEXT NOT NULL,
    metadata_json  TEXT,
    FOREIGN KEY (subject_id) REFERENCES kg_entities(id) ON DELETE CASCADE,
    FOREIGN KEY (object_id)  REFERENCES kg_entities(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_kg_relations_subject ON kg_relations(subject_id);
CREATE INDEX IF NOT EXISTS idx_kg_relations_object  ON kg_relations(object_id);
CREATE INDEX IF NOT EXISTS idx_kg_relations_pred    ON kg_relations(predicate);
CREATE UNIQUE INDEX IF NOT EXISTS idx_kg_relations_triple
    ON kg_relations(subject_id, predicate, object_id);

-- ============================================================================
-- Personas (M5) — versioned prompt-persona library
-- ============================================================================
CREATE TABLE IF NOT EXISTS personas (
    id               TEXT PRIMARY KEY,
    name             TEXT NOT NULL UNIQUE,
    description      TEXT,
    author           TEXT,
    current_version  INTEGER NOT NULL DEFAULT 1,
    created_at       TEXT NOT NULL,
    updated_at       TEXT NOT NULL,
    tags_json        TEXT,
    metadata_json    TEXT
);
CREATE INDEX IF NOT EXISTS idx_personas_updated ON personas(updated_at DESC);

CREATE TABLE IF NOT EXISTS persona_versions (
    id               TEXT PRIMARY KEY,
    persona_id       TEXT NOT NULL,
    version          INTEGER NOT NULL,
    system_prompt    TEXT NOT NULL,
    temperature      REAL,
    model_hint       TEXT,
    examples_json    TEXT,
    change_note      TEXT,
    created_at       TEXT NOT NULL,
    FOREIGN KEY (persona_id) REFERENCES personas(id) ON DELETE CASCADE
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_persona_versions_pair
    ON persona_versions(persona_id, version);

-- ============================================================================
-- Firewall (M5) — rule engine + event log for outbound content control
-- ============================================================================
CREATE TABLE IF NOT EXISTS firewall_rules (
    id             TEXT PRIMARY KEY,
    name           TEXT NOT NULL UNIQUE,
    kind           TEXT NOT NULL,
    action         TEXT NOT NULL,
    pattern        TEXT NOT NULL,
    scope          TEXT,
    window_s       INTEGER,
    max_count      INTEGER,
    priority       INTEGER DEFAULT 100,
    enabled        INTEGER NOT NULL DEFAULT 1,
    description    TEXT,
    created_at     TEXT NOT NULL,
    updated_at     TEXT NOT NULL,
    metadata_json  TEXT
);
CREATE INDEX IF NOT EXISTS idx_firewall_rules_kind    ON firewall_rules(kind);
CREATE INDEX IF NOT EXISTS idx_firewall_rules_enabled ON firewall_rules(enabled);

CREATE TABLE IF NOT EXISTS firewall_events (
    id             TEXT PRIMARY KEY,
    at             TEXT NOT NULL,
    check_kind     TEXT NOT NULL,
    subject        TEXT NOT NULL,
    action         TEXT NOT NULL,
    matched_rule   TEXT,
    reason         TEXT,
    metadata_json  TEXT
);
CREATE INDEX IF NOT EXISTS idx_firewall_events_at     ON firewall_events(at DESC);
CREATE INDEX IF NOT EXISTS idx_firewall_events_action ON firewall_events(action);

-- ============================================================================
-- Phase 1 — Project workspaces (personal-productivity growth surface)
-- ============================================================================
CREATE TABLE IF NOT EXISTS workspaces (
    id                TEXT PRIMARY KEY,
    name              TEXT NOT NULL UNIQUE,
    root_path         TEXT NOT NULL,
    collection_name   TEXT NOT NULL,
    watch             INTEGER NOT NULL DEFAULT 1,
    added_at          TEXT NOT NULL,
    last_indexed_at   TEXT,
    file_count        INTEGER NOT NULL DEFAULT 0,
    metadata_json     TEXT
);
CREATE INDEX IF NOT EXISTS idx_workspaces_added ON workspaces(added_at DESC);

-- ============================================================================
-- Phase 1 — Personal knowledge inbox (URLs, PDFs, snippets, screenshots)
-- ============================================================================
CREATE TABLE IF NOT EXISTS inbox_items (
    id             TEXT PRIMARY KEY,
    kind           TEXT NOT NULL,          -- url | text | pdf | image | clipboard | screenshot
    source         TEXT,                    -- URL, file path, or "clipboard"
    title          TEXT,
    content_hash   TEXT NOT NULL,
    chunk_ids_json TEXT,                    -- RAG chunk ids for retrieval linking
    added_at       TEXT NOT NULL,
    metadata_json  TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_inbox_items_hash ON inbox_items(content_hash);
CREATE INDEX IF NOT EXISTS idx_inbox_items_added ON inbox_items(added_at DESC);
CREATE INDEX IF NOT EXISTS idx_inbox_items_kind  ON inbox_items(kind);

-- ============================================================================
-- Phase 1 — Chat log indexer state (Claude Desktop cross-conversation recall)
-- ============================================================================
CREATE TABLE IF NOT EXISTS chat_index_state (
    id              TEXT PRIMARY KEY,       -- source conversation id
    source          TEXT NOT NULL,          -- e.g. "claude_desktop"
    last_seen_hash  TEXT,                    -- newest message hash we've indexed
    message_count   INTEGER NOT NULL DEFAULT 0,
    first_indexed   TEXT NOT NULL,
    last_indexed    TEXT NOT NULL,
    metadata_json   TEXT
);
CREATE INDEX IF NOT EXISTS idx_chat_index_source ON chat_index_state(source);

-- ============================================================================
-- Phase 2 — Local secrets vault (encrypted-at-rest metadata table)
--
-- Actual secret bytes live in the OS keyring OR under ``vault.file`` when the
-- keyring backend is unavailable.  This table only stores names + metadata so
-- ``vault_list`` can enumerate without touching the keyring.
-- ============================================================================
CREATE TABLE IF NOT EXISTS secrets (
    name           TEXT PRIMARY KEY,
    backend        TEXT NOT NULL,           -- keyring | file
    created_at     TEXT NOT NULL,
    updated_at     TEXT NOT NULL,
    last_used_at   TEXT,
    metadata_json  TEXT
);

-- ============================================================================
-- Phase 4 — Unified cost ledger (external provider usage imports)
-- ============================================================================
CREATE TABLE IF NOT EXISTS external_usage (
    id              TEXT PRIMARY KEY,
    source          TEXT NOT NULL,          -- anthropic | openai | claude_pro_csv
    period_start    TEXT NOT NULL,
    period_end      TEXT NOT NULL,
    tokens_in       INTEGER NOT NULL DEFAULT 0,
    tokens_out      INTEGER NOT NULL DEFAULT 0,
    cost_usd        REAL    NOT NULL DEFAULT 0.0,
    model           TEXT,
    imported_at     TEXT NOT NULL,
    unique_key      TEXT NOT NULL,          -- dedup key: source|model|period_start|period_end
    metadata_json   TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_external_usage_key ON external_usage(unique_key);
CREATE INDEX IF NOT EXISTS idx_external_usage_source_period
    ON external_usage(source, period_start);
"""

# Bump on breaking schema changes; add ALTER TABLE migration steps in
# ``_run_migrations`` for every prior version that needs to upgrade.
_CURRENT_SCHEMA_VERSION: str = "14"


async def _run_migrations(conn: "aiosqlite.Connection", current: str) -> None:
    """Upgrade an existing DB from ``current`` to ``_CURRENT_SCHEMA_VERSION``.

    Each migration is idempotent — a re-run should be a no-op.  We use PRAGMA
    ``table_info`` to detect whether a column already exists before adding it,
    because SQLite has no ``ADD COLUMN IF NOT EXISTS`` clause.
    """
    try:
        current_int = int(current)
    except ValueError:
        current_int = 1

    # --- v1 → v2: add vector BLOBs for semantic router + semantic cache ---
    if current_int < 2:
        for table, columns in (
            ("router_exemplars", (("vector", "BLOB"), ("embedding_model", "TEXT"))),
            ("cache_semantic", (("vector", "BLOB"),)),
        ):
            existing: set[str] = set()
            async with conn.execute(f"PRAGMA table_info({table})") as cur:
                async for row in cur:
                    # row order: cid, name, type, notnull, dflt_value, pk
                    existing.add(row["name"])
            for col_name, col_type in columns:
                if col_name in existing:
                    continue
                await conn.execute(
                    f"ALTER TABLE {table} ADD COLUMN {col_name} {col_type}"
                )
        _log.info("db.migrated", from_version=current, to_version="2")

    # --- v2 → v3: add vector BLOB + embedding_model to memory_items ---
    if current_int < 3:
        existing_mem: set[str] = set()
        async with conn.execute("PRAGMA table_info(memory_items)") as cur:
            async for row in cur:
                existing_mem.add(row["name"])
        for col_name, col_type in (("vector", "BLOB"), ("embedding_model", "TEXT")):
            if col_name in existing_mem:
                continue
            await conn.execute(
                f"ALTER TABLE memory_items ADD COLUMN {col_name} {col_type}"
            )
        _log.info("db.migrated", from_version=current, to_version="3")

    # --- v3 → v4: RAG tables (created idempotently by main DDL script) ---
    # The ``rag_collections`` / ``rag_documents`` / ``rag_chunks`` tables are
    # brand new — no ALTER work needed since the main ``_SCHEMA_DDL`` runs
    # every ``connect()`` and uses ``CREATE TABLE IF NOT EXISTS``.  We log
    # the version transition so the audit trail is clean.
    if current_int < 4:
        _log.info("db.migrated", from_version=current, to_version="4")

    # --- v4 → v5: HITL approvals + scheduled jobs.  New tables, no ALTER. ---
    if current_int < 5:
        _log.info("db.migrated", from_version=current, to_version="5")

    # --- v5 → v6: KG entities + relations.  New tables, no ALTER. ---
    if current_int < 6:
        _log.info("db.migrated", from_version=current, to_version="6")

    # --- v6 → v7: federation peers.  New table, no ALTER. ---
    if current_int < 7:
        _log.info("db.migrated", from_version=current, to_version="7")

    # --- v7 → v8: training jobs.  New table, no ALTER. ---
    if current_int < 8:
        _log.info("db.migrated", from_version=current, to_version="8")

    # --- v8 → v9: red team runs + results.  New tables, no ALTER. ---
    if current_int < 9:
        _log.info("db.migrated", from_version=current, to_version="9")

    # --- v9 → v10: personas + persona_versions.  New tables, no ALTER. ---
    if current_int < 10:
        _log.info("db.migrated", from_version=current, to_version="10")

    # --- v10 → v11: dream_sessions + dream_entries.  New tables. ---
    if current_int < 11:
        _log.info("db.migrated", from_version=current, to_version="11")

    # --- v11 → v12: marketplace_artifacts.  New table, no ALTER. ---
    if current_int < 12:
        _log.info("db.migrated", from_version=current, to_version="12")

    # --- v12 → v13: firewall_rules + firewall_events.  New tables. ---
    if current_int < 13:
        _log.info("db.migrated", from_version=current, to_version="13")

    # --- v13 → v14: personal-productivity tables.  New tables only, no ALTER.
    # Tables: workspaces, inbox_items, chat_index_state, secrets,
    # external_usage.  Created idempotently by the main DDL.
    if current_int < 14:
        _log.info("db.migrated", from_version=current, to_version="14")


# =============================================================================
# The DB class
# =============================================================================


class TracesDB:
    """One long-lived aiosqlite connection with a write lock.

    Not a connection *pool* — SQLite's single-writer semantics don't benefit
    from multiple write connections, and read concurrency in WAL mode
    doesn't require multiple connections either.  One shared connection is
    simpler and equally fast at our scale (thousands of writes/day).
    """

    def __init__(self, db_path: Path) -> None:
        self._path = db_path
        self._conn: aiosqlite.Connection | None = None
        self._write_lock = asyncio.Lock()
        self._connect_lock = asyncio.Lock()  # serialise connect attempts

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def connect(self) -> None:
        """Open the connection, apply PRAGMAs, run schema DDL.  Idempotent."""
        async with self._connect_lock:
            if self._conn is not None:
                return
            self._path.parent.mkdir(parents=True, exist_ok=True)
            conn = await aiosqlite.connect(str(self._path))
            conn.row_factory = aiosqlite.Row
            # PRAGMAs applied once per connection (some persist to file, some don't).
            await conn.executescript(
                """
                PRAGMA journal_mode  = WAL;
                PRAGMA synchronous   = NORMAL;
                PRAGMA foreign_keys  = ON;
                PRAGMA busy_timeout  = 5000;
                PRAGMA cache_size    = -32000;   -- 32 MB
                PRAGMA temp_store    = MEMORY;
                """
            )
            await conn.executescript(_SCHEMA_DDL)

            # Detect existing schema version so we can run any needed migrations.
            async with conn.execute(
                "SELECT value FROM _meta WHERE key = 'schema_version'"
            ) as cur:
                row = await cur.fetchone()
            current_version = row["value"] if row is not None else _CURRENT_SCHEMA_VERSION
            if current_version != _CURRENT_SCHEMA_VERSION:
                await _run_migrations(conn, current_version)

            # Record / update schema version.
            await conn.execute(
                "INSERT OR REPLACE INTO _meta(key, value, updated_at) VALUES (?, ?, ?)",
                ("schema_version", _CURRENT_SCHEMA_VERSION, _now_iso()),
            )
            await conn.commit()
            self._conn = conn
            _log.info("db.connected", path=str(self._path), schema_version=_CURRENT_SCHEMA_VERSION)

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    # ------------------------------------------------------------------
    # Write path
    # ------------------------------------------------------------------

    async def persist_trace(self, trace: Trace) -> None:
        """Write a completed trace + all child records in one transaction.

        Called from :class:`TraceScope.__aexit__`.  Serialised on the write
        lock so concurrent tool calls never race on the same rows.
        """
        conn = self._require_conn()
        async with self._write_lock:
            try:
                await conn.execute("BEGIN")
                await conn.execute(
                    """
                    INSERT OR REPLACE INTO traces (
                        trace_id, parent_trace_id, tool, started_at, ended_at,
                        status, input_json, output_json, error,
                        cache_lookup_json, route_decision_json,
                        total_tokens_in, total_tokens_out, total_cost_usd,
                        total_latency_ms, user_feedback, tags_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        trace.trace_id,
                        trace.parent_trace_id,
                        trace.tool,
                        _iso(trace.started_at),
                        _iso(trace.ended_at),
                        trace.status,
                        _safe_json(trace.input),
                        _safe_json(trace.output) if trace.output is not None else None,
                        trace.error,
                        _safe_json(trace.cache_lookup.model_dump())
                        if trace.cache_lookup
                        else None,
                        _safe_json(trace.route_decision) if trace.route_decision else None,
                        trace.total_tokens_in,
                        trace.total_tokens_out,
                        float(trace.total_cost_usd),
                        trace.total_latency_ms,
                        trace.user_feedback,
                        _safe_json(trace.tags),
                    ),
                )
                # Delete + re-insert child rows so re-persisting a trace
                # (which happens legitimately when a nested tool updates its
                # parent) doesn't leave stale duplicates.
                await conn.execute(
                    "DELETE FROM backend_calls WHERE trace_id = ?", (trace.trace_id,)
                )
                for call in trace.backend_calls:
                    await conn.execute(
                        """
                        INSERT INTO backend_calls (
                            call_id, trace_id, backend, model, started_at, ended_at,
                            latency_ms, tokens_in, tokens_out, cost_usd, cached,
                            status, error, request_summary, response_summary
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            call.call_id,
                            trace.trace_id,
                            call.backend,
                            call.model,
                            _iso(call.started_at),
                            _iso(call.ended_at),
                            call.latency_ms,
                            call.tokens_in,
                            call.tokens_out,
                            float(call.cost_usd),
                            1 if call.cached else 0,
                            call.status,
                            call.error,
                            _safe_json(call.request_summary),
                            _safe_json(call.response_summary),
                        ),
                    )
                await conn.execute(
                    "DELETE FROM guardrail_results WHERE trace_id = ?", (trace.trace_id,)
                )
                for gr in trace.guardrail_results:
                    await conn.execute(
                        """
                        INSERT INTO guardrail_results (
                            trace_id, guardrail_name, stage, passed, action,
                            findings_json, reason, modified_content
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            trace.trace_id,
                            gr.guardrail_name,
                            gr.stage,
                            1 if gr.passed else 0,
                            gr.action,
                            _safe_json(gr.findings),
                            gr.reason,
                            gr.modified_content,
                        ),
                    )
                await conn.commit()
            except Exception:
                await conn.rollback()
                raise

    # ------------------------------------------------------------------
    # Shared access for sibling subsystems (cache, memory, jobs)
    # ------------------------------------------------------------------
    # These are the low-level hooks other stores use to run SQL against the
    # same connection.  Not for tool authors — prefer the CRUD methods.

    @property
    def conn(self) -> aiosqlite.Connection:
        """Direct connection handle for sibling stores (cache, memory, jobs)."""
        return self._require_conn()

    @property
    def write_lock(self) -> asyncio.Lock:
        """Serialise writes across sibling stores.  Acquire before any INSERT/UPDATE/DELETE."""
        return self._write_lock

    # ------------------------------------------------------------------
    # Read path — enough for M1's dashboard + tools
    # ------------------------------------------------------------------

    async def get_trace(self, trace_id: str) -> Trace | None:
        """Fully reconstruct a trace including its child records."""
        conn = self._require_conn()
        async with conn.execute(
            "SELECT * FROM traces WHERE trace_id = ?", (trace_id,)
        ) as cur:
            row = await cur.fetchone()
        if row is None:
            return None

        async with conn.execute(
            "SELECT * FROM backend_calls WHERE trace_id = ? ORDER BY started_at",
            (trace_id,),
        ) as cur:
            call_rows = await cur.fetchall()
        async with conn.execute(
            "SELECT * FROM guardrail_results WHERE trace_id = ? ORDER BY id",
            (trace_id,),
        ) as cur:
            gr_rows = await cur.fetchall()

        return _row_to_trace(row, call_rows, gr_rows)

    async def list_traces(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        tool: str | None = None,
        status: str | None = None,
        since: datetime | None = None,
    ) -> list[Trace]:
        """Return recent traces, most-recent-first.

        Child records (backend_calls / guardrails) are *not* loaded — this
        endpoint is for list views.  Use :meth:`get_trace` for detail views.
        """
        conn = self._require_conn()
        where_clauses: list[str] = []
        params: list[Any] = []
        if tool:
            where_clauses.append("tool = ?")
            params.append(tool)
        if status:
            where_clauses.append("status = ?")
            params.append(status)
        if since:
            where_clauses.append("started_at >= ?")
            params.append(_iso(since))
        where_sql = f" WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
        sql = (
            f"SELECT * FROM traces{where_sql} "
            f"ORDER BY started_at DESC LIMIT ? OFFSET ?"
        )
        params.extend([limit, offset])
        async with conn.execute(sql, params) as cur:
            rows = await cur.fetchall()
        return [_row_to_trace(r, [], []) for r in rows]

    async def set_feedback(
        self,
        trace_id: str,
        rating: str,
    ) -> bool:
        """Attach ``rating`` (``"up"`` / ``"down"``) to an existing trace.

        Returns ``True`` if the trace existed and was updated, ``False``
        otherwise.  Used by the ``feedback`` MCP tool — feedback is the
        reward signal for the bandit router (M2) and shows up in the
        dashboard's per-model quality metrics.
        """
        if rating not in ("up", "down"):
            raise ValueError(f"rating must be 'up' or 'down', got {rating!r}")
        conn = self._require_conn()
        async with self._write_lock:
            cur = await conn.execute(
                "UPDATE traces SET user_feedback = ? WHERE trace_id = ?",
                (rating, trace_id),
            )
            await conn.commit()
            return (cur.rowcount or 0) > 0

    async def stats(self, since: datetime | None = None) -> dict[str, Any]:
        """Aggregate counts + cost + latency for the given window.

        Returns a plain dict — this is what the ``stats`` MCP tool and the
        dashboard's ``/`` route consume.
        """
        conn = self._require_conn()
        params: list[Any] = []
        where = ""
        if since:
            where = " WHERE started_at >= ?"
            params.append(_iso(since))
        async with conn.execute(
            f"""
            SELECT
                COUNT(*)                        AS total_traces,
                SUM(CASE WHEN status='success' THEN 1 ELSE 0 END)  AS successful,
                SUM(CASE WHEN status='error'   THEN 1 ELSE 0 END)  AS errored,
                SUM(total_tokens_in)            AS tokens_in,
                SUM(total_tokens_out)           AS tokens_out,
                SUM(total_cost_usd)             AS cost_usd,
                AVG(total_latency_ms)           AS avg_latency_ms
            FROM traces{where}
            """,
            params,
        ) as cur:
            row = await cur.fetchone()
        return _row_to_dict(row) if row else {}

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _require_conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError(
                "TracesDB is not connected. Call `await TracesDB.connect()` at startup."
            )
        return self._conn


# =============================================================================
# Process-wide singleton
# =============================================================================

_TRACES_DB: TracesDB | None = None


def get_traces_db() -> TracesDB:
    """Return the process-global TracesDB, raising if not yet initialised.

    Server startup calls :func:`set_traces_db` after ``await db.connect()``.
    From that point on, any subsystem can call this to get a handle.
    """
    if _TRACES_DB is None:
        raise RuntimeError(
            "Global TracesDB not set. `nexus.observability.set_traces_db(db)` "
            "must be called at server startup."
        )
    return _TRACES_DB


def set_traces_db(db: TracesDB | None) -> None:
    """Install (or clear) the process-global TracesDB reference.

    Called by ``nexus.server`` after DB connect.  Tests set this to a mock;
    ``None`` clears it (useful in test teardown to avoid state leaking
    between tests).
    """
    global _TRACES_DB
    _TRACES_DB = db


# =============================================================================
# Row helpers
# =============================================================================


def _now_iso() -> str:
    from nexus.observability.tracing import utcnow

    return _iso(utcnow())


def _iso(dt: datetime | None) -> str | None:
    return dt.isoformat() if dt else None


def _parse_iso(s: str | None) -> datetime | None:
    return datetime.fromisoformat(s) if s else None


def _row_to_dict(row: aiosqlite.Row) -> dict[str, Any]:
    return {k: row[k] for k in row.keys()}


def _safe_json(obj: Any) -> str:
    """JSON-serialise ``obj`` with the shared default handler + size guard."""
    s = json.dumps(obj, default=_json_default, ensure_ascii=False, separators=(",", ":"))
    if len(s) > _MAX_JSON_BYTES:
        _log.warning("trace.oversize_payload", size=len(s), max=_MAX_JSON_BYTES)
        return json.dumps({"_truncated": True, "_original_size": len(s)})
    return s


def _json_or_none(s: str | None) -> Any:
    if s is None:
        return None
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        _log.warning("db.malformed_json_column", sample=s[:200])
        return None


def _row_to_trace(
    row: aiosqlite.Row,
    call_rows: list[aiosqlite.Row],
    gr_rows: list[aiosqlite.Row],
) -> Trace:
    """Reconstruct a Trace from a traces row + optional child rows."""
    cache_lookup_data = _json_or_none(row["cache_lookup_json"])
    trace = Trace(
        trace_id=row["trace_id"],
        parent_trace_id=row["parent_trace_id"],
        tool=row["tool"],
        started_at=_parse_iso(row["started_at"]),  # type: ignore[arg-type]
        ended_at=_parse_iso(row["ended_at"]),
        status=row["status"],
        input=_json_or_none(row["input_json"]) or {},
        output=_json_or_none(row["output_json"]),
        error=row["error"],
        cache_lookup=CacheLookupResult(**cache_lookup_data) if cache_lookup_data else None,
        route_decision=_json_or_none(row["route_decision_json"]),
        total_tokens_in=row["total_tokens_in"] or 0,
        total_tokens_out=row["total_tokens_out"] or 0,
        total_cost_usd=Decimal(str(row["total_cost_usd"] or 0)),
        total_latency_ms=row["total_latency_ms"],
        user_feedback=row["user_feedback"],
        tags=_json_or_none(row["tags_json"]) or [],
    )
    trace.backend_calls = [
        BackendCall(
            call_id=r["call_id"],
            backend=r["backend"],
            model=r["model"],
            started_at=_parse_iso(r["started_at"]),  # type: ignore[arg-type]
            ended_at=_parse_iso(r["ended_at"]),
            latency_ms=r["latency_ms"],
            tokens_in=r["tokens_in"] or 0,
            tokens_out=r["tokens_out"] or 0,
            cost_usd=Decimal(str(r["cost_usd"] or 0)),
            cached=bool(r["cached"]),
            status=r["status"],
            error=r["error"],
            request_summary=_json_or_none(r["request_summary"]) or {},
            response_summary=_json_or_none(r["response_summary"]) or {},
        )
        for r in call_rows
    ]
    trace.guardrail_results = [
        GuardrailResult(
            guardrail_name=r["guardrail_name"],
            stage=r["stage"],
            passed=bool(r["passed"]),
            action=r["action"],
            findings=_json_or_none(r["findings_json"]) or [],
            reason=r["reason"],
            modified_content=r["modified_content"],
        )
        for r in gr_rows
    ]
    return trace
