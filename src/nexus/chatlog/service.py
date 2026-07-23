"""Cross-conversation recall — imports Claude / ChatGPT chat exports into RAG.

The service treats a directory of ``*.json`` / ``*.jsonl`` files as the
source of truth.  Users export chats from Claude Desktop or ChatGPT
(both support this natively) and drop them in that folder; a
background scheduler job (or a manual ``chatlog_import`` tool call)
picks up new files and indexes them.

Why not scrape IndexedDB directly?
----------------------------------

Claude Desktop stores conversations in a LevelDB-backed IndexedDB whose
internal schema is undocumented and changes between releases.  Scraping
it would give us auto-sync but break every few months.  The export path
is stable, ships today, and works with ChatGPT too — one code path for
both providers.

Design
------

* **One reserved RAG collection** (``_claude_chats``) so ``recall``
  searches across every imported conversation with a single query.
* **Per-conversation dedup** via the ``chat_index_state`` table.  On
  re-import, only new messages produce new chunks — the whole
  conversation isn't re-embedded.
* **Provider-agnostic reader** (:mod:`nexus.chatlog.readers`) hands
  us :class:`Conversation` regardless of source.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import structlog

from nexus.chatlog.readers import Conversation, read_conversations
from nexus.observability.traces_db import TracesDB
from nexus.observability.tracing import utcnow
from nexus.rag.service import RAGError, RAGService
from nexus.utils.hashing import short_hash

_log = structlog.get_logger(__name__)


CHATLOG_COLLECTION = "_claude_chats"

_EXPORT_EXTENSIONS = {".json", ".jsonl", ".ndjson"}


class ChatLogError(Exception):
    """Raised for validation failures surfaced to MCP tool callers."""


@dataclass(frozen=True, slots=True)
class ImportReport:
    """Summary returned by :meth:`ChatLogService.import_folder`."""

    files_scanned: int
    conversations_found: int
    conversations_indexed: int
    conversations_updated: int
    conversations_skipped: int
    latency_ms: int


class ChatLogService:
    """Owns the reserved chat-index collection + per-source state."""

    def __init__(
        self,
        db: TracesDB,
        rag: RAGService,
        *,
        import_dir: str | None = None,
    ) -> None:
        self._db = db
        self._rag = rag
        # Default folder: ``~/.nexus/chatlog-imports/`` — created lazily on
        # first use so a disabled subsystem doesn't touch the filesystem.
        self._import_dir = (
            Path(import_dir).expanduser().resolve()
            if import_dir
            else Path.home() / ".nexus" / "chatlog-imports"
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def startup(self) -> None:
        """Ensure the collection + folder exist so first calls are fast."""
        try:
            await self._rag.create_collection(
                CHATLOG_COLLECTION,
                description="Imported chat conversations (Claude Desktop, ChatGPT).",
            )
        except RAGError:
            pass
        try:
            self._import_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            _log.warning(
                "chatlog.import_dir_mkdir_failed",
                path=str(self._import_dir),
                error=str(exc),
            )

    # ------------------------------------------------------------------
    # Import
    # ------------------------------------------------------------------

    async def import_folder(self, path: str | None = None) -> ImportReport:
        """Scan a folder and index every unseen conversation.

        ``path=None`` uses the service-level default
        (``config.chatlog.claude_data_path`` or
        ``~/.nexus/chatlog-imports/``).  Non-JSON files are ignored;
        malformed JSONs are logged and skipped.  Every re-import is a
        no-op for conversations whose content hash hasn't changed.
        """
        start = time.time()
        target = Path(path).expanduser().resolve() if path else self._import_dir
        if not target.is_dir():
            raise ChatLogError(f"import path is not a directory: {target}")

        files_scanned = 0
        found = 0
        indexed = 0
        updated = 0
        skipped = 0
        for file_path in _walk_export_files(target):
            files_scanned += 1
            for conv in read_conversations(file_path):
                found += 1
                verdict = await self._index_conversation(conv, file_path)
                if verdict == "indexed":
                    indexed += 1
                elif verdict == "updated":
                    updated += 1
                else:
                    skipped += 1
        return ImportReport(
            files_scanned=files_scanned,
            conversations_found=found,
            conversations_indexed=indexed,
            conversations_updated=updated,
            conversations_skipped=skipped,
            latency_ms=int((time.time() - start) * 1000),
        )

    async def _index_conversation(
        self, conv: Conversation, file_path: Path
    ) -> str:
        """Insert (or update) one conversation.  Returns the verdict tag."""
        joined = conv.joined_text
        if not joined.strip():
            return "skipped"
        content_hash = short_hash(joined, length=16)

        existing = await self._get_state(conv.id)
        if existing is not None and existing["last_seen_hash"] == content_hash:
            # Same content, nothing to do — cheap early-exit.
            return "skipped"

        source_tag = f"chatlog:{conv.source}:{conv.external_id}"
        # Drop any prior chunks for this conversation so a re-import cleanly
        # replaces the old copy (no accumulating stale chunks).
        try:
            await self._rag.delete_documents_by_source(
                CHATLOG_COLLECTION, source_tag
            )
        except Exception as exc:  # noqa: BLE001
            _log.warning(
                "chatlog.delete_prior_failed",
                source=source_tag,
                error=str(exc),
            )

        title = (
            f"{conv.title} [{conv.source}]"
            if conv.source not in conv.title.lower()
            else conv.title
        )
        metadata = {
            "chatlog_source": conv.source,
            "chatlog_conversation_id": conv.external_id,
            "chatlog_title": conv.title,
            "chatlog_message_count": len(conv.messages),
            "chatlog_file": str(file_path),
        }
        if conv.created_at is not None:
            metadata["chatlog_created_at"] = conv.created_at.isoformat()

        try:
            await self._rag.index(
                CHATLOG_COLLECTION,
                joined,
                source=source_tag,
                title=title,
                kind="chat",
                metadata=metadata,
            )
        except Exception as exc:  # noqa: BLE001
            _log.warning(
                "chatlog.index_failed",
                source=source_tag,
                error=str(exc),
            )
            return "skipped"

        await self._upsert_state(
            conv_id=conv.id,
            source=conv.source,
            last_seen_hash=content_hash,
            message_count=len(conv.messages),
            conversation_created_at=(
                conv.created_at.isoformat() if conv.created_at else None
            ),
        )
        return "updated" if existing is not None else "indexed"

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    async def recall(
        self, query: str, *, k: int = 10, days: int | None = None
    ) -> dict[str, Any]:
        """Search across every indexed conversation.

        ``days`` filters hits whose conversation metadata carries a
        ``chatlog_created_at`` newer than the cutoff.  Conversations
        without a timestamp are always included (RAG can't know they're
        stale).
        """
        clean = (query or "").strip()
        if not clean:
            raise ChatLogError("query is empty")
        # Ask for a bigger candidate pool so post-filtering by date still
        # returns something useful.
        pool_k = max(k * 3, k) if days is not None else k
        result = await self._rag.query(
            CHATLOG_COLLECTION, clean, k=pool_k, answer=False
        )
        cutoff = None
        if days is not None and days > 0:
            cutoff = datetime.now(timezone.utc) - timedelta(days=days)

        # Pull per-conversation state once so we can attach created_at and
        # message_count without re-parsing every hit's metadata JSON.
        state_by_source = await self._load_state_by_source()

        hits: list[dict[str, Any]] = []
        for r in result.retrieved:
            # Source format: ``chatlog:<provider>:<external_id>``.
            src = r.doc_source or ""
            provider, external_id = _split_source(src)
            state = state_by_source.get(src)
            created_at_iso = state.get("conversation_created_at") if state else None
            if cutoff is not None and created_at_iso:
                try:
                    created_dt = datetime.fromisoformat(created_at_iso)
                    if created_dt.tzinfo is None:
                        created_dt = created_dt.replace(tzinfo=timezone.utc)
                    if created_dt < cutoff:
                        continue
                except ValueError:
                    pass
            hits.append(
                {
                    "chunk_id": r.chunk.id,
                    "text": r.chunk.content,
                    "score": r.score,
                    "rank": r.rank,
                    "title": r.doc_title,
                    "source": src,
                    "conversation_id": external_id,
                    "conversation_source": provider,
                    "created_at": (
                        created_at_iso
                        or (state.get("first_indexed") if state else None)
                    ),
                }
            )
            if len(hits) >= k:
                break
        return {
            "collection": CHATLOG_COLLECTION,
            "query": clean,
            "hits": hits,
        }

    async def _load_state_by_source(self) -> dict[str, dict[str, Any]]:
        """Return ``{source_tag: {conversation_created_at, first_indexed, message_count}}``.

        The state row's ``id`` is ``short_hash(provider, external_id)`` —
        derivable from the RAG source tag, so we can join state to source
        deterministically without a schema change.
        """
        import json as _json

        async with self._db.conn.execute(
            "SELECT id, first_indexed, message_count, metadata_json "
            "FROM chat_index_state"
        ) as cur:
            state_rows: dict[str, dict[str, Any]] = {}
            for r in await cur.fetchall():
                meta: dict[str, Any] = {}
                if r["metadata_json"]:
                    try:
                        meta = _json.loads(r["metadata_json"]) or {}
                    except (ValueError, TypeError):
                        meta = {}
                state_rows[r["id"]] = {
                    "first_indexed": r["first_indexed"],
                    "message_count": r["message_count"],
                    "conversation_created_at": meta.get("conversation_created_at"),
                }
        async with self._db.conn.execute(
            "SELECT DISTINCT source FROM rag_documents WHERE collection = ?",
            (CHATLOG_COLLECTION,),
        ) as cur:
            doc_sources = [r["source"] for r in await cur.fetchall()]
        out: dict[str, dict[str, Any]] = {}
        for src in doc_sources:
            provider, external_id = _split_source(src)
            if not provider or not external_id:
                continue
            state_id = short_hash(provider, external_id, length=16)
            if state_id in state_rows:
                out[src] = state_rows[state_id]
        return out

    async def stats(self) -> dict[str, Any]:
        """Summary counts for dashboard + doctor."""
        async with self._db.conn.execute(
            "SELECT source, COUNT(*) AS n FROM chat_index_state GROUP BY source"
        ) as cur:
            rows = list(await cur.fetchall())
        return {
            "total_conversations": sum(int(r["n"] or 0) for r in rows),
            "by_source": {r["source"]: int(r["n"] or 0) for r in rows},
            "import_dir": str(self._import_dir),
        }

    # ------------------------------------------------------------------
    # State table
    # ------------------------------------------------------------------

    async def _get_state(self, conv_id: str) -> Any | None:
        async with self._db.conn.execute(
            "SELECT * FROM chat_index_state WHERE id = ?", (conv_id,)
        ) as cur:
            return await cur.fetchone()

    async def _upsert_state(
        self,
        *,
        conv_id: str,
        source: str,
        last_seen_hash: str,
        message_count: int,
        conversation_created_at: str | None = None,
    ) -> None:
        import json

        now = utcnow().isoformat()
        meta_payload = json.dumps(
            {"conversation_created_at": conversation_created_at}
            if conversation_created_at
            else {}
        )
        async with self._db.write_lock:
            async with self._db.conn.execute(
                "SELECT id FROM chat_index_state WHERE id = ?", (conv_id,)
            ) as cur:
                exists = await cur.fetchone() is not None
            if exists:
                await self._db.conn.execute(
                    """
                    UPDATE chat_index_state
                    SET last_seen_hash = ?, message_count = ?,
                        last_indexed = ?, metadata_json = ?
                    WHERE id = ?
                    """,
                    (last_seen_hash, message_count, now, meta_payload, conv_id),
                )
            else:
                await self._db.conn.execute(
                    """
                    INSERT INTO chat_index_state
                        (id, source, last_seen_hash, message_count,
                         first_indexed, last_indexed, metadata_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        conv_id, source, last_seen_hash, message_count,
                        now, now, meta_payload,
                    ),
                )
            await self._db.conn.commit()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _walk_export_files(root: Path) -> list[Path]:
    """Return every JSON / NDJSON file directly under ``root`` or in subdirs.

    Sorted for deterministic import order (helps testing + reproducible logs).
    """
    matches: list[Path] = []
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in _EXPORT_EXTENSIONS:
            matches.append(p)
    matches.sort()
    return matches


def _split_source(source: str) -> tuple[str, str]:
    """Parse ``chatlog:<provider>:<external_id>`` → ``(provider, external_id)``.

    Returns ``("", "")`` on shape mismatch so callers can skip cleanly
    instead of raising.  ``external_id`` may itself contain colons — we
    split on the first two only.
    """
    if not source.startswith("chatlog:"):
        return ("", "")
    parts = source.split(":", 2)
    if len(parts) < 3:
        return ("", "")
    return (parts[1], parts[2])


__all__ = [
    "CHATLOG_COLLECTION",
    "ChatLogError",
    "ChatLogService",
    "ImportReport",
]
