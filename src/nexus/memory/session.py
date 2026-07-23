"""Session/thread continuity (F18) — persistent multi-turn conversations.

Each session is a named conversation pinned to a specific model.  Callers
send messages via :meth:`SessionStore.continue_session`; the store fetches
prior history, sends the whole conversation to the pinned model via
:meth:`RouterPipeline.run_messages`, persists both sides of the turn, and
returns the assistant response.

Auto-compression
----------------

Long conversations blow past model context windows.  When the message
count exceeds ``auto_compress_threshold`` (default 20), older messages are
summarised into a single system-role message via the model itself.  The
newest ``compression_keep_recent`` (default 6) messages are preserved
verbatim so recent context stays high-fidelity.

Compression is lossy — it's an autoregressive summary, not a token-perfect
compressor.  Use higher thresholds when you want to preserve dialogue
faithfully; lower thresholds when you'd rather save latency + cost.

Storage
-------

Sessions land in ``sessions``; messages in ``session_messages`` with
``ON DELETE CASCADE`` back to the parent session.  ``end_session`` clears
both in one transaction.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any

import structlog

from nexus.backends.base import Message, ToolCall
from nexus.observability.traces_db import TracesDB
from nexus.observability.tracing import utcnow
from nexus.router.pipeline import RouterPipeline
from nexus.utils.hashing import short_hash

_log = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Session:
    session_id: str
    name: str
    backend: str
    model: str
    system: str | None
    created_at: datetime
    last_used_at: datetime
    metadata: dict[str, Any]


@dataclass(frozen=True, slots=True)
class SessionMessage:
    """One turn's message.  Tool calls carried opaquely as list[ToolCall]."""

    role: str
    content: str
    tool_calls: list[ToolCall]
    created_at: datetime


@dataclass(frozen=True, slots=True)
class SessionSummary:
    session_id: str
    name: str
    model: str
    backend: str
    message_count: int
    created_at: datetime
    last_used_at: datetime


@dataclass(frozen=True, slots=True)
class ContinueResult:
    """What :meth:`SessionStore.continue_session` returns."""

    session_id: str
    content: str
    model_used: str
    total_messages: int
    tokens_in: int
    tokens_out: int
    cost_usd: Decimal
    latency_ms: int
    compressed: bool
    """True if auto-compression ran on this turn."""


class SessionError(Exception):
    """Raised on session-level errors: not found, name conflict, etc."""


# ---------------------------------------------------------------------------
# Compression prompt
# ---------------------------------------------------------------------------

_COMPRESSION_PROMPT = (
    "You are compressing a conversation history for context preservation. "
    "Summarise the following turn-by-turn conversation into a compact, "
    "factual summary preserving:\n"
    "  - Any user preferences or identifying details\n"
    "  - Key facts, entities, and topics discussed\n"
    "  - Decisions or conclusions reached\n"
    "  - Any explicit context the user established\n\n"
    "Keep it under 300 words, third-person, factual tone.  Do NOT quote "
    "verbatim; distil.\n\n"
    "Conversation:\n{transcript}\n\n"
    "Summary:"
)


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------


class SessionStore:
    """Persistent multi-turn session store."""

    def __init__(
        self,
        db: TracesDB,
        pipeline: RouterPipeline,
        *,
        auto_compress_threshold: int = 20,
        compression_keep_recent: int = 6,
        compression_model: str | None = None,
    ) -> None:
        """
        Args:
            db:                      TracesDB handle.
            pipeline:                RouterPipeline for message generation.
            auto_compress_threshold: Message count above which
                                     :meth:`continue_session` compresses
                                     old messages.  ``0`` disables auto.
            compression_keep_recent: How many recent messages to preserve
                                     verbatim during compression.
            compression_model:       Model to use for the compression call.
                                     ``None`` → router decides (typically a
                                     small local model — compression is
                                     high-volume, low-quality-sensitive).
        """
        self._db = db
        self._pipeline = pipeline
        self._compress_threshold = int(auto_compress_threshold)
        self._keep_recent = max(1, int(compression_keep_recent))
        self._compression_model = compression_model

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    async def create_session(
        self,
        *,
        name: str,
        model: str,
        system: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Create a new session with a unique name.  Returns ``session_id``."""
        name = name.strip()
        if not name:
            raise SessionError("session name cannot be empty")
        if "/" not in model:
            raise SessionError(
                f"model must be qualified (provider/name); got {model!r}"
            )

        backend = model.split("/", 1)[0]
        session_id = short_hash(name, model, utcnow().isoformat(), length=16)
        now_iso = utcnow().isoformat()

        conn = self._db.conn
        async with self._db.write_lock:
            try:
                await conn.execute(
                    """
                    INSERT INTO sessions (
                        session_id, name, backend, model, system,
                        created_at, last_used_at, metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session_id,
                        name,
                        backend,
                        model,
                        system,
                        now_iso,
                        now_iso,
                        json.dumps(metadata or {}),
                    ),
                )
                await conn.commit()
            except Exception as exc:  # noqa: BLE001
                await conn.rollback()
                if "UNIQUE" in str(exc):
                    raise SessionError(
                        f"session with name {name!r} already exists"
                    ) from exc
                raise
        _log.info("session.created", session_id=session_id, name=name, model=model)
        return session_id

    async def get_session(self, session_id_or_name: str) -> Session:
        """Fetch session metadata by id or by unique name."""
        row = await self._resolve(session_id_or_name)
        if row is None:
            raise SessionError(f"session {session_id_or_name!r} not found")
        return _row_to_session(row)

    async def list_sessions(
        self, *, limit: int = 50, order_by: str = "recent"
    ) -> list[SessionSummary]:
        """List sessions ordered by ``recent`` (default) or ``created``."""
        order_col = {
            "recent": "last_used_at DESC",
            "created": "created_at DESC",
        }.get(order_by, "last_used_at DESC")
        sql = (
            "SELECT s.session_id, s.name, s.model, s.backend, "
            "s.created_at, s.last_used_at, "
            "COALESCE(m.n, 0) AS message_count "
            "FROM sessions s "
            "LEFT JOIN ("
            "  SELECT session_id, COUNT(*) AS n FROM session_messages "
            "  GROUP BY session_id"
            ") m ON s.session_id = m.session_id "
            f"ORDER BY s.{order_col} LIMIT ?"
        )
        capped = max(1, min(int(limit), 500))
        conn = self._db.conn
        async with conn.execute(sql, (capped,)) as cur:
            rows = await cur.fetchall()
        return [
            SessionSummary(
                session_id=r["session_id"],
                name=r["name"],
                model=r["model"],
                backend=r["backend"],
                message_count=int(r["message_count"] or 0),
                created_at=datetime.fromisoformat(r["created_at"]),
                last_used_at=datetime.fromisoformat(r["last_used_at"]),
            )
            for r in rows
        ]

    async def session_history(
        self, session_id_or_name: str, *, limit: int = 200
    ) -> list[SessionMessage]:
        """Fetch the message history for a session, oldest → newest."""
        row = await self._resolve(session_id_or_name)
        if row is None:
            raise SessionError(f"session {session_id_or_name!r} not found")
        return await self._fetch_messages(row["session_id"], limit=limit)

    async def end_session(self, session_id_or_name: str) -> bool:
        """Delete a session and all its messages.  Returns True if existed."""
        row = await self._resolve(session_id_or_name)
        if row is None:
            return False
        conn = self._db.conn
        async with self._db.write_lock:
            # CASCADE takes care of session_messages.
            await conn.execute(
                "DELETE FROM sessions WHERE session_id = ?",
                (row["session_id"],),
            )
            await conn.commit()
        _log.info("session.ended", session_id=row["session_id"])
        return True

    # ------------------------------------------------------------------
    # The workhorse
    # ------------------------------------------------------------------

    async def continue_session(
        self,
        session_id_or_name: str,
        user_message: str,
        *,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> ContinueResult:
        """Send a message; get response; persist the turn.

        Auto-compresses old messages when count crosses the configured
        threshold.  Uses the session's pinned model — routing is bypassed
        via :meth:`RouterPipeline.run_messages`'s ``model=`` argument.
        """
        row = await self._resolve(session_id_or_name)
        if row is None:
            raise SessionError(f"session {session_id_or_name!r} not found")
        session_id = row["session_id"]
        model = row["model"]
        system = row["system"]

        history = await self._fetch_messages(session_id)

        # ---- Auto-compress ----
        compressed = False
        if (
            self._compress_threshold > 0
            and len(history) >= self._compress_threshold
        ):
            try:
                await self._compress_history(session_id, history)
                history = await self._fetch_messages(session_id)
                compressed = True
            except Exception as exc:  # noqa: BLE001
                _log.warning(
                    "session.compression_failed",
                    session_id=session_id,
                    error=str(exc)[:200],
                    hint="proceeding with uncompressed history",
                )

        # ---- Assemble message list for the model ----
        wire_messages: list[Message] = [
            Message(role=m.role, content=m.content, tool_calls=m.tool_calls)
            for m in history
        ]
        wire_messages.append(Message(role="user", content=user_message))

        # ---- Persist the user turn BEFORE calling the model ----
        # If the model call fails, we still have the user's message recorded.
        await self._append_message(
            session_id=session_id,
            role="user",
            content=user_message,
            tool_calls=None,
        )

        # ---- Generate ----
        response = await self._pipeline.run_messages(
            wire_messages,
            system=system,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        # ---- Persist assistant turn + refresh last_used ----
        await self._append_message(
            session_id=session_id,
            role="assistant",
            content=response.content,
            tool_calls=response.tool_calls or None,
        )
        await self._touch(session_id)

        total_messages = len(history) + 2  # +user +assistant
        return ContinueResult(
            session_id=session_id,
            content=response.content,
            model_used=response.model_used,
            total_messages=total_messages,
            tokens_in=response.usage.tokens_in,
            tokens_out=response.usage.tokens_out,
            cost_usd=response.cost_usd,
            latency_ms=response.latency_ms,
            compressed=compressed,
        )

    # ------------------------------------------------------------------
    # Manual compression
    # ------------------------------------------------------------------

    async def compress_session(self, session_id_or_name: str) -> int:
        """Manually trigger compression.  Returns messages compressed."""
        row = await self._resolve(session_id_or_name)
        if row is None:
            raise SessionError(f"session {session_id_or_name!r} not found")
        session_id = row["session_id"]
        history = await self._fetch_messages(session_id)
        if len(history) <= self._keep_recent:
            return 0
        return await self._compress_history(session_id, history)

    # ==================================================================
    # Internals
    # ==================================================================

    async def _resolve(self, id_or_name: str) -> Any | None:
        """Look up a session by ``session_id`` or by ``name``."""
        conn = self._db.conn
        async with conn.execute(
            "SELECT * FROM sessions WHERE session_id = ? OR name = ?",
            (id_or_name, id_or_name),
        ) as cur:
            return await cur.fetchone()

    async def _fetch_messages(
        self, session_id: str, *, limit: int = 500
    ) -> list[SessionMessage]:
        conn = self._db.conn
        # Order by created_at first — compression inserts a summary with an
        # older timestamp so it sorts BEFORE the retained tail.  ``id`` is
        # only a tie-breaker for identical timestamps.
        async with conn.execute(
            """
            SELECT role, content, tool_calls_json, created_at
            FROM session_messages
            WHERE session_id = ?
            ORDER BY created_at ASC, id ASC LIMIT ?
            """,
            (session_id, limit),
        ) as cur:
            rows = await cur.fetchall()
        result: list[SessionMessage] = []
        for r in rows:
            tool_calls: list[ToolCall] = []
            if r["tool_calls_json"]:
                try:
                    raw = json.loads(r["tool_calls_json"])
                    for tc in raw:
                        tool_calls.append(
                            ToolCall(
                                id=str(tc.get("id", "")),
                                name=str(tc.get("name", "")),
                                arguments=tc.get("arguments") or {},
                            )
                        )
                except (json.JSONDecodeError, TypeError):
                    pass
            result.append(
                SessionMessage(
                    role=r["role"],
                    content=r["content"],
                    tool_calls=tool_calls,
                    created_at=datetime.fromisoformat(r["created_at"]),
                )
            )
        return result

    async def _append_message(
        self,
        *,
        session_id: str,
        role: str,
        content: str,
        tool_calls: list[ToolCall] | None,
    ) -> None:
        tool_json: str | None = None
        if tool_calls:
            tool_json = json.dumps(
                [
                    {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                    for tc in tool_calls
                ],
                ensure_ascii=False,
            )
        conn = self._db.conn
        async with self._db.write_lock:
            await conn.execute(
                """
                INSERT INTO session_messages
                    (session_id, role, content, tool_calls_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (session_id, role, content, tool_json, utcnow().isoformat()),
            )
            await conn.commit()

    async def _touch(self, session_id: str) -> None:
        conn = self._db.conn
        async with self._db.write_lock:
            await conn.execute(
                "UPDATE sessions SET last_used_at = ? WHERE session_id = ?",
                (utcnow().isoformat(), session_id),
            )
            await conn.commit()

    async def _compress_history(
        self,
        session_id: str,
        history: list[SessionMessage],
    ) -> int:
        """Summarise older messages, keeping the ``_keep_recent`` newest.

        Returns the number of messages compressed away.  The summary is
        persisted as a single ``role="system"`` message replacing the
        compressed range.
        """
        if len(history) <= self._keep_recent:
            return 0

        old_messages = history[: -self._keep_recent]
        kept_messages = history[-self._keep_recent :]

        transcript = _format_transcript(old_messages)

        # Route via the session's own model unless a compression model was
        # explicitly configured.  ``skip_guardrails=True`` because summarising
        # user turns would blur PII findings — the summary is stored, not
        # sent to a cloud backend for judgement.
        response = await self._pipeline.run(
            prompt=_COMPRESSION_PROMPT.format(transcript=transcript),
            temperature=0.2,
            max_tokens=500,
            constraints=None
            if self._compression_model is None
            else _pinned_constraints(self._compression_model),
            skip_guardrails=True,
        )
        summary = response.content.strip() or "(compression produced no content)"

        conn = self._db.conn
        async with self._db.write_lock:
            try:
                await conn.execute("BEGIN")
                # Delete the range being compressed.  We rely on primary
                # key IDs — anything below the kept range's minimum id gets
                # cleared.
                kept_first_created = kept_messages[0].created_at.isoformat()
                await conn.execute(
                    """
                    DELETE FROM session_messages
                    WHERE session_id = ? AND created_at < ?
                    """,
                    (session_id, kept_first_created),
                )
                # Insert the summary as a fresh system message with a
                # timestamp that sorts BEFORE the kept range.  We subtract
                # 1 second (not just the microsecond truncation) so the
                # summary can never tie with a kept message that happened
                # in the same wall-clock second.
                sentinel_ts = (
                    kept_messages[0].created_at - timedelta(seconds=1)
                ).isoformat()
                await conn.execute(
                    """
                    INSERT INTO session_messages
                        (session_id, role, content, created_at)
                    VALUES (?, 'system', ?, ?)
                    """,
                    (
                        session_id,
                        f"[Prior conversation summary]\n{summary}",
                        sentinel_ts,
                    ),
                )
                await conn.commit()
            except Exception:
                await conn.rollback()
                raise
        _log.info(
            "session.compressed",
            session_id=session_id,
            messages_compressed=len(old_messages),
            summary_length=len(summary),
        )
        return len(old_messages)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _pinned_constraints(model: str):
    """Build a RouteConstraints preferring the given model.  Lazy import to
    avoid the circular router→memory chain."""
    from nexus.router.base import RouteConstraints

    return RouteConstraints(prefer_models=[model])


def _format_transcript(messages: list[SessionMessage]) -> str:
    """Render a message list as a human-readable transcript for the summariser."""
    lines: list[str] = []
    for m in messages:
        role_label = {"user": "User", "assistant": "Assistant", "system": "System"}.get(
            m.role, m.role.capitalize()
        )
        lines.append(f"{role_label}: {m.content}")
    return "\n\n".join(lines)


def _row_to_session(row: Any) -> Session:
    try:
        metadata = json.loads(row["metadata_json"]) if row["metadata_json"] else {}
    except (json.JSONDecodeError, TypeError):
        metadata = {}
    return Session(
        session_id=row["session_id"],
        name=row["name"],
        backend=row["backend"],
        model=row["model"],
        system=row["system"],
        created_at=datetime.fromisoformat(row["created_at"]),
        last_used_at=datetime.fromisoformat(row["last_used_at"]),
        metadata=metadata,
    )
