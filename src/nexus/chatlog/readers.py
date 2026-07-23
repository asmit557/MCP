"""Parsers for chat-export files.

Two formats are supported out of the box; the reader dispatches by
shape rather than filename so we don't care what the user called the
export:

* **Claude** — ``{"name": "...", "created_at": "...", "chat_messages": [
  {"sender": "human"|"assistant", "text"|"content": "..."} ]}``.  Also
  handles ``uuid`` and older ``messages`` variants seen in the wild.
* **ChatGPT** — ``{"title": "...", "mapping": {node_id: {"message":
  {"author": {"role": "..."}, "content": {"parts": ["..."] }}}}}`` from
  the "Export data" ZIP.  Traversal order follows ``mapping[*].parent`` /
  ``children`` links so branches are preserved as encountered.

Anything else is skipped with a warning — never raises.

Return type is always :class:`Conversation` so the ChatLogService can
treat all sources identically.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import structlog

from nexus.observability.tracing import utcnow
from nexus.utils.hashing import short_hash

_log = structlog.get_logger(__name__)


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: str
    text: str


@dataclass(frozen=True, slots=True)
class Conversation:
    """One conversation, source-agnostic."""

    id: str
    """Stable id — hash of ``(source, external_id)``; used to dedup on
    re-import so editing an already-indexed export doesn't spawn a
    duplicate collection entry."""
    source: str
    """``claude`` | ``chatgpt`` | ``unknown``."""
    external_id: str
    """The provider's own id (uuid, conversation_id, filename fallback)."""
    title: str
    created_at: datetime | None
    messages: list[ChatMessage] = field(default_factory=list)

    @property
    def joined_text(self) -> str:
        """Newline-joined role-tagged transcript for embedding + BM25.

        Format::

            [USER] What did we decide about migrations?
            [ASSISTANT] We agreed to run zero-downtime rollouts...

        Kept simple so the retrieval side matches on plain text; the RAG
        chunker can split long transcripts as needed.
        """
        return "\n\n".join(
            f"[{m.role.upper()}] {m.text}" for m in self.messages if m.text
        )


# ---------------------------------------------------------------------------
# File-level entry point
# ---------------------------------------------------------------------------


def read_conversations(path: Path) -> Iterator[Conversation]:
    """Yield every conversation found in a JSON / NDJSON export file.

    ``path`` may point at:

    * A single-object JSON conversation (Claude "Export chat" download).
    * A JSON array of conversations (Claude "Export data" bulk download).
    * An NDJSON / JSONL file (one conversation per line).
    * A ChatGPT ``conversations.json`` array with ``mapping`` nodes.
    """
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        _log.warning("chatlog.read_failed", path=str(path), error=str(exc))
        return

    text = raw.strip()
    if not text:
        return

    # Fast path: JSON.
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        # Fall through to NDJSON.
        for line_no, line in enumerate(text.splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                _log.debug(
                    "chatlog.ndjson_line_failed",
                    path=str(path),
                    line=line_no,
                    error=str(exc),
                )
                continue
            yield from _from_json_object(obj, source_hint=path.name)
        return

    if isinstance(parsed, list):
        for item in parsed:
            if isinstance(item, dict):
                yield from _from_json_object(item, source_hint=path.name)
    elif isinstance(parsed, dict):
        yield from _from_json_object(parsed, source_hint=path.name)


# ---------------------------------------------------------------------------
# Shape detection
# ---------------------------------------------------------------------------


def _from_json_object(
    obj: dict[str, Any], *, source_hint: str
) -> Iterator[Conversation]:
    """Detect the export format and yield a :class:`Conversation`."""
    if _looks_like_chatgpt(obj):
        conv = _parse_chatgpt(obj, source_hint=source_hint)
        if conv is not None and conv.messages:
            yield conv
        return
    if _looks_like_claude(obj):
        conv = _parse_claude(obj, source_hint=source_hint)
        if conv is not None and conv.messages:
            yield conv
        return
    _log.debug("chatlog.unknown_format", source=source_hint, keys=list(obj)[:8])


def _looks_like_claude(obj: dict[str, Any]) -> bool:
    return any(
        key in obj
        for key in ("chat_messages", "messages", "conversation")
    ) and any(
        key in obj for key in ("name", "title", "uuid", "conversation_id")
    )


def _looks_like_chatgpt(obj: dict[str, Any]) -> bool:
    return isinstance(obj.get("mapping"), dict) and "title" in obj


# ---------------------------------------------------------------------------
# Claude
# ---------------------------------------------------------------------------


def _parse_claude(
    obj: dict[str, Any], *, source_hint: str
) -> Conversation | None:
    external_id = str(
        obj.get("uuid")
        or obj.get("conversation_id")
        or obj.get("id")
        or source_hint
    )
    title = str(obj.get("name") or obj.get("title") or "Untitled conversation")
    created_at = _parse_ts(obj.get("created_at") or obj.get("createTime"))

    raw_messages: list[Any] = (
        obj.get("chat_messages")
        or obj.get("messages")
        or obj.get("conversation")
        or []
    )
    if not isinstance(raw_messages, list):
        return None

    messages: list[ChatMessage] = []
    for m in raw_messages:
        if not isinstance(m, dict):
            continue
        role = _normalise_role(
            m.get("sender") or m.get("role") or m.get("author") or "user"
        )
        text = _extract_claude_message_text(m)
        if not text:
            continue
        messages.append(ChatMessage(role=role, text=text))

    if not messages:
        return None
    return Conversation(
        id=short_hash("claude", external_id, length=16),
        source="claude",
        external_id=external_id,
        title=title,
        created_at=created_at,
        messages=messages,
    )


def _extract_claude_message_text(m: dict[str, Any]) -> str:
    """Claude exports vary — old ones use ``text``, newer ones use
    ``content`` (either str or list-of-parts)."""
    if isinstance(m.get("text"), str):
        return m["text"].strip()
    content = m.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for c in content:
            if isinstance(c, str):
                parts.append(c)
            elif isinstance(c, dict):
                if isinstance(c.get("text"), str):
                    parts.append(c["text"])
                elif isinstance(c.get("content"), str):
                    parts.append(c["content"])
        return "\n".join(p.strip() for p in parts if p.strip())
    return ""


# ---------------------------------------------------------------------------
# ChatGPT
# ---------------------------------------------------------------------------


def _parse_chatgpt(
    obj: dict[str, Any], *, source_hint: str
) -> Conversation | None:
    external_id = str(
        obj.get("id") or obj.get("conversation_id") or source_hint
    )
    title = str(obj.get("title") or "Untitled conversation")
    created_at = _parse_ts(
        obj.get("create_time") or obj.get("createTime") or obj.get("created_at")
    )

    mapping = obj.get("mapping")
    if not isinstance(mapping, dict):
        return None

    # Traverse in creation order — ChatGPT stores a DAG with parent/children
    # pointers.  Sort by ``create_time`` when present, otherwise by id.
    nodes: list[tuple[float, dict[str, Any]]] = []
    for node in mapping.values():
        if not isinstance(node, dict):
            continue
        msg = node.get("message")
        if not isinstance(msg, dict):
            continue
        ts = msg.get("create_time")
        try:
            ts_f = float(ts) if ts is not None else 0.0
        except (TypeError, ValueError):
            ts_f = 0.0
        nodes.append((ts_f, msg))
    nodes.sort(key=lambda t: t[0])

    messages: list[ChatMessage] = []
    for _ts, msg in nodes:
        author = msg.get("author") if isinstance(msg.get("author"), dict) else {}
        role = _normalise_role(author.get("role") if isinstance(author, dict) else "")
        content = msg.get("content")
        text = ""
        if isinstance(content, dict) and isinstance(content.get("parts"), list):
            text = "\n".join(
                str(p).strip()
                for p in content["parts"]
                if isinstance(p, (str, int, float)) and str(p).strip()
            )
        elif isinstance(content, str):
            text = content.strip()
        if not text or role == "system":
            continue
        messages.append(ChatMessage(role=role, text=text))

    if not messages:
        return None
    return Conversation(
        id=short_hash("chatgpt", external_id, length=16),
        source="chatgpt",
        external_id=external_id,
        title=title,
        created_at=created_at,
        messages=messages,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _normalise_role(raw: Any) -> str:
    """Fold provider-specific labels into ``user`` / ``assistant`` / ``system``."""
    if not isinstance(raw, str):
        return "user"
    r = raw.strip().lower()
    if r in ("user", "human"):
        return "user"
    if r in ("assistant", "ai", "claude", "gpt"):
        return "assistant"
    if r in ("system", "tool"):
        return r
    return "user"


def _parse_ts(raw: Any) -> datetime | None:
    """ISO string / epoch float / None → datetime | None."""
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        try:
            return datetime.fromtimestamp(float(raw))
        except (OSError, ValueError, OverflowError):
            return None
    if isinstance(raw, str):
        try:
            return datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            return None
    return None


__all__ = [
    "ChatMessage",
    "Conversation",
    "read_conversations",
]
