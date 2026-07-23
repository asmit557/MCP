"""Long-term memory + session + context compression MCP tools.

Covers F7 (memory), F18 (sessions), F26/F27 (compression + long-doc Q&A).
All tools no-op with an explanatory ``error`` field when the underlying
subsystem is disabled.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from nexus.memory.session import SessionError
from nexus.memory.store import MemoryError
from nexus.observability import trace

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from nexus.server import NexusApp


def register(mcp: "FastMCP", app: "NexusApp") -> None:
    """Register memory / session / compression tools."""

    # ==================================================================
    # Memory (F7 + F24)
    # ==================================================================

    @mcp.tool()
    async def memory_add(
        content: str,
        kind: str = "note",
        importance: float = 0.5,
        tags: list[str] | None = None,
        ttl_days: int | None = None,
    ) -> dict[str, Any]:
        """Persist a memory item.  Semantic dedup at cosine > 0.9 merges
        into the existing entry (bumps importance + access counters).

        Args:
            content:    Free-text memory to store.
            kind:       Free-form label (``note`` / ``preference`` / ``fact``).
            importance: 0.0-1.0 — weights retrieval alongside relevance + recency.
            tags:       Optional labels for later filtering.
            ttl_days:   Optional TTL — items expire after this many days.
        """
        async with trace("memory_add", {"kind": kind, "importance": importance}) as tr:
            if app.memory is None:
                out: dict[str, Any] = {"error": "memory disabled"}
                tr.output = out
                return out
            try:
                memory_id = await app.memory.remember(
                    content,
                    kind=kind,
                    importance=importance,
                    tags=tags or [],
                    ttl_days=ttl_days,
                )
            except MemoryError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = {"id": memory_id, "kind": kind}
            tr.output = out
            return out

    @mcp.tool()
    async def memory_search(
        query: str,
        k: int = 5,
        kind: str | None = None,
        tags: list[str] | None = None,
        min_importance: float | None = None,
    ) -> dict[str, Any]:
        """Retrieve top-k memories scored on relevance × recency × importance.

        Returns hits with per-component scores exposed so the LLM can see
        why each item was surfaced.
        """
        async with trace("memory_search", {"query": query[:120], "k": k}) as tr:
            if app.memory is None:
                out: dict[str, Any] = {"error": "memory disabled"}
                tr.output = out
                return out
            hits = await app.memory.recall(
                query,
                k=k,
                kind=kind,
                tags=tags,
                min_importance=min_importance,
            )
            out = {
                "query": query,
                "results": [
                    {
                        "id": h.item.id,
                        "content": h.item.content,
                        "kind": h.item.kind,
                        "score": h.score,
                        "relevance": h.relevance,
                        "recency": h.recency,
                        "importance": h.importance_norm,
                        "tags": h.item.tags,
                        "created_at": h.item.created_at.isoformat(),
                    }
                    for h in hits
                ],
            }
            tr.output = out
            return out

    @mcp.tool()
    async def memory_forget(memory_id: str) -> dict[str, Any]:
        """Delete one memory by id.  Returns ``{"deleted": bool}``."""
        async with trace("memory_forget", {"id": memory_id}) as tr:
            if app.memory is None:
                out: dict[str, Any] = {"error": "memory disabled"}
                tr.output = out
                return out
            ok = await app.memory.forget(memory_id)
            out = {"deleted": ok, "id": memory_id}
            tr.output = out
            return out

    @mcp.tool()
    async def memory_list(
        kind: str | None = None,
        limit: int = 50,
        order_by: str = "importance",
    ) -> dict[str, Any]:
        """List memories with optional filters.  ``order_by``: ``importance`` /
        ``recent`` / ``created``."""
        async with trace("memory_list", {"kind": kind, "limit": limit}) as tr:
            if app.memory is None:
                out: dict[str, Any] = {"error": "memory disabled"}
                tr.output = out
                return out
            items = await app.memory.list_memories(
                kind=kind, limit=limit, order_by=order_by
            )
            out = {
                "items": [
                    {
                        "id": m.id,
                        "kind": m.kind,
                        "content": m.content,
                        "importance": m.importance,
                        "tags": m.tags,
                        "created_at": m.created_at.isoformat(),
                        "last_accessed_at": m.last_accessed_at.isoformat(),
                        "access_count": m.access_count,
                    }
                    for m in items
                ]
            }
            tr.output = out
            return out

    @mcp.tool()
    async def memory_stats() -> dict[str, Any]:
        """Aggregate counters: total items, embeddings coverage, kinds, decay."""
        async with trace("memory_stats", {}) as tr:
            if app.memory is None:
                out: dict[str, Any] = {"error": "memory disabled"}
                tr.output = out
                return out
            out = await app.memory.stats()
            tr.output = out
            return out

    # ==================================================================
    # Sessions (F18)
    # ==================================================================

    @mcp.tool()
    async def session_start(
        name: str,
        model: str,
        system: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Open a new multi-turn session.

        Args:
            name:   Unique human-readable name for the session.
            model:  Qualified model like ``ollama/llama3.1:8b`` — determines
                    the initial backend routing.
            system: Optional system prompt applied to every turn.
        """
        async with trace("session_start", {"name": name, "model": model}) as tr:
            if app.sessions is None:
                out: dict[str, Any] = {"error": "sessions disabled"}
                tr.output = out
                return out
            try:
                session_id = await app.sessions.create_session(
                    name=name, model=model, system=system, metadata=metadata or {}
                )
            except SessionError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = {"session_id": session_id, "name": name, "model": model}
            tr.output = out
            return out

    @mcp.tool()
    async def session_send(
        session_id_or_name: str,
        message: str,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Send one user turn and receive the assistant reply.

        History auto-compresses when it exceeds the configured budget;
        ``compressed`` in the response indicates whether that ran on
        this turn.
        """
        async with trace(
            "session_send", {"session_id_or_name": session_id_or_name}
        ) as tr:
            if app.sessions is None:
                out: dict[str, Any] = {"error": "sessions disabled"}
                tr.output = out
                return out
            try:
                result = await app.sessions.continue_session(
                    session_id_or_name,
                    message,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            except SessionError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = {
                "session_id": result.session_id,
                "reply": result.content,
                "model_used": result.model_used,
                "tokens_in": result.tokens_in,
                "tokens_out": result.tokens_out,
                "cost_usd": str(result.cost_usd),
                "compressed": result.compressed,
                "total_messages": result.total_messages,
                "latency_ms": result.latency_ms,
            }
            tr.output = out
            return out

    @mcp.tool()
    async def session_history(
        session_id_or_name: str, limit: int = 200
    ) -> dict[str, Any]:
        """Return message history in chronological order (oldest → newest)."""
        async with trace(
            "session_history", {"session_id_or_name": session_id_or_name}
        ) as tr:
            if app.sessions is None:
                out: dict[str, Any] = {"error": "sessions disabled"}
                tr.output = out
                return out
            try:
                msgs = await app.sessions.session_history(
                    session_id_or_name, limit=limit
                )
            except SessionError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = {
                "messages": [
                    {
                        "role": m.role,
                        "content": m.content,
                        "created_at": m.created_at.isoformat(),
                    }
                    for m in msgs
                ]
            }
            tr.output = out
            return out

    @mcp.tool()
    async def session_list(limit: int = 50, order_by: str = "recent") -> dict[str, Any]:
        """List all sessions.  ``order_by``: ``recent`` (default) or ``created``."""
        async with trace("session_list", {"limit": limit}) as tr:
            if app.sessions is None:
                out: dict[str, Any] = {"error": "sessions disabled"}
                tr.output = out
                return out
            sessions = await app.sessions.list_sessions(
                limit=limit, order_by=order_by
            )
            out = {
                "sessions": [
                    {
                        "session_id": s.session_id,
                        "name": s.name,
                        "model": s.model,
                        "backend": s.backend,
                        "message_count": s.message_count,
                        "created_at": s.created_at.isoformat(),
                        "last_used_at": s.last_used_at.isoformat(),
                    }
                    for s in sessions
                ]
            }
            tr.output = out
            return out

    @mcp.tool()
    async def session_end(session_id_or_name: str) -> dict[str, Any]:
        """Delete a session and all its messages."""
        async with trace(
            "session_end", {"session_id_or_name": session_id_or_name}
        ) as tr:
            if app.sessions is None:
                out: dict[str, Any] = {"error": "sessions disabled"}
                tr.output = out
                return out
            ok = await app.sessions.end_session(session_id_or_name)
            out = {"deleted": ok}
            tr.output = out
            return out

    # ==================================================================
    # Compression / long-doc Q&A (F26 + F27)
    # ==================================================================

    @mcp.tool()
    async def compress_text(
        text: str, target_tokens: int = 500, model: str | None = None
    ) -> dict[str, Any]:
        """Summarise ``text`` down to roughly ``target_tokens``.

        Fast-path returns the original text unchanged when it already fits.
        """
        async with trace(
            "compress_text", {"target_tokens": target_tokens}
        ) as tr:
            if app.compressor is None:
                out: dict[str, Any] = {"error": "compressor disabled"}
                tr.output = out
                return out
            result = await app.compressor.compress(
                text, target_tokens=target_tokens, model=model
            )
            out = {
                "summary": result.compressed_text,
                "mode_used": result.mode_used,
                "original_chars": result.original_chars,
                "compressed_chars": result.compressed_chars,
                "original_tokens": result.original_tokens,
                "compressed_tokens": result.compressed_tokens,
                "ratio": result.ratio,
                "cost_usd": str(result.cost_usd),
                "latency_ms": result.latency_ms,
            }
            tr.output = out
            return out

    @mcp.tool()
    async def ask_long_document(
        text: str,
        question: str,
        mode: str = "auto",
        chunk_size: int = 2000,
        chunk_overlap: int = 200,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Answer ``question`` against an arbitrarily long ``text``.

        Modes:
        * ``focused``    — embed chunks + question, use top-k relevant. Fast.
        * ``map_reduce`` — extract from every chunk, then reduce. Thorough.
        * ``auto``       — focused when embeddings configured, else map_reduce.
        """
        async with trace(
            "ask_long_document",
            {"question": question[:120], "mode": mode, "top_k": top_k},
        ) as tr:
            if app.compressor is None:
                out: dict[str, Any] = {"error": "compressor disabled"}
                tr.output = out
                return out
            result = await app.compressor.process_long(
                text,
                question,
                mode=mode,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                top_k=top_k,
            )
            out = {
                "answer": result.answer,
                "mode_used": result.mode_used,
                "chunks_total": result.chunks_total,
                "chunks_used": result.chunks_used,
                "citations": result.citations,
                "tokens_in": result.tokens_in,
                "tokens_out": result.tokens_out,
                "cost_usd": str(result.cost_usd),
                "latency_ms": result.latency_ms,
            }
            tr.output = out
            return out
