"""RAG MCP tools (F6).

Collections, indexing (inline + file), hybrid retrieval, stats.
Every tool no-ops with ``{"error": "rag disabled"}`` when the RAG
service wasn't wired up.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from nexus.observability import trace
from nexus.rag.service import RAGError

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from nexus.server import NexusApp


def register(mcp: "FastMCP", app: "NexusApp") -> None:
    """Register RAG tools."""

    @mcp.tool()
    async def rag_create_collection(
        name: str,
        description: str | None = None,
        chunker: str = "hierarchical",
    ) -> dict[str, Any]:
        """Create a new RAG collection.  Returns the name on success."""
        async with trace("rag_create_collection", {"name": name}) as tr:
            if app.rag is None:
                out: dict[str, Any] = {"error": "rag disabled"}
                tr.output = out
                return out
            try:
                created = await app.rag.create_collection(
                    name, description=description, chunker=chunker
                )
            except RAGError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = {"name": created}
            tr.output = out
            return out

    @mcp.tool()
    async def rag_list_collections() -> dict[str, Any]:
        """Enumerate all collections with their document/chunk counts."""
        async with trace("rag_list_collections", {}) as tr:
            if app.rag is None:
                out: dict[str, Any] = {"error": "rag disabled"}
                tr.output = out
                return out
            cols = await app.rag.list_collections()
            out = {
                "collections": [
                    {
                        "name": c.name,
                        "description": c.description,
                        "embedding_model": c.embedding_model,
                        "chunker": c.chunker,
                        "documents": c.document_count,
                        "chunks": c.chunk_count,
                        "created_at": c.created_at.isoformat(),
                        "updated_at": c.updated_at.isoformat(),
                    }
                    for c in cols
                ]
            }
            tr.output = out
            return out

    @mcp.tool()
    async def rag_delete_collection(name: str) -> dict[str, Any]:
        """Delete a collection and all its documents + chunks."""
        async with trace("rag_delete_collection", {"name": name}) as tr:
            if app.rag is None:
                out: dict[str, Any] = {"error": "rag disabled"}
                tr.output = out
                return out
            ok = await app.rag.delete_collection(name)
            out = {"deleted": ok, "name": name}
            tr.output = out
            return out

    @mcp.tool()
    async def rag_index(
        collection: str,
        content: str,
        source: str = "inline",
        title: str | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> dict[str, Any]:
        """Index raw text into ``collection``.

        Content-hash dedup skips re-indexing identical text with the
        same source in the same collection.
        """
        async with trace(
            "rag_index",
            {"collection": collection, "source": source, "chars": len(content)},
        ) as tr:
            if app.rag is None:
                out: dict[str, Any] = {"error": "rag disabled"}
                tr.output = out
                return out
            try:
                result = await app.rag.index(
                    collection,
                    content,
                    source=source,
                    title=title,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
            except RAGError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = _index_result_dict(result)
            tr.output = out
            return out

    @mcp.tool()
    async def rag_index_file(
        collection: str,
        path: str,
        source: str | None = None,
        title: str | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> dict[str, Any]:
        """Parse a file by extension (PDF / code / CSV / text) and index it.

        Segment metadata (page number, function name, row range) is
        preserved on each chunk so retrieval citations can pinpoint the
        exact source location.
        """
        async with trace(
            "rag_index_file", {"collection": collection, "path": path}
        ) as tr:
            if app.rag is None:
                out: dict[str, Any] = {"error": "rag disabled"}
                tr.output = out
                return out
            try:
                result = await app.rag.index_file(
                    collection,
                    path,
                    source=source,
                    title=title,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
            except RAGError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = _index_result_dict(result)
            tr.output = out
            return out

    @mcp.tool()
    async def rag_query(
        collection: str,
        question: str,
        k: int = 5,
        answer: bool = True,
    ) -> dict[str, Any]:
        """Hybrid BM25 + dense retrieval over ``collection``.

        With ``answer=True`` the LLM synthesises a grounded reply that
        cites retrieved chunks by number.  ``answer=False`` skips the
        synthesis and returns only the ranked chunks.
        """
        async with trace(
            "rag_query",
            {"collection": collection, "question": question[:120], "k": k},
        ) as tr:
            if app.rag is None:
                out: dict[str, Any] = {"error": "rag disabled"}
                tr.output = out
                return out
            try:
                result = await app.rag.query(
                    collection, question, k=k, answer=answer
                )
            except RAGError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = {
                "collection": collection,
                "query": result.query,
                "answer": result.answer,
                "retrieved": [
                    {
                        "id": rc.chunk.id,
                        "content": rc.chunk.content,
                        "score": rc.score,
                        "bm25_score": rc.bm25_score,
                        "dense_score": rc.dense_score,
                        "rank": rc.rank,
                        "source": rc.doc_source,
                        "title": rc.doc_title,
                        "metadata": rc.chunk.metadata,
                    }
                    for rc in result.retrieved
                ],
                "tokens_in": result.tokens_in,
                "tokens_out": result.tokens_out,
                "cost_usd": str(result.cost_usd),
                "latency_ms": result.latency_ms,
            }
            tr.output = out
            return out

    @mcp.tool()
    async def rag_stats(collection: str | None = None) -> dict[str, Any]:
        """Aggregate counters for one collection or all of them."""
        async with trace("rag_stats", {"collection": collection}) as tr:
            if app.rag is None:
                out: dict[str, Any] = {"error": "rag disabled"}
                tr.output = out
                return out
            try:
                out = await app.rag.stats(collection)
            except RAGError as exc:
                out = {"error": str(exc)}
            tr.output = out
            return out


def _index_result_dict(result: Any) -> dict[str, Any]:
    return {
        "collection": result.collection,
        "documents_added": result.documents_added,
        "chunks_added": result.chunks_added,
        "duplicates_skipped": result.duplicates_skipped,
        "embedding_failures": result.embedding_failures,
        "latency_ms": result.latency_ms,
    }
