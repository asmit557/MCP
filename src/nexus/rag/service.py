"""RAG service (F6) — hybrid retrieval + optional grounded answer generation.

Retrieval strategy
------------------

Per query, two independent rankings are computed:

* **BM25** — pure keyword matching against the tokenised chunks.  Strong
  when the question uses specific vocabulary from the source.
* **Dense** — cosine similarity of the question embedding against chunk
  embeddings.  Strong on paraphrases + semantic drift.

Fused via **Reciprocal Rank Fusion (RRF)**: ``score = Σ 1/(k + rank_i)``.
No calibration needed — RRF is scale-independent, so it handles the very
different score magnitudes of BM25 and cosine gracefully.

Per-collection caches
---------------------

BM25 and vector store are lazily built per collection on first query.
Invalidated on ``index`` and ``delete_collection`` calls so the next query
reloads from persistent storage.  Fits M3's ~10k-chunk-per-collection scale
in memory; larger corpora need LanceDB (M4+).
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Any

import structlog

from nexus.embeddings.service import (
    EmbeddingError,
    EmbeddingService,
    EmbeddingUnavailableError,
)
from nexus.observability.traces_db import TracesDB
from nexus.observability.tracing import utcnow
from nexus.rag.bm25 import BM25, tokenize
from nexus.rag.parsers import (
    ParsedDocument,
    ParsedSegment,
    ParserError,
    parse_file,
)
from nexus.router.pipeline import RouterPipeline
from nexus.utils.hashing import short_hash
from nexus.vectorstore import (
    InMemoryVectorStore,
    VectorStore,
    build_vector_store,
    pack_vector,
    unpack_vector,
)
from nexus.vectorstore.memory import VectorEntry

_log = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Collection:
    name: str
    description: str | None
    embedding_model: str | None
    chunker: str
    created_at: datetime
    updated_at: datetime
    document_count: int
    chunk_count: int


@dataclass(frozen=True, slots=True)
class DocumentInfo:
    id: str
    collection: str
    source: str
    title: str | None
    indexed_at: datetime


@dataclass(frozen=True, slots=True)
class ChunkInfo:
    id: str
    doc_id: str
    collection: str
    content: str
    position: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """One chunk in the ranked retrieval result set."""

    chunk: ChunkInfo
    score: float
    """Fused RRF score."""
    bm25_score: float
    dense_score: float
    rank: int
    doc_source: str
    doc_title: str | None


@dataclass(frozen=True, slots=True)
class IndexResult:
    collection: str
    documents_added: int
    chunks_added: int
    duplicates_skipped: int
    embedding_failures: int
    latency_ms: int


@dataclass(frozen=True, slots=True)
class QueryResult:
    query: str
    collection: str
    retrieved: list[RetrievedChunk]
    answer: str | None
    tokens_in: int
    tokens_out: int
    cost_usd: Decimal
    latency_ms: int


class RAGError(Exception):
    """Raised on RAG-level errors."""


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

_ANSWER_PROMPT = (
    "Answer the question using ONLY the provided context chunks.  Reference "
    "chunks by their number in square brackets when citing (e.g. [1], [3]).  "
    "If the answer isn't in the context, say 'not enough information in the "
    "collection'.  Be concise.\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}\n\n"
    "Answer:"
)


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


class RAGService:
    """Hybrid retrieval RAG."""

    def __init__(
        self,
        db: TracesDB,
        embeddings: EmbeddingService | None,
        pipeline: RouterPipeline,
        *,
        default_chunk_size: int = 500,
        default_chunk_overlap: int = 50,
        bm25_top_n: int = 30,
        dense_top_n: int = 30,
        rrf_k: int = 60,
        vectorstore_backend: str = "memory",
        vectorstore_path: str | None = None,
        embedding_dim: int | None = None,
    ) -> None:
        self._db = db
        self._embeddings = embeddings
        self._pipeline = pipeline
        self._chunk_size = default_chunk_size
        self._chunk_overlap = default_chunk_overlap
        self._bm25_top_n = bm25_top_n
        self._dense_top_n = dense_top_n
        self._rrf_k = rrf_k
        self._vs_backend = vectorstore_backend
        self._vs_path = vectorstore_path
        # LanceDB needs a fixed dim per table; fall back to the embedding
        # service's model dim, else 1536 (openai / most sentence encoders).
        self._vs_dim = embedding_dim or _guess_embedding_dim(embeddings) or 1536

        # Per-collection caches.  BM25 is always in-memory; the vector
        # store may be in-memory or LanceDB depending on config.
        self._bm25: dict[str, BM25] = {}
        self._chunk_ids_ordered: dict[str, list[str]] = {}
        self._vector_stores: dict[str, VectorStore] = {}
        self._cache_lock = asyncio.Lock()

    # ------------------------------------------------------------------
    # Collection CRUD
    # ------------------------------------------------------------------

    async def create_collection(
        self,
        name: str,
        *,
        description: str | None = None,
        chunker: str = "hierarchical",
    ) -> str:
        """Create a new collection.  Returns the name."""
        name = name.strip()
        if not name:
            raise RAGError("collection name cannot be empty")
        now_iso = utcnow().isoformat()
        embedding_model = self._embeddings.model if self._embeddings else None
        conn = self._db.conn
        async with self._db.write_lock:
            try:
                await conn.execute(
                    """
                    INSERT INTO rag_collections
                        (name, description, embedding_model, chunker,
                         created_at, updated_at, metadata_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        name,
                        description,
                        embedding_model,
                        chunker,
                        now_iso,
                        now_iso,
                        json.dumps({}),
                    ),
                )
                await conn.commit()
            except Exception as exc:  # noqa: BLE001
                await conn.rollback()
                if "UNIQUE" in str(exc):
                    raise RAGError(
                        f"collection {name!r} already exists"
                    ) from exc
                raise
        _log.info("rag.collection_created", name=name)
        return name

    async def delete_collection(self, name: str) -> bool:
        """Delete a collection and cascade to its docs + chunks."""
        conn = self._db.conn
        async with self._db.write_lock:
            cur = await conn.execute(
                "DELETE FROM rag_collections WHERE name = ?", (name,)
            )
            deleted = (cur.rowcount or 0) > 0
            await conn.commit()
        async with self._cache_lock:
            self._bm25.pop(name, None)
            self._chunk_ids_ordered.pop(name, None)
            self._vector_stores.pop(name, None)
        if deleted:
            _log.info("rag.collection_deleted", name=name)
        return deleted

    async def delete_documents_by_source(
        self, collection: str, source: str
    ) -> int:
        """Delete every document whose ``source`` matches, plus its chunks.

        Returns the number of documents removed.  Used by workspaces to refresh
        a file after it's been edited on disk, and by the inbox for idempotent
        re-save of the same URL / file.  The in-memory BM25 + vector caches for
        the collection are invalidated so the next query rebuilds them from the
        persisted rows.
        """
        conn = self._db.conn
        async with self._db.write_lock:
            async with conn.execute(
                "SELECT id FROM rag_documents WHERE collection = ? AND source = ?",
                (collection, source),
            ) as cur:
                doc_ids = [row["id"] for row in await cur.fetchall()]
            if not doc_ids:
                return 0
            placeholders = ",".join("?" for _ in doc_ids)
            await conn.execute(
                f"DELETE FROM rag_chunks WHERE document_id IN ({placeholders})",
                doc_ids,
            )
            await conn.execute(
                f"DELETE FROM rag_documents WHERE id IN ({placeholders})",
                doc_ids,
            )
            await conn.commit()
        async with self._cache_lock:
            # Force a fresh rebuild on next query — the persisted rows are the
            # source of truth and BM25 / vector caches are pure derivations.
            self._bm25.pop(collection, None)
            self._chunk_ids_ordered.pop(collection, None)
            self._vector_stores.pop(collection, None)
        _log.info(
            "rag.documents_deleted",
            collection=collection,
            source=source,
            count=len(doc_ids),
        )
        return len(doc_ids)

    async def list_collections(self) -> list[Collection]:
        conn = self._db.conn
        sql = """
            SELECT c.name, c.description, c.embedding_model, c.chunker,
                   c.created_at, c.updated_at,
                   COALESCE(d.n, 0) AS doc_count,
                   COALESCE(ch.n, 0) AS chunk_count
            FROM rag_collections c
            LEFT JOIN (
                SELECT collection, COUNT(*) AS n
                FROM rag_documents GROUP BY collection
            ) d ON d.collection = c.name
            LEFT JOIN (
                SELECT collection, COUNT(*) AS n
                FROM rag_chunks GROUP BY collection
            ) ch ON ch.collection = c.name
            ORDER BY c.updated_at DESC
        """
        async with conn.execute(sql) as cur:
            rows = await cur.fetchall()
        return [
            Collection(
                name=r["name"],
                description=r["description"],
                embedding_model=r["embedding_model"],
                chunker=r["chunker"] or "hierarchical",
                created_at=datetime.fromisoformat(r["created_at"]),
                updated_at=datetime.fromisoformat(r["updated_at"]),
                document_count=int(r["doc_count"] or 0),
                chunk_count=int(r["chunk_count"] or 0),
            )
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------

    async def index(
        self,
        collection: str,
        content: str,
        *,
        source: str = "inline",
        title: str | None = None,
        kind: str = "text",
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> IndexResult:
        """Chunk + embed + persist a raw text document."""
        chunk_size = chunk_size or self._chunk_size
        chunk_overlap = chunk_overlap or self._chunk_overlap
        chunks = _chunk_text(content, chunk_size, chunk_overlap)
        # Each chunk carries only positional metadata for plain text.
        chunk_meta = [{} for _ in chunks]
        return await self._write_document(
            collection=collection,
            content_hash_source=content,
            chunks=chunks,
            chunk_metadatas=chunk_meta,
            source=source,
            title=title,
            kind=kind,
            doc_metadata=metadata or {},
        )

    async def index_file(
        self,
        collection: str,
        path: str,
        *,
        content: bytes | None = None,
        source: str | None = None,
        title: str | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        metadata: dict[str, Any] | None = None,
        **parser_kwargs: Any,
    ) -> IndexResult:
        """Parse a file by extension and index its segments.

        Uses parser-emitted segments as chunks directly, preserving
        per-segment metadata (page, function, row) on each chunk.  Text
        segments longer than ``chunk_size`` are subdivided with the same
        boundary-aware chunker used by :meth:`index`.
        """
        try:
            parsed = parse_file(path, content=content, **parser_kwargs)
        except ParserError as exc:
            raise RAGError(f"could not parse {path}: {exc}") from exc

        return await self._index_parsed(
            collection=collection,
            parsed=parsed,
            source=source or path,
            title=title or path,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            metadata=metadata,
        )

    async def _index_parsed(
        self,
        *,
        collection: str,
        parsed: ParsedDocument,
        source: str,
        title: str | None,
        chunk_size: int | None,
        chunk_overlap: int | None,
        metadata: dict[str, Any] | None,
    ) -> IndexResult:
        """Turn a :class:`ParsedDocument` into a persisted document."""
        chunk_size = chunk_size or self._chunk_size
        chunk_overlap = chunk_overlap or self._chunk_overlap

        chunks: list[str] = []
        chunk_metadatas: list[dict[str, Any]] = []
        for seg in parsed.segments:
            sub_chunks = _chunk_text(seg.text, chunk_size, chunk_overlap)
            for i, sub in enumerate(sub_chunks):
                meta = dict(seg.metadata)
                if len(sub_chunks) > 1:
                    meta["part"] = i
                chunks.append(sub)
                chunk_metadatas.append(meta)

        # Merge parser-level metadata (page count, language, backend) into
        # the document row so it's queryable later.
        doc_meta = {**(metadata or {}), **{"format": parsed.format}, **parsed.metadata}
        return await self._write_document(
            collection=collection,
            content_hash_source=parsed.joined_text,
            chunks=chunks,
            chunk_metadatas=chunk_metadatas,
            source=source,
            title=title,
            kind=parsed.format,
            doc_metadata=doc_meta,
        )

    async def _write_document(
        self,
        *,
        collection: str,
        content_hash_source: str,
        chunks: list[str],
        chunk_metadatas: list[dict[str, Any]],
        source: str,
        title: str | None,
        kind: str,
        doc_metadata: dict[str, Any],
    ) -> IndexResult:
        """Shared persistence path for both :meth:`index` and :meth:`index_file`."""
        start = time.time()

        col_row = await self._get_collection_row(collection)
        if col_row is None:
            raise RAGError(
                f"collection {collection!r} not found.  "
                "Create it first with create_collection()."
            )

        now_iso = utcnow().isoformat()
        content_hash = short_hash(content_hash_source, length=16)

        conn = self._db.conn
        async with conn.execute(
            "SELECT id FROM rag_documents WHERE collection = ? AND content_hash = ?",
            (collection, content_hash),
        ) as cur:
            existing = await cur.fetchone()
        if existing is not None:
            return IndexResult(
                collection=collection,
                documents_added=0,
                chunks_added=0,
                duplicates_skipped=1,
                embedding_failures=0,
                latency_ms=int((time.time() - start) * 1000),
            )

        if not chunks:
            return IndexResult(
                collection=collection,
                documents_added=0,
                chunks_added=0,
                duplicates_skipped=0,
                embedding_failures=0,
                latency_ms=int((time.time() - start) * 1000),
            )

        # Embed all chunks in one batch.  Failure degrades to BM25-only.
        vectors: list[list[float] | None] = [None] * len(chunks)
        embed_failures = 0
        if self._embeddings is not None:
            try:
                batch_vectors = await self._embeddings.embed(chunks)
                if len(batch_vectors) == len(chunks):
                    vectors = list(batch_vectors)
                else:
                    embed_failures = len(chunks) - len(batch_vectors)
            except (EmbeddingError, EmbeddingUnavailableError) as exc:
                _log.warning(
                    "rag.embed_failed",
                    collection=collection,
                    error=str(exc)[:200],
                )
                embed_failures = len(chunks)

        doc_id = short_hash(source, title or "", content_hash, length=16)

        async with self._db.write_lock:
            try:
                await conn.execute("BEGIN")
                await conn.execute(
                    """
                    INSERT INTO rag_documents
                        (id, collection, source, kind, title,
                         content_hash, metadata_json, indexed_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        doc_id,
                        collection,
                        source,
                        kind,
                        title,
                        content_hash,
                        json.dumps(doc_metadata),
                        now_iso,
                    ),
                )
                for i, chunk_content in enumerate(chunks):
                    chunk_id = short_hash(doc_id, str(i), length=16)
                    vec = vectors[i]
                    tokens = tokenize(chunk_content)
                    await conn.execute(
                        """
                        INSERT INTO rag_chunks
                            (id, doc_id, collection, content, position,
                             metadata_json, vector, tokens_json)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            chunk_id,
                            doc_id,
                            collection,
                            chunk_content,
                            i,
                            json.dumps(chunk_metadatas[i]),
                            pack_vector(vec) if vec else None,
                            json.dumps(tokens),
                        ),
                    )
                await conn.execute(
                    "UPDATE rag_collections SET updated_at = ? WHERE name = ?",
                    (now_iso, collection),
                )
                await conn.commit()
            except Exception:
                await conn.rollback()
                raise

        async with self._cache_lock:
            self._bm25.pop(collection, None)
            self._chunk_ids_ordered.pop(collection, None)
            self._vector_stores.pop(collection, None)

        _log.info(
            "rag.indexed",
            collection=collection,
            kind=kind,
            chunks=len(chunks),
            embed_failures=embed_failures,
        )
        return IndexResult(
            collection=collection,
            documents_added=1,
            chunks_added=len(chunks),
            duplicates_skipped=0,
            embedding_failures=embed_failures,
            latency_ms=int((time.time() - start) * 1000),
        )

    # ------------------------------------------------------------------
    # Retrieval + optional answer
    # ------------------------------------------------------------------

    async def query(
        self,
        collection: str,
        question: str,
        *,
        k: int = 5,
        answer: bool = True,
    ) -> QueryResult:
        """Hybrid retrieve top-k chunks; optionally generate a grounded answer."""
        start = time.time()

        col_row = await self._get_collection_row(collection)
        if col_row is None:
            raise RAGError(f"collection {collection!r} not found")

        await self._ensure_loaded(collection)

        # ---- BM25 ranking ----
        query_tokens = tokenize(question)
        bm25_index = self._bm25.get(collection)
        chunk_ids = self._chunk_ids_ordered.get(collection, [])

        bm25_ranked: list[tuple[str, float]] = []
        if bm25_index is not None and query_tokens:
            top_bm25 = bm25_index.top_k(query_tokens, k=self._bm25_top_n)
            bm25_ranked = [(chunk_ids[idx], score) for idx, score in top_bm25]

        # ---- Dense ranking ----
        dense_ranked: list[tuple[str, float]] = []
        vs = self._vector_stores.get(collection)
        if self._embeddings is not None and vs is not None and vs.size() > 0:
            try:
                q_vec = await self._embeddings.embed_one(question)
                if q_vec:
                    hits = vs.search(q_vec, k=self._dense_top_n)
                    dense_ranked = [(h.id, h.score) for h in hits]
            except (EmbeddingError, EmbeddingUnavailableError) as exc:
                _log.debug(
                    "rag.query_embed_failed",
                    collection=collection,
                    error=str(exc)[:200],
                )

        # ---- RRF fusion ----
        bm25_ids = [id_ for id_, _ in bm25_ranked]
        dense_ids = [id_ for id_, _ in dense_ranked]
        fused = _rrf([bm25_ids, dense_ids], k=self._rrf_k)

        top_ids = sorted(fused.keys(), key=lambda i: fused[i], reverse=True)[
            : max(1, k)
        ]

        # ---- Fetch chunk + doc details ----
        bm25_map = dict(bm25_ranked)
        dense_map = dict(dense_ranked)
        retrieved: list[RetrievedChunk] = []
        for rank, cid in enumerate(top_ids):
            chunk_row = await self._get_chunk_row(cid)
            if chunk_row is None:
                continue
            doc_row = await self._get_document_row(chunk_row["doc_id"])
            try:
                chunk_meta = (
                    json.loads(chunk_row["metadata_json"])
                    if chunk_row["metadata_json"]
                    else {}
                )
                if not isinstance(chunk_meta, dict):
                    chunk_meta = {}
            except (json.JSONDecodeError, TypeError):
                chunk_meta = {}
            retrieved.append(
                RetrievedChunk(
                    chunk=ChunkInfo(
                        id=chunk_row["id"],
                        doc_id=chunk_row["doc_id"],
                        collection=collection,
                        content=chunk_row["content"],
                        position=int(chunk_row["position"] or 0),
                        metadata=chunk_meta,
                    ),
                    score=round(fused[cid], 5),
                    bm25_score=round(bm25_map.get(cid, 0.0), 4),
                    dense_score=round(dense_map.get(cid, 0.0), 4),
                    rank=rank,
                    doc_source=doc_row["source"] if doc_row else "",
                    doc_title=doc_row["title"] if doc_row else None,
                )
            )

        # ---- Optional answer generation ----
        gen_answer: str | None = None
        tokens_in = 0
        tokens_out = 0
        cost = Decimal("0")
        if answer and retrieved:
            context_parts: list[str] = []
            for i, rc in enumerate(retrieved):
                header = _format_citation(rc)
                context_parts.append(
                    f"[{i + 1}] (from {header}):\n{rc.chunk.content}"
                )
            context = "\n\n".join(context_parts)
            response = await self._pipeline.run(
                prompt=_ANSWER_PROMPT.format(context=context, question=question),
                temperature=0.2,
            )
            gen_answer = response.content.strip()
            tokens_in = response.usage.tokens_in
            tokens_out = response.usage.tokens_out
            cost = response.cost_usd

        return QueryResult(
            query=question,
            collection=collection,
            retrieved=retrieved,
            answer=gen_answer,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost_usd=cost,
            latency_ms=int((time.time() - start) * 1000),
        )

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    async def stats(self, collection: str | None = None) -> dict[str, Any]:
        """Aggregate counters for the RAG MCP tools + dashboard."""
        conn = self._db.conn
        result: dict[str, Any] = {"collections": []}

        if collection is None:
            cols = await self.list_collections()
            for c in cols:
                result["collections"].append(
                    {
                        "name": c.name,
                        "documents": c.document_count,
                        "chunks": c.chunk_count,
                        "embedding_model": c.embedding_model,
                    }
                )
            return result

        col = await self._get_collection_row(collection)
        if col is None:
            raise RAGError(f"collection {collection!r} not found")

        async with conn.execute(
            "SELECT COUNT(*) AS n FROM rag_documents WHERE collection = ?",
            (collection,),
        ) as cur:
            doc_count = int((await cur.fetchone())["n"] or 0)
        async with conn.execute(
            """
            SELECT COUNT(*) AS n,
                   SUM(CASE WHEN vector IS NOT NULL THEN 1 ELSE 0 END) AS with_vector
            FROM rag_chunks WHERE collection = ?
            """,
            (collection,),
        ) as cur:
            row = await cur.fetchone()
        return {
            "name": collection,
            "documents": doc_count,
            "chunks": int(row["n"] or 0),
            "chunks_with_vectors": int(row["with_vector"] or 0),
            "embedding_model": col["embedding_model"],
            "indexed_vectors": (
                self._vector_stores[collection].size()
                if collection in self._vector_stores
                else 0
            ),
        }

    # ==================================================================
    # Internals
    # ==================================================================

    async def _ensure_loaded(self, collection: str) -> None:
        """Build the BM25 + vector caches for a collection on demand."""
        async with self._cache_lock:
            if collection in self._bm25:
                return
            conn = self._db.conn
            async with conn.execute(
                """
                SELECT id, content, vector, tokens_json
                FROM rag_chunks
                WHERE collection = ?
                ORDER BY id
                """,
                (collection,),
            ) as cur:
                rows = await cur.fetchall()

            chunk_ids: list[str] = []
            tokens_corpus: list[list[str]] = []
            vector_entries: list[VectorEntry] = []
            for r in rows:
                chunk_ids.append(r["id"])
                try:
                    toks = json.loads(r["tokens_json"]) if r["tokens_json"] else []
                    if not isinstance(toks, list):
                        toks = []
                except (json.JSONDecodeError, TypeError):
                    toks = []
                tokens_corpus.append([str(t) for t in toks])
                if r["vector"]:
                    try:
                        vec = unpack_vector(r["vector"])
                        vector_entries.append(
                            VectorEntry(
                                id=r["id"],
                                vector=vec,
                                metadata={"content": r["content"][:200]},
                            )
                        )
                    except ValueError:
                        continue

            self._chunk_ids_ordered[collection] = chunk_ids
            self._bm25[collection] = BM25(tokens_corpus)
            # Skip vector-store construction entirely when the collection
            # has no embedded chunks — LanceDB opens a real file handle on
            # instantiation, which we'd rather defer until we actually
            # need it.  The query path already handles ``vs is None``.
            if vector_entries:
                vs = self._build_vector_store(collection)
                await vs.add_many(vector_entries)
                self._vector_stores[collection] = vs

        _log.info(
            "rag.collection_loaded",
            name=collection,
            chunks=len(chunk_ids),
            vectors=len(vector_entries),
            backend=self._vs_backend,
        )

    def _build_vector_store(self, collection: str) -> VectorStore:
        """Instantiate the vector store for ``collection`` per config."""
        return build_vector_store(
            backend=self._vs_backend,
            path=self._vs_path,
            table_name=f"rag_{collection}",
            dim=self._vs_dim,
        )

    async def _get_collection_row(self, name: str) -> Any | None:
        conn = self._db.conn
        async with conn.execute(
            "SELECT * FROM rag_collections WHERE name = ?", (name,)
        ) as cur:
            return await cur.fetchone()

    async def _get_chunk_row(self, chunk_id: str) -> Any | None:
        conn = self._db.conn
        async with conn.execute(
            "SELECT * FROM rag_chunks WHERE id = ?", (chunk_id,)
        ) as cur:
            return await cur.fetchone()

    async def _get_document_row(self, doc_id: str) -> Any | None:
        conn = self._db.conn
        async with conn.execute(
            "SELECT * FROM rag_documents WHERE id = ?", (doc_id,)
        ) as cur:
            return await cur.fetchone()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _format_citation(rc: RetrievedChunk) -> str:
    """Build a citation header from a retrieved chunk's metadata.

    Formats the source with page/function/row hints when the parser
    captured them, so the LLM's citation looks like
    ``mydoc.pdf (page 4)`` or ``main.py (function calculate_tax)``.
    """
    base = rc.doc_title or rc.doc_source or "unknown"
    meta = rc.chunk.metadata or {}
    if "page" in meta:
        return f"{base} (page {meta['page']})"
    if "name" in meta and meta.get("kind") not in (None, "prologue", "block"):
        kind = meta.get("kind", "def")
        return f"{base} ({kind} {meta['name']})"
    if "row_start" in meta and "row_end" in meta:
        return f"{base} (rows {meta['row_start']}\u2013{meta['row_end']})"
    return base


def _guess_embedding_dim(embeddings: EmbeddingService | None) -> int | None:
    """Best-effort dim lookup for the current embedding model.

    The embedding service doesn't advertise dimensions (we can't query
    a local Ollama model for its dim without a round-trip).  For known
    model families we hard-code the standard sizes; unknowns return
    None and the caller falls back to 1536 (OpenAI-standard).
    """
    if embeddings is None:
        return None
    name = (getattr(embeddings, "model", "") or "").lower()
    if not name:
        return None
    if "nomic-embed" in name or "nomic-embed-text" in name:
        return 768
    if "text-embedding-3-small" in name:
        return 1536
    if "text-embedding-3-large" in name:
        return 3072
    if "text-embedding-ada" in name:
        return 1536
    if "all-minilm-l6" in name:
        return 384
    if "all-minilm-l12" in name:
        return 384
    if "all-mpnet" in name:
        return 768
    if "bge-small" in name:
        return 384
    if "bge-base" in name:
        return 768
    if "bge-large" in name:
        return 1024
    if "e5-small" in name:
        return 384
    if "e5-base" in name:
        return 768
    if "e5-large" in name:
        return 1024
    return None


def _rrf(rankings: list[list[str]], *, k: int = 60) -> dict[str, float]:
    """Reciprocal Rank Fusion.

    ``k`` is a smoothing constant.  60 is the value from the original paper
    (Cormack et al. 2009); higher values flatten the score distribution.

    Empty rankings are skipped.  Duplicate ids across rankings accumulate.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    return scores


def _chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Boundary-aware chunking — same algorithm as the compression module.

    Deliberately duplicated (not imported) to keep :mod:`nexus.rag` and
    :mod:`nexus.memory` independent.  When the shared logic grows, extract
    to :mod:`nexus.utils`.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    total_len = len(text)

    while start < total_len:
        end = min(start + chunk_size, total_len)
        if end < total_len:
            search_from = start + chunk_size // 2
            for sep in ("\n\n", "\n", ". ", " "):
                pos = text.rfind(sep, search_from, end)
                if pos != -1:
                    end = pos + len(sep)
                    break

        chunks.append(text[start:end])
        if end >= total_len:
            break
        next_start = end - max(0, overlap)
        start = max(next_start, start + 1)

    return chunks
