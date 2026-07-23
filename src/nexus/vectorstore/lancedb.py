"""LanceDB-backed vector store.

Same interface as :class:`InMemoryVectorStore` — swap-in replacement for
subsystems that outgrow the in-memory ceiling (roughly 100k vectors).
Persists to disk under ``<path>/<table_name>.lance``; survives process
restarts without a separate load step.

Interface parity
----------------

Nexus subsystems use these :class:`InMemoryVectorStore` methods; every
one is implemented here with matching signatures:

* :meth:`add`, :meth:`add_many` — insert / upsert.
* :meth:`remove`, :meth:`clear` — delete by id / everything.
* :meth:`size`, :meth:`contains`, :meth:`get`, :meth:`all_ids` — reads.
* :meth:`search` — cosine top-k, with optional threshold + filter_fn.

Concurrency
-----------

LanceDB's Python client is synchronous.  Every method that touches the
store is wrapped in :func:`asyncio.to_thread` so the event loop stays
responsive.  An :class:`asyncio.Lock` serialises writes because LanceDB
tables aren't safe for concurrent writers within one process.  Reads
are not locked — LanceDB uses a copy-on-write column store so a read is
always consistent with the last committed snapshot.

Metric
------

We use cosine similarity (metric ``cosine``) throughout to match the
in-memory store.  LanceDB reports distances as ``1 - cosine``, so we
invert on the way out to return ``score`` in ``[0, 1]`` (higher =
better) — same semantic as the in-memory store.

Optional dependency
-------------------

``lancedb`` is not required to import this module — construction
raises :class:`RuntimeError` with an install hint if it's missing.
This lets ``nexus.vectorstore`` remain importable in minimal installs.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Callable

import structlog

from nexus.vectorstore.memory import SearchResult, VectorEntry

_log = structlog.get_logger(__name__)


class LanceDBVectorStore:
    """Persistent cosine-similarity vector index over LanceDB.

    One instance == one LanceDB table.  Callers create separate stores
    for separate namespaces (per-collection RAG, per-user memory, etc).
    """

    def __init__(
        self,
        *,
        path: str | Path,
        table_name: str,
        dim: int,
        create_if_missing: bool = True,
    ) -> None:
        try:
            import lancedb  # type: ignore[import-not-found]  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "LanceDB is not installed.  Install with "
                '`pip install "nexus-mcp[vectors]"` or `pip install lancedb`.'
            ) from exc
        self._path = str(Path(path).expanduser())
        self._table_name = _sanitise_table_name(table_name)
        self._dim = int(dim)
        if self._dim < 1:
            raise ValueError("dim must be >= 1")
        self._create_if_missing = create_if_missing
        self._write_lock = asyncio.Lock()
        self._table: Any | None = None
        self._db: Any | None = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def open(self) -> None:
        """Idempotent — creates the table on first call."""
        if self._table is not None:
            return

        def _connect() -> tuple[Any, Any]:
            import lancedb  # type: ignore[import-not-found]

            db = lancedb.connect(self._path)
            existing = set(db.table_names())
            if self._table_name in existing:
                return db, db.open_table(self._table_name)
            if not self._create_if_missing:
                raise RuntimeError(
                    f"lancedb table {self._table_name!r} not found under {self._path!r}"
                )
            # Create with a seed row that matches the schema, then delete
            # it.  This is more portable than hand-crafting a pyarrow
            # schema across LanceDB releases whose type helpers have
            # shifted between 0.4-0.10+.
            seed = [
                {
                    "id": "__seed__",
                    "vector": [0.0] * self._dim,
                    "metadata_json": "{}",
                }
            ]
            tbl = db.create_table(self._table_name, data=seed)
            tbl.delete("id = '__seed__'")
            return db, tbl

        self._db, self._table = await asyncio.to_thread(_connect)

    async def close(self) -> None:
        # LanceDB's Python API doesn't expose an explicit close — dropping
        # references is enough for the file handles it holds internally.
        self._table = None
        self._db = None

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    async def add(
        self,
        id: str,
        vector: list[float],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Insert or upsert one entry.  ID collisions replace silently."""
        await self.add_many([VectorEntry(id=id, vector=vector, metadata=metadata or {})])

    async def add_many(self, entries: list[VectorEntry]) -> None:
        if not entries:
            return
        await self.open()
        records = [
            {
                "id": e.id,
                "vector": _pad_or_truncate(e.vector, self._dim),
                "metadata_json": json.dumps(e.metadata or {}),
            }
            for e in entries
        ]
        ids = [e.id for e in entries]

        def _write() -> None:
            # Emulate upsert: delete any prior rows with these ids, then
            # append.  LanceDB 0.11+ has merge_insert but we avoid the
            # version dependency.
            id_list = ", ".join(f"'{_escape_sql(i)}'" for i in ids)
            self._table.delete(f"id IN ({id_list})")
            self._table.add(records)

        async with self._write_lock:
            await asyncio.to_thread(_write)

    async def remove(self, id: str) -> bool:
        await self.open()
        escaped = _escape_sql(id)

        def _delete() -> bool:
            before = self._table.count_rows()
            self._table.delete(f"id = '{escaped}'")
            return self._table.count_rows() < before

        async with self._write_lock:
            return await asyncio.to_thread(_delete)

    async def clear(self) -> int:
        await self.open()

        def _clear() -> int:
            n = self._table.count_rows()
            # ``delete("true")`` clears everything on LanceDB's SQL grammar.
            self._table.delete("true")
            return n

        async with self._write_lock:
            return await asyncio.to_thread(_clear)

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def size(self) -> int:
        """Row count.  Blocks the event loop briefly (single LanceDB call)."""
        if self._table is None:
            return 0
        try:
            return int(self._table.count_rows())
        except Exception:  # noqa: BLE001
            return 0

    def contains(self, id: str) -> bool:
        return self.get(id) is not None

    def get(self, id: str) -> VectorEntry | None:
        if self._table is None:
            return None
        try:
            rows = (
                self._table.search()
                .where(f"id = '{_escape_sql(id)}'")
                .limit(1)
                .to_list()
            )
        except Exception:  # noqa: BLE001
            return None
        if not rows:
            return None
        r = rows[0]
        return _row_to_entry(r)

    def all_ids(self) -> list[str]:
        if self._table is None:
            return []
        try:
            rows = self._table.search().select(["id"]).to_list()
        except Exception:  # noqa: BLE001
            return []
        return [str(r["id"]) for r in rows if r.get("id")]

    def search(
        self,
        query: list[float],
        *,
        k: int = 10,
        threshold: float | None = None,
        filter_fn: "Callable[[VectorEntry], bool] | None" = None,
    ) -> list[SearchResult]:
        """Cosine top-``k``.  Same semantics as :class:`InMemoryVectorStore`.

        ``filter_fn`` is honoured by over-fetching ``k * 5`` results and
        pruning in Python — LanceDB can filter by SQL ``where`` but our
        callers pass arbitrary Python predicates.  For heavy filter
        workloads, use LanceDB's native ``.where()`` directly via
        :meth:`raw_search`.
        """
        if self._table is None or not query:
            return []
        if k < 1:
            return []
        query_vec = _pad_or_truncate(query, self._dim)
        limit = k if filter_fn is None else max(k * 5, 20)
        try:
            rows = (
                self._table.search(query_vec)
                .metric("cosine")
                .limit(limit)
                .to_list()
            )
        except Exception as exc:  # noqa: BLE001
            _log.warning("lancedb.search_failed", error=str(exc)[:200])
            return []

        results: list[SearchResult] = []
        for r in rows:
            # LanceDB returns _distance; cosine distance = 1 - similarity.
            distance = r.get("_distance")
            if distance is None:
                continue
            score = 1.0 - float(distance)
            if threshold is not None and score < threshold:
                continue
            entry = _row_to_entry(r)
            if filter_fn is not None and not filter_fn(entry):
                continue
            results.append(
                SearchResult(id=entry.id, score=score, metadata=entry.metadata)
            )
            if len(results) >= k:
                break
        return results


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _pad_or_truncate(vec: list[float], dim: int) -> list[float]:
    """Force a vector to the store's dimension.

    Truncates when longer, zero-pads when shorter.  Dimension mismatches
    at this layer usually mean the caller changed embedding models
    mid-flight; we log at the subsystem level, not here.
    """
    if len(vec) == dim:
        return [float(x) for x in vec]
    if len(vec) > dim:
        return [float(x) for x in vec[:dim]]
    return [float(x) for x in vec] + [0.0] * (dim - len(vec))


def _row_to_entry(row: dict[str, Any]) -> VectorEntry:
    """Reverse of the record dict written by :meth:`add_many`."""
    raw_meta = row.get("metadata_json")
    if isinstance(raw_meta, str) and raw_meta:
        try:
            meta = json.loads(raw_meta)
            if not isinstance(meta, dict):
                meta = {}
        except json.JSONDecodeError:
            meta = {}
    else:
        meta = {}
    vector_raw = row.get("vector") or []
    vector = [float(v) for v in vector_raw]
    return VectorEntry(id=str(row.get("id", "")), vector=vector, metadata=meta)


def _escape_sql(value: str) -> str:
    """Single-quote-escape a value for embedding into a LanceDB SQL filter."""
    return value.replace("'", "''")


def _sanitise_table_name(name: str) -> str:
    """LanceDB accepts alphanumerics + ``-`` / ``_`` in table names."""
    import re

    sanitised = re.sub(r"[^A-Za-z0-9_\-]", "_", name)
    if not sanitised:
        raise ValueError("table name is empty after sanitisation")
    return sanitised
