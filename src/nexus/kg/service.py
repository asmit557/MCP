"""Knowledge graph service — entities, relations, traversals.

Storage
-------

Two SQLite tables (schema v6) — ``kg_entities`` and ``kg_relations``.
Entities dedup by ``normalized`` (case-folded name); relations dedup by
``(subject_id, predicate, object_id)``.  Foreign keys cascade so
deleting an entity removes every edge touching it.

Graph queries
-------------

Recursive CTEs handle path + subgraph queries in pure SQL — a bounded
DFS with a visited set that terminates cleanly on cycles.  Fine for
M4 scale (10-100k entities); switch to Kuzu / DuckDB PGQ when the
recursion cost dominates.

Graph-augmented RAG (F21)
-------------------------

:meth:`KGService.expand_context` — given a natural-language question,
pull the entities the LLM mentions, walk the graph 1-2 hops, and
return a text blob of related descriptions + relations.  Callers
splice that into a RAG prompt as extra context.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Any

import structlog

from nexus.kg.extractor import (
    ExtractionResult,
    RawEntity,
    RawTriple,
    TripleExtractor,
    _normalise_name,
    _normalise_predicate,
)
from nexus.observability.tracing import utcnow
from nexus.utils.hashing import short_hash

if TYPE_CHECKING:
    from nexus.observability.traces_db import TracesDB
    from nexus.router.pipeline import RouterPipeline

_log = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Entity:
    id: str
    name: str
    kind: str
    description: str | None
    aliases: list[str]
    created_at: datetime
    updated_at: datetime
    source: str | None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Relation:
    id: str
    subject_id: str
    predicate: str
    object_id: str
    weight: float
    source: str | None
    created_at: datetime


@dataclass(frozen=True, slots=True)
class Triple:
    """Denormalised (subject, predicate, object) with entity metadata."""

    subject: Entity
    predicate: str
    object: Entity
    weight: float
    source: str | None


@dataclass(frozen=True, slots=True)
class Neighbour:
    """One hop from a source entity."""

    entity: Entity
    predicate: str
    direction: str  # 'out' or 'in'
    weight: float


@dataclass(frozen=True, slots=True)
class PathResult:
    """Shortest path returned by :meth:`KGService.path_between`."""

    start: Entity
    end: Entity
    triples: list[Triple]
    """Edges along the path, in traversal order."""
    hops: int


@dataclass(frozen=True, slots=True)
class SubgraphResult:
    entities: list[Entity]
    triples: list[Triple]
    root: Entity
    radius: int


@dataclass(frozen=True, slots=True)
class IngestResult:
    """What :meth:`KGService.add_text` returns."""

    entities_added: int
    entities_merged: int
    triples_added: int
    triples_skipped: int
    tokens_in: int
    tokens_out: int
    cost_usd: Decimal
    latency_ms: int


class KGError(Exception):
    """Raised on validation, DB, or extraction failures."""


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


class KGService:
    """SQLite-backed knowledge graph."""

    def __init__(
        self,
        db: "TracesDB",
        pipeline: "RouterPipeline",
        *,
        max_path_hops: int = 4,
        max_subgraph_edges: int = 500,
    ) -> None:
        self._db = db
        self._pipeline = pipeline
        self._extractor = TripleExtractor(pipeline)
        self._max_path_hops = max(1, int(max_path_hops))
        self._max_subgraph_edges = max(1, int(max_subgraph_edges))
        self._write_lock = asyncio.Lock()

    # ==================================================================
    # Ingestion
    # ==================================================================

    async def add_text(
        self,
        text: str,
        *,
        source: str | None = None,
    ) -> IngestResult:
        """Extract entities + relations from ``text`` and persist them."""
        if not text.strip():
            raise KGError("text cannot be empty")
        result = await self._extractor.extract(text)
        added_e, merged_e, added_t, skipped_t = await self._persist_extraction(
            result, source=source
        )
        return IngestResult(
            entities_added=added_e,
            entities_merged=merged_e,
            triples_added=added_t,
            triples_skipped=skipped_t,
            tokens_in=result.tokens_in,
            tokens_out=result.tokens_out,
            cost_usd=result.cost_usd,
            latency_ms=result.latency_ms,
        )

    async def add_entity(
        self,
        name: str,
        *,
        kind: str = "entity",
        description: str | None = None,
        aliases: list[str] | None = None,
        source: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Entity:
        """Insert or merge a single entity.  Idempotent on normalised name."""
        name = name.strip()
        if not name:
            raise KGError("entity name cannot be empty")
        entity_id = await self._upsert_entity(
            name=name,
            kind=kind,
            description=description,
            aliases=aliases or [],
            source=source,
            metadata=metadata or {},
        )
        row = await self._get_entity_row(entity_id)
        assert row is not None  # just inserted
        return _row_to_entity(row)

    async def add_triple(
        self,
        subject: str,
        predicate: str,
        object: str,  # noqa: A002 — natural KG param name
        *,
        weight: float = 1.0,
        source: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Triple:
        """Persist one (s, p, o) triple, creating entity stubs if needed."""
        subject = subject.strip()
        object_ = object.strip()  # noqa: A001
        pred = _normalise_predicate(predicate)
        if not (subject and object_ and pred):
            raise KGError("subject, predicate, and object must all be non-empty")

        subject_id = await self._upsert_entity(name=subject, source=source)
        object_id = await self._upsert_entity(name=object_, source=source)
        relation_id, _ = await self._upsert_relation(
            subject_id=subject_id,
            predicate=pred,
            object_id=object_id,
            weight=weight,
            source=source,
            metadata=metadata or {},
        )
        row = await self._get_relation_row(relation_id)
        assert row is not None
        s = _row_to_entity(await self._get_entity_row(subject_id))
        o = _row_to_entity(await self._get_entity_row(object_id))
        return Triple(
            subject=s,
            predicate=pred,
            object=o,
            weight=float(row["weight"] or 1.0),
            source=row["source"],
        )

    # ==================================================================
    # Reads
    # ==================================================================

    async def get_entity(self, name_or_id: str) -> Entity | None:
        row = await self._resolve_entity_row(name_or_id)
        return _row_to_entity(row) if row else None

    async def list_entities(
        self, *, kind: str | None = None, limit: int = 100
    ) -> list[Entity]:
        conn = self._db.conn
        if kind:
            sql = (
                "SELECT * FROM kg_entities WHERE kind = ? "
                "ORDER BY updated_at DESC LIMIT ?"
            )
            args: tuple[Any, ...] = (kind, limit)
        else:
            sql = "SELECT * FROM kg_entities ORDER BY updated_at DESC LIMIT ?"
            args = (limit,)
        async with conn.execute(sql, args) as cur:
            rows = await cur.fetchall()
        return [_row_to_entity(r) for r in rows]

    async def neighbors(
        self,
        name_or_id: str,
        *,
        direction: str = "both",
        predicate: str | None = None,
        k: int = 20,
    ) -> list[Neighbour]:
        """1-hop neighbours of an entity.

        ``direction``:
        * ``"out"``  — edges where this entity is the subject.
        * ``"in"``   — edges where this entity is the object.
        * ``"both"`` — union, sorted by weight.
        """
        if direction not in ("out", "in", "both"):
            raise KGError(f"unknown direction {direction!r}")
        row = await self._resolve_entity_row(name_or_id)
        if row is None:
            raise KGError(f"entity {name_or_id!r} not found")
        entity_id = row["id"]

        conn = self._db.conn
        clauses: list[str] = []
        params: list[Any] = []
        if direction in ("out", "both"):
            clauses.append(
                "SELECT r.predicate, r.weight, 'out' AS direction, "
                "e.* FROM kg_relations r "
                "JOIN kg_entities e ON e.id = r.object_id "
                "WHERE r.subject_id = ?"
                + (" AND r.predicate = ?" if predicate else "")
            )
            params.append(entity_id)
            if predicate:
                params.append(_normalise_predicate(predicate))
        if direction in ("in", "both"):
            clauses.append(
                "SELECT r.predicate, r.weight, 'in' AS direction, "
                "e.* FROM kg_relations r "
                "JOIN kg_entities e ON e.id = r.subject_id "
                "WHERE r.object_id = ?"
                + (" AND r.predicate = ?" if predicate else "")
            )
            params.append(entity_id)
            if predicate:
                params.append(_normalise_predicate(predicate))

        sql = " UNION ALL ".join(clauses) + " ORDER BY weight DESC LIMIT ?"
        params.append(int(k))

        async with conn.execute(sql, params) as cur:
            rows = await cur.fetchall()
        return [
            Neighbour(
                entity=_row_to_entity(r),
                predicate=r["predicate"],
                direction=r["direction"],
                weight=float(r["weight"] or 1.0),
            )
            for r in rows
        ]

    async def path_between(
        self,
        source: str,
        target: str,
        *,
        max_hops: int | None = None,
    ) -> PathResult | None:
        """Shortest path from ``source`` to ``target`` (undirected).

        Uses a recursive CTE bounded by ``max_hops``.  Returns ``None``
        if no path exists within the bound.
        """
        max_hops = max_hops or self._max_path_hops
        src_row = await self._resolve_entity_row(source)
        dst_row = await self._resolve_entity_row(target)
        if src_row is None or dst_row is None:
            return None

        conn = self._db.conn
        # Bidirectional edges via UNION ALL — swap subject/object so a
        # match on either direction extends the path.
        sql = f"""
        WITH RECURSIVE bfs(node, path, depth) AS (
            SELECT ?, ?, 0
            UNION ALL
            SELECT
                CASE WHEN r.subject_id = b.node THEN r.object_id ELSE r.subject_id END,
                b.path || '>' || r.id,
                b.depth + 1
            FROM kg_relations r
            JOIN bfs b ON (r.subject_id = b.node OR r.object_id = b.node)
            WHERE b.depth < {max_hops}
              AND instr(b.path, r.id) = 0
        )
        SELECT node, path, depth
        FROM bfs
        WHERE node = ?
        ORDER BY depth
        LIMIT 1
        """
        async with conn.execute(
            sql, (src_row["id"], src_row["id"], dst_row["id"])
        ) as cur:
            row = await cur.fetchone()
        if row is None:
            return None
        relation_ids = [rid for rid in row["path"].split(">") if rid]
        triples: list[Triple] = []
        for rid in relation_ids:
            r = await self._get_relation_row(rid)
            if r is None:
                continue
            s = _row_to_entity(await self._get_entity_row(r["subject_id"]))
            o = _row_to_entity(await self._get_entity_row(r["object_id"]))
            triples.append(
                Triple(
                    subject=s,
                    predicate=r["predicate"],
                    object=o,
                    weight=float(r["weight"] or 1.0),
                    source=r["source"],
                )
            )
        return PathResult(
            start=_row_to_entity(src_row),
            end=_row_to_entity(dst_row),
            triples=triples,
            hops=int(row["depth"]),
        )

    async def subgraph(
        self, name_or_id: str, *, radius: int = 2
    ) -> SubgraphResult:
        """Return the n-hop neighbourhood of an entity."""
        if radius < 1:
            raise KGError("radius must be >= 1")
        row = await self._resolve_entity_row(name_or_id)
        if row is None:
            raise KGError(f"entity {name_or_id!r} not found")
        root = _row_to_entity(row)

        visited: dict[str, Entity] = {row["id"]: root}
        edges: dict[str, Triple] = {}
        frontier: set[str] = {row["id"]}

        for _ in range(radius):
            next_frontier: set[str] = set()
            for node_id in frontier:
                async with self._db.conn.execute(
                    "SELECT r.*, "
                    "  s.id AS s_id, s.name AS s_name, s.normalized AS s_normalized, "
                    "  s.kind AS s_kind, s.description AS s_desc, "
                    "  s.aliases_json AS s_aliases, s.created_at AS s_created, "
                    "  s.updated_at AS s_updated, s.source AS s_source, "
                    "  s.metadata_json AS s_meta, "
                    "  o.id AS o_id, o.name AS o_name, o.normalized AS o_normalized, "
                    "  o.kind AS o_kind, o.description AS o_desc, "
                    "  o.aliases_json AS o_aliases, o.created_at AS o_created, "
                    "  o.updated_at AS o_updated, o.source AS o_source, "
                    "  o.metadata_json AS o_meta "
                    "FROM kg_relations r "
                    "JOIN kg_entities s ON s.id = r.subject_id "
                    "JOIN kg_entities o ON o.id = r.object_id "
                    "WHERE r.subject_id = ? OR r.object_id = ? "
                    "LIMIT ?",
                    (node_id, node_id, self._max_subgraph_edges),
                ) as cur:
                    rows = await cur.fetchall()
                for r in rows:
                    if r["id"] in edges:
                        continue
                    subj = _row_to_entity_pref(r, "s_")
                    obj = _row_to_entity_pref(r, "o_")
                    edges[r["id"]] = Triple(
                        subject=subj,
                        predicate=r["predicate"],
                        object=obj,
                        weight=float(r["weight"] or 1.0),
                        source=r["source"],
                    )
                    for e in (subj, obj):
                        if e.id not in visited:
                            visited[e.id] = e
                            next_frontier.add(e.id)
                    if len(edges) >= self._max_subgraph_edges:
                        break
                if len(edges) >= self._max_subgraph_edges:
                    break
            if len(edges) >= self._max_subgraph_edges:
                break
            frontier = next_frontier
            if not frontier:
                break

        return SubgraphResult(
            entities=list(visited.values()),
            triples=list(edges.values()),
            root=root,
            radius=radius,
        )

    async def expand_context(
        self, question: str, *, radius: int = 1, k_entities: int = 4
    ) -> str:
        """Graph-augmented RAG helper.

        Extract entities from ``question``, walk each one out to
        ``radius`` hops, and format the neighbourhood as a text blob
        suitable for splicing into a RAG prompt.  Returns an empty
        string when no known entities are mentioned.
        """
        extraction = await self._extractor.extract(question)
        if not extraction.entities:
            return ""
        blocks: list[str] = []
        seen: set[str] = set()
        for raw in extraction.entities[:k_entities]:
            row = await self._resolve_entity_row(raw.name)
            if row is None or row["id"] in seen:
                continue
            seen.add(row["id"])
            sub = await self.subgraph(row["id"], radius=radius)
            desc = sub.root.description or "(no description on file)"
            lines = [f"Entity: {sub.root.name} ({sub.root.kind}) — {desc}"]
            for t in sub.triples[:12]:
                lines.append(
                    f"  - {t.subject.name} {t.predicate} {t.object.name}"
                )
            blocks.append("\n".join(lines))
        return "\n\n".join(blocks)

    async def stats(self) -> dict[str, Any]:
        conn = self._db.conn
        async with conn.execute("SELECT COUNT(*) AS n FROM kg_entities") as cur:
            row_e = await cur.fetchone()
        async with conn.execute("SELECT COUNT(*) AS n FROM kg_relations") as cur:
            row_r = await cur.fetchone()
        async with conn.execute(
            "SELECT kind, COUNT(*) AS n FROM kg_entities GROUP BY kind"
        ) as cur:
            kind_rows = await cur.fetchall()
        async with conn.execute(
            "SELECT predicate, COUNT(*) AS n FROM kg_relations "
            "GROUP BY predicate ORDER BY n DESC LIMIT 10"
        ) as cur:
            pred_rows = await cur.fetchall()
        return {
            "entities": int(row_e["n"] or 0),
            "relations": int(row_r["n"] or 0),
            "kinds": {r["kind"]: int(r["n"] or 0) for r in kind_rows},
            "top_predicates": [
                {"predicate": r["predicate"], "count": int(r["n"] or 0)}
                for r in pred_rows
            ],
        }

    async def delete_entity(self, name_or_id: str) -> bool:
        row = await self._resolve_entity_row(name_or_id)
        if row is None:
            return False
        conn = self._db.conn
        async with self._write_lock, self._db.write_lock:
            await conn.execute(
                "DELETE FROM kg_entities WHERE id = ?", (row["id"],)
            )
            await conn.commit()
        _log.info("kg.entity_deleted", id=row["id"], name=row["name"])
        return True

    # ==================================================================
    # Internals
    # ==================================================================

    async def _persist_extraction(
        self,
        result: ExtractionResult,
        *,
        source: str | None,
    ) -> tuple[int, int, int, int]:
        added_e = 0
        merged_e = 0
        added_t = 0
        skipped_t = 0

        # Map raw names → persisted ids (case-insensitive).
        name_to_id: dict[str, str] = {}
        for ent in result.entities:
            existed = await self._get_by_normalised(_normalise_name(ent.name))
            entity_id = await self._upsert_entity(
                name=ent.name,
                kind=ent.kind,
                description=ent.description,
                source=source,
            )
            if existed:
                merged_e += 1
            else:
                added_e += 1
            name_to_id[_normalise_name(ent.name)] = entity_id

        for tr in result.triples:
            s_norm = _normalise_name(tr.subject)
            o_norm = _normalise_name(tr.object)
            s_id = name_to_id.get(s_norm)
            o_id = name_to_id.get(o_norm)
            if not (s_id and o_id):
                skipped_t += 1
                continue
            try:
                _, was_new = await self._upsert_relation(
                    subject_id=s_id,
                    predicate=tr.predicate,
                    object_id=o_id,
                    weight=1.0,
                    source=source,
                    metadata={},
                )
                if was_new:
                    added_t += 1
                else:
                    skipped_t += 1
            except Exception as exc:  # noqa: BLE001
                _log.warning("kg.persist_relation_failed", error=str(exc)[:200])
                skipped_t += 1
        return added_e, merged_e, added_t, skipped_t

    async def _upsert_entity(
        self,
        *,
        name: str,
        kind: str = "entity",
        description: str | None = None,
        aliases: list[str] | None = None,
        source: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        norm = _normalise_name(name)
        if not norm:
            raise KGError("entity name normalises to empty")
        conn = self._db.conn
        existing = await self._get_by_normalised(norm)
        now_iso = utcnow().isoformat()

        if existing is not None:
            # Merge non-null fields; don't clobber a good description with None.
            updates: dict[str, Any] = {"updated_at": now_iso}
            if description and not existing["description"]:
                updates["description"] = description
            if kind and existing["kind"] == "other" and kind != "other":
                updates["kind"] = kind
            if aliases:
                merged_aliases = _merge_aliases(existing["aliases_json"], aliases)
                updates["aliases_json"] = json.dumps(merged_aliases)
            if source and not existing["source"]:
                updates["source"] = source
            if len(updates) > 1:
                assignments = ", ".join(f"{k} = ?" for k in updates)
                args = list(updates.values()) + [existing["id"]]
                async with self._write_lock, self._db.write_lock:
                    await conn.execute(
                        f"UPDATE kg_entities SET {assignments} WHERE id = ?",
                        args,
                    )
                    await conn.commit()
            return existing["id"]

        entity_id = short_hash(norm, kind, length=16)
        async with self._write_lock, self._db.write_lock:
            await conn.execute(
                """
                INSERT OR IGNORE INTO kg_entities (
                    id, name, normalized, kind, description, aliases_json,
                    created_at, updated_at, source, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entity_id,
                    name,
                    norm,
                    kind,
                    description,
                    json.dumps(aliases or []),
                    now_iso,
                    now_iso,
                    source,
                    json.dumps(metadata or {}),
                ),
            )
            await conn.commit()
        # Race: another writer inserted under the same normalized name
        # first.  Resolve back to whatever's now in the DB.
        row = await self._get_by_normalised(norm)
        assert row is not None
        return row["id"]

    async def _upsert_relation(
        self,
        *,
        subject_id: str,
        predicate: str,
        object_id: str,
        weight: float,
        source: str | None,
        metadata: dict[str, Any],
    ) -> tuple[str, bool]:
        """Return ``(rel_id, was_inserted)``.

        ``was_inserted`` is False when the ``(subject, predicate, object)``
        triple already existed — used by callers to distinguish
        ``triples_added`` from ``triples_skipped``.
        """
        pred = _normalise_predicate(predicate)
        rel_id = short_hash(subject_id, pred, object_id, length=16)
        now_iso = utcnow().isoformat()
        conn = self._db.conn
        async with self._write_lock, self._db.write_lock:
            cur = await conn.execute(
                """
                INSERT OR IGNORE INTO kg_relations (
                    id, subject_id, predicate, object_id, weight,
                    source, created_at, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rel_id,
                    subject_id,
                    pred,
                    object_id,
                    weight,
                    source,
                    now_iso,
                    json.dumps(metadata or {}),
                ),
            )
            was_inserted = (cur.rowcount or 0) > 0
            await conn.commit()
        return rel_id, was_inserted

    async def _resolve_entity_row(self, name_or_id: str) -> Any | None:
        row = await self._get_entity_row(name_or_id)
        if row is not None:
            return row
        return await self._get_by_normalised(_normalise_name(name_or_id))

    async def _get_entity_row(self, entity_id: str) -> Any | None:
        conn = self._db.conn
        async with conn.execute(
            "SELECT * FROM kg_entities WHERE id = ?", (entity_id,)
        ) as cur:
            return await cur.fetchone()

    async def _get_by_normalised(self, norm: str) -> Any | None:
        conn = self._db.conn
        async with conn.execute(
            "SELECT * FROM kg_entities WHERE normalized = ?", (norm,)
        ) as cur:
            return await cur.fetchone()

    async def _get_relation_row(self, rel_id: str) -> Any | None:
        conn = self._db.conn
        async with conn.execute(
            "SELECT * FROM kg_relations WHERE id = ?", (rel_id,)
        ) as cur:
            return await cur.fetchone()


# ---------------------------------------------------------------------------
# Row helpers
# ---------------------------------------------------------------------------


def _row_to_entity(row: Any) -> Entity:
    try:
        aliases = json.loads(row["aliases_json"]) if row["aliases_json"] else []
        if not isinstance(aliases, list):
            aliases = []
    except (json.JSONDecodeError, TypeError):
        aliases = []
    try:
        meta = json.loads(row["metadata_json"]) if row["metadata_json"] else {}
        if not isinstance(meta, dict):
            meta = {}
    except (json.JSONDecodeError, TypeError):
        meta = {}
    return Entity(
        id=row["id"],
        name=row["name"],
        kind=row["kind"] or "entity",
        description=row["description"],
        aliases=[str(a) for a in aliases],
        created_at=datetime.fromisoformat(row["created_at"]),
        updated_at=datetime.fromisoformat(row["updated_at"]),
        source=row["source"],
        metadata=meta,
    )


def _row_to_entity_pref(row: Any, prefix: str) -> Entity:
    """Reconstruct an :class:`Entity` from a row using aliased columns."""
    try:
        aliases_raw = row[f"{prefix}aliases"]
        aliases = json.loads(aliases_raw) if aliases_raw else []
        if not isinstance(aliases, list):
            aliases = []
    except (json.JSONDecodeError, TypeError, KeyError):
        aliases = []
    try:
        meta_raw = row[f"{prefix}meta"]
        meta = json.loads(meta_raw) if meta_raw else {}
        if not isinstance(meta, dict):
            meta = {}
    except (json.JSONDecodeError, TypeError, KeyError):
        meta = {}
    return Entity(
        id=row[f"{prefix}id"],
        name=row[f"{prefix}name"],
        kind=row[f"{prefix}kind"] or "entity",
        description=row[f"{prefix}desc"],
        aliases=[str(a) for a in aliases],
        created_at=datetime.fromisoformat(row[f"{prefix}created"]),
        updated_at=datetime.fromisoformat(row[f"{prefix}updated"]),
        source=row[f"{prefix}source"],
        metadata=meta,
    )


def _merge_aliases(existing_json: str | None, new: list[str]) -> list[str]:
    try:
        current = json.loads(existing_json) if existing_json else []
        if not isinstance(current, list):
            current = []
    except (json.JSONDecodeError, TypeError):
        current = []
    seen: set[str] = {a.strip().casefold() for a in current if isinstance(a, str)}
    merged = [str(a) for a in current]
    for a in new:
        if not isinstance(a, str) or not a.strip():
            continue
        key = a.strip().casefold()
        if key in seen:
            continue
        seen.add(key)
        merged.append(a.strip())
    return merged
