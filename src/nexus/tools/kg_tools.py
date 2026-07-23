"""Knowledge graph MCP tools (F22).

Covers ingestion (LLM triple extraction + manual triple add), entity
lookups, 1-hop neighbours, shortest paths, n-hop subgraphs, and the
graph-augmented RAG helper (:meth:`KGService.expand_context`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from nexus.kg import KGError
from nexus.observability import trace

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from nexus.server import NexusApp


def register(mcp: "FastMCP", app: "NexusApp") -> None:
    """Register KG tools."""

    @mcp.tool()
    async def kg_extract_from_text(
        text: str, source: str | None = None
    ) -> dict[str, Any]:
        """LLM-extract entities + relations from ``text`` and persist them.

        Idempotent on normalised entity name and on ``(subject, predicate,
        object)`` — re-running on the same text is safe.  Returns counts
        plus token usage.
        """
        async with trace(
            "kg_extract_from_text", {"chars": len(text), "source": source}
        ) as tr:
            if app.kg is None:
                out: dict[str, Any] = {"error": "kg disabled"}
                tr.output = out
                return out
            try:
                result = await app.kg.add_text(text, source=source)
            except KGError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = {
                "entities_added": result.entities_added,
                "entities_merged": result.entities_merged,
                "triples_added": result.triples_added,
                "triples_skipped": result.triples_skipped,
                "tokens_in": result.tokens_in,
                "tokens_out": result.tokens_out,
                "cost_usd": str(result.cost_usd),
                "latency_ms": result.latency_ms,
            }
            tr.output = out
            return out

    @mcp.tool()
    async def kg_add_triple(
        subject: str,
        predicate: str,
        object: str,  # noqa: A002
        weight: float = 1.0,
        source: str | None = None,
    ) -> dict[str, Any]:
        """Insert one ``(subject, predicate, object)`` edge.

        Entity stubs are created if the subject or object don't already
        exist.  Predicate is normalised to snake_case internally.
        """
        async with trace(
            "kg_add_triple",
            {"subject": subject[:40], "predicate": predicate, "object": object[:40]},
        ) as tr:
            if app.kg is None:
                out: dict[str, Any] = {"error": "kg disabled"}
                tr.output = out
                return out
            try:
                triple = await app.kg.add_triple(
                    subject, predicate, object, weight=weight, source=source
                )
            except KGError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = {
                "subject": _entity_dict(triple.subject),
                "predicate": triple.predicate,
                "object": _entity_dict(triple.object),
                "weight": triple.weight,
                "source": triple.source,
            }
            tr.output = out
            return out

    @mcp.tool()
    async def kg_get_entity(name_or_id: str) -> dict[str, Any]:
        """Look up one entity by name or id.  ``None`` if not found."""
        async with trace("kg_get_entity", {"key": name_or_id}) as tr:
            if app.kg is None:
                out: dict[str, Any] = {"error": "kg disabled"}
                tr.output = out
                return out
            entity = await app.kg.get_entity(name_or_id)
            out = {"entity": _entity_dict(entity) if entity else None}
            tr.output = out
            return out

    @mcp.tool()
    async def kg_list_entities(
        kind: str | None = None, limit: int = 100
    ) -> dict[str, Any]:
        """List entities, optionally filtered by ``kind``, newest first."""
        async with trace("kg_list_entities", {"kind": kind, "limit": limit}) as tr:
            if app.kg is None:
                out: dict[str, Any] = {"error": "kg disabled"}
                tr.output = out
                return out
            entities = await app.kg.list_entities(kind=kind, limit=limit)
            out = {"entities": [_entity_dict(e) for e in entities]}
            tr.output = out
            return out

    @mcp.tool()
    async def kg_neighbors(
        name_or_id: str,
        direction: str = "both",
        predicate: str | None = None,
        k: int = 20,
    ) -> dict[str, Any]:
        """1-hop neighbours of an entity.

        ``direction``: ``"out"`` (this entity is the subject), ``"in"``
        (this entity is the object), or ``"both"`` (default).  Optional
        ``predicate`` filters to edges with that predicate.
        """
        async with trace(
            "kg_neighbors",
            {"entity": name_or_id, "direction": direction, "k": k},
        ) as tr:
            if app.kg is None:
                out: dict[str, Any] = {"error": "kg disabled"}
                tr.output = out
                return out
            try:
                neighbors = await app.kg.neighbors(
                    name_or_id,
                    direction=direction,
                    predicate=predicate,
                    k=k,
                )
            except KGError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = {
                "neighbors": [
                    {
                        "entity": _entity_dict(n.entity),
                        "predicate": n.predicate,
                        "direction": n.direction,
                        "weight": n.weight,
                    }
                    for n in neighbors
                ]
            }
            tr.output = out
            return out

    @mcp.tool()
    async def kg_path(
        source: str, target: str, max_hops: int = 4
    ) -> dict[str, Any]:
        """Shortest path from ``source`` to ``target`` (undirected).

        Returns ``{"path": null}`` when no path exists within ``max_hops``.
        """
        async with trace(
            "kg_path",
            {"source": source, "target": target, "max_hops": max_hops},
        ) as tr:
            if app.kg is None:
                out: dict[str, Any] = {"error": "kg disabled"}
                tr.output = out
                return out
            result = await app.kg.path_between(source, target, max_hops=max_hops)
            if result is None:
                out = {"path": None}
            else:
                out = {
                    "path": {
                        "start": _entity_dict(result.start),
                        "end": _entity_dict(result.end),
                        "hops": result.hops,
                        "triples": [_triple_dict(t) for t in result.triples],
                    }
                }
            tr.output = out
            return out

    @mcp.tool()
    async def kg_subgraph(
        name_or_id: str, radius: int = 2
    ) -> dict[str, Any]:
        """N-hop neighbourhood of an entity.

        Bounded by ``config.kg`` (500 edges by default) so deeply-connected
        entities don't explode the response.
        """
        async with trace(
            "kg_subgraph", {"entity": name_or_id, "radius": radius}
        ) as tr:
            if app.kg is None:
                out: dict[str, Any] = {"error": "kg disabled"}
                tr.output = out
                return out
            try:
                result = await app.kg.subgraph(name_or_id, radius=radius)
            except KGError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = {
                "root": _entity_dict(result.root),
                "radius": result.radius,
                "entities": [_entity_dict(e) for e in result.entities],
                "triples": [_triple_dict(t) for t in result.triples],
            }
            tr.output = out
            return out

    @mcp.tool()
    async def kg_expand_context(
        question: str, radius: int = 1, k_entities: int = 4
    ) -> dict[str, Any]:
        """Graph-augmented RAG (F21): return entity + relation context
        for the entities mentioned in ``question``.

        Format is a plain-text block ready for splicing into a RAG
        prompt.  Empty when the question mentions no known entities.
        """
        async with trace(
            "kg_expand_context",
            {"question": question[:120], "radius": radius},
        ) as tr:
            if app.kg is None:
                out: dict[str, Any] = {"error": "kg disabled"}
                tr.output = out
                return out
            context = await app.kg.expand_context(
                question, radius=radius, k_entities=k_entities
            )
            out = {"context": context}
            tr.output = out
            return out

    @mcp.tool()
    async def kg_delete_entity(name_or_id: str) -> dict[str, Any]:
        """Delete an entity and every edge touching it (cascade)."""
        async with trace("kg_delete_entity", {"key": name_or_id}) as tr:
            if app.kg is None:
                out: dict[str, Any] = {"error": "kg disabled"}
                tr.output = out
                return out
            ok = await app.kg.delete_entity(name_or_id)
            out = {"deleted": ok}
            tr.output = out
            return out

    @mcp.tool()
    async def kg_stats() -> dict[str, Any]:
        """Entity + relation counters, plus top predicates."""
        async with trace("kg_stats", {}) as tr:
            if app.kg is None:
                out: dict[str, Any] = {"error": "kg disabled"}
                tr.output = out
                return out
            out = await app.kg.stats()
            tr.output = out
            return out


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------


def _entity_dict(e: Any) -> dict[str, Any]:
    return {
        "id": e.id,
        "name": e.name,
        "kind": e.kind,
        "description": e.description,
        "aliases": e.aliases,
        "source": e.source,
        "created_at": e.created_at.isoformat(),
        "updated_at": e.updated_at.isoformat(),
    }


def _triple_dict(t: Any) -> dict[str, Any]:
    return {
        "subject": _entity_dict(t.subject),
        "predicate": t.predicate,
        "object": _entity_dict(t.object),
        "weight": t.weight,
        "source": t.source,
    }
