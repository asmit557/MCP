"""Knowledge graph (F19-F22).

A lightweight entity + relation store built on SQLite.  Enough to power
graph-augmented RAG (F21) and simple entity-centric queries without a
dedicated graph database.

Public surface:

* :class:`KGService` — the operational front-end.  Add text and let the
  LLM extract triples; add triples directly; query 1-hop neighbours,
  n-hop subgraphs, and shortest paths between entities.
* :class:`Entity`, :class:`Relation`, :class:`Triple`,
  :class:`ExtractionResult`, :class:`PathResult`, :class:`Neighbour`,
  :class:`SubgraphResult` — result records.
* :class:`KGError` — raised on validation / DB / extraction failures.

Path queries use SQLite's recursive CTEs — no external graph engine
required.  A future :mod:`nexus.kg.kuzu` backend can plug in later for
million-edge workloads; for M4 scale (~100k entities / ~1M relations)
the SQLite path is fast enough.
"""

from __future__ import annotations

from nexus.kg.extractor import ExtractionResult, TripleExtractor
from nexus.kg.service import (
    Entity,
    KGError,
    KGService,
    Neighbour,
    PathResult,
    Relation,
    SubgraphResult,
    Triple,
)

__all__ = [
    "Entity",
    "ExtractionResult",
    "KGError",
    "KGService",
    "Neighbour",
    "PathResult",
    "Relation",
    "SubgraphResult",
    "Triple",
    "TripleExtractor",
]
