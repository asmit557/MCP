"""Vector index abstractions — in-memory + LanceDB backends.

Two implementations share one interface:

* :class:`InMemoryVectorStore` (M2) — pure-Python cosine over a dict.
  Fast at router/cache/memory scale (~10k-100k vectors).  Stateless;
  subsystems reload from SQLite at startup.
* :class:`LanceDBVectorStore` (M4) — persistent column-store, one
  table per instance.  Scales to millions.  Requires the ``[vectors]``
  extra.

:func:`build_vector_store` dispatches based on config; subsystems that
want to opt into LanceDB take a :class:`VectorStore` (union type
alias here) at construction and don't care which backend is behind it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Union

from nexus.vectorstore.memory import (
    InMemoryVectorStore,
    SearchResult,
    VectorEntry,
)
from nexus.vectorstore.utils import (
    cosine_similarity,
    pack_vector,
    unpack_vector,
)

if TYPE_CHECKING:
    from nexus.vectorstore.lancedb import LanceDBVectorStore

VectorStore = Union[InMemoryVectorStore, "LanceDBVectorStore"]
"""The type either backend satisfies.  Duck-typed at runtime — every
callsite in the codebase uses the same method names."""


def build_vector_store(
    *,
    backend: str = "memory",
    path: str | None = None,
    table_name: str | None = None,
    dim: int | None = None,
) -> VectorStore:
    """Construct the requested vector store.

    ``memory`` — returns a fresh :class:`InMemoryVectorStore`; ``path``,
    ``table_name``, ``dim`` are ignored.

    ``lancedb`` — returns a :class:`LanceDBVectorStore`.  ``path`` is
    required (the on-disk directory), and ``table_name`` + ``dim`` must
    be supplied so the table can be created lazily.  Import of the
    LanceDB module is deferred until this branch runs, so a
    ``backend=memory`` install doesn't need LanceDB present.
    """
    if backend == "memory":
        return InMemoryVectorStore()
    if backend == "lancedb":
        if path is None:
            raise ValueError("lancedb backend requires `path`")
        if not table_name:
            raise ValueError("lancedb backend requires `table_name`")
        if dim is None or dim < 1:
            raise ValueError("lancedb backend requires `dim` >= 1")
        # Lazy import — LanceDB may not be installed.
        from nexus.vectorstore.lancedb import LanceDBVectorStore

        return LanceDBVectorStore(
            path=path, table_name=table_name, dim=dim
        )
    raise ValueError(
        f"unknown vector store backend {backend!r} — must be 'memory' or 'lancedb'"
    )


__all__ = [
    "InMemoryVectorStore",
    "SearchResult",
    "VectorEntry",
    "VectorStore",
    "build_vector_store",
    "cosine_similarity",
    "pack_vector",
    "unpack_vector",
]
