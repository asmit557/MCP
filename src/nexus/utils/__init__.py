"""Stateless helper utilities shared across the whole codebase.

Nothing in this package may import from any other ``nexus.*`` sub-package —
utilities sit at the bottom of the import graph.  This is enforced by
convention (and by ``mypy`` catching accidental cycles).
"""

from __future__ import annotations
