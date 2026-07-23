"""Prompt-persona library (M5).

A **persona** is a versioned bundle of prompt engineering: a name, a
system prompt, optional model/temperature hints, optional few-shot
examples, and tags for discovery.  Personas plug into any subsystem
that takes a system prompt — sessions, delegate workers, debate
panelists, one-shot pipeline calls.

Versioning
----------

Every edit spawns a new :class:`PersonaVersion` row; the parent
:class:`Persona` tracks the ``current_version`` pointer.  Older
versions stay queryable so users can diff or roll back.  Rollback is
just ``update()`` with the older version's content — history keeps
growing forward.

Import / export
---------------

Personas serialise cleanly to YAML / JSON via
:meth:`PersonaService.export_yaml` / :meth:`import_yaml`.  Shareable,
diff-friendly, and the wire format for a future Marketplace.

Public surface
--------------

* :class:`PersonaService` — top-level API.
* :class:`Persona`, :class:`PersonaVersion` — records.
* :class:`PersonaError` — validation / lookup / IO failures.
* :data:`BUILTIN_PERSONAS` — the seed library (reviewer, teacher, etc).
"""

from __future__ import annotations

from nexus.personas.library import BUILTIN_PERSONAS
from nexus.personas.service import (
    Persona,
    PersonaError,
    PersonaService,
    PersonaVersion,
)

__all__ = [
    "BUILTIN_PERSONAS",
    "Persona",
    "PersonaError",
    "PersonaService",
    "PersonaVersion",
]
