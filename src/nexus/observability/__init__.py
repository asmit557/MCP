"""Observability subsystem — SQLite persistence, tracing, structured logging.

The public surface is small on purpose:

* :func:`configure_logging` — call once at startup to wire structlog.
* :class:`TracesDB` + :func:`get_traces_db` — the SQLite backbone.
* :func:`trace` — async context manager wrapping every tool call.
* :func:`current_trace` — retrieve the trace currently in scope (for callers
  deeper in the stack to attach data).
* :class:`Trace`, :class:`BackendCall`, :class:`GuardrailResult`,
  :class:`CacheLookupResult` — the record types the DB stores.
"""

from __future__ import annotations

from nexus.observability.logging import configure_logging
from nexus.observability.traces_db import TracesDB, get_traces_db, set_traces_db
from nexus.observability.tracing import (
    BackendCall,
    CacheLookupResult,
    GuardrailResult,
    Trace,
    TraceScope,
    current_trace,
    trace,
    utcnow,
)

__all__ = [
    "BackendCall",
    "CacheLookupResult",
    "GuardrailResult",
    "Trace",
    "TraceScope",
    "TracesDB",
    "configure_logging",
    "current_trace",
    "get_traces_db",
    "set_traces_db",
    "trace",
    "utcnow",
]
