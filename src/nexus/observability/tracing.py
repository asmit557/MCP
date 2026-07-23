"""Trace records + the context manager that wraps every tool call.

Every MCP tool invocation in Nexus is wrapped in a :class:`TraceScope`.  The
scope creates a :class:`Trace` on entry, exposes it via a
``contextvars.ContextVar`` so deeper layers (backends, guardrails, router)
can attach data without threading a reference, and persists everything on
exit.

The persistence side lives in :mod:`nexus.observability.traces_db`; this
module deals only with the *shape* of a trace and the async scope machinery.

Data model summary
------------------
* :class:`Trace` — one row in the ``traces`` table.  Owns lists of child
  records (backend_calls, guardrail_results, one cache lookup, one route
  decision).
* :class:`BackendCall` — one row in ``backend_calls``.  Recorded when a
  backend adapter finishes generating.
* :class:`GuardrailResult` — one row in ``guardrail_results``.  Recorded by
  each guardrail rule.
* :class:`CacheLookupResult` — inline field on the trace (no separate table).

All datetimes are UTC.  All monetary amounts are :class:`~decimal.Decimal`.
"""

from __future__ import annotations

import contextvars
import os
from datetime import datetime, timezone
from decimal import Decimal
from typing import TYPE_CHECKING, Any, Literal

import structlog
from pydantic import BaseModel, ConfigDict, Field

from nexus.utils.hashing import short_hash

if TYPE_CHECKING:
    from types import TracebackType

    from nexus.observability.traces_db import TracesDB

_log = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Time
# ---------------------------------------------------------------------------


def utcnow() -> datetime:
    """Timezone-aware UTC now — the *only* clock function Nexus should call.

    Enforced by convention.  ``datetime.utcnow()`` is deprecated in 3.12+ and
    returns a naive datetime that silently drops timezone info; forbidden.
    """
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Record types
# ---------------------------------------------------------------------------


class BackendCall(BaseModel):
    """One completed generation from a single backend.

    A single trace may contain multiple backend calls: cascades escalate
    across tiers, ensembles fan out to N models, retries reuse the same
    backend more than once.
    """

    call_id: str
    backend: str
    """Provider slug: ``"ollama"``, ``"openai"``, etc."""
    model: str
    """Provider-qualified name: ``"ollama/llama3.1:8b"``."""
    started_at: datetime
    ended_at: datetime | None = None
    latency_ms: int | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: Decimal = Decimal("0")
    cached: bool = False
    status: Literal["success", "error", "cancelled"] = "success"
    error: str | None = None
    # Summaries not full payloads — keeps DB rows bounded.  Full request /
    # response can be reconstructed from the trace's ``input`` field.
    request_summary: dict[str, Any] = Field(default_factory=dict)
    response_summary: dict[str, Any] = Field(default_factory=dict)

    model_config = ConfigDict(arbitrary_types_allowed=True)


class GuardrailResult(BaseModel):
    """The outcome of one guardrail rule on the current trace."""

    guardrail_name: str
    stage: Literal["input", "output"]
    passed: bool
    action: Literal["allow", "block", "mask", "warn", "revise", "log"]
    findings: list[dict[str, Any]] = Field(default_factory=list)
    """Per-finding details — e.g. ``[{"kind": "PII.EMAIL", "start": 12, "end": 25}]``."""
    reason: str | None = None
    modified_content: str | None = None
    """Present when the rule masked or revised content."""


class CacheLookupResult(BaseModel):
    """Result of consulting the cache for this trace.

    Attached as an inline field on the trace, not its own table — every trace
    has exactly one cache lookup (or none, when caching is disabled for the
    task type).
    """

    hit: bool = False
    layer: Literal["exact", "semantic", "miss"] = "miss"
    similarity: float | None = None
    """Only populated for semantic hits."""
    cache_id: str | None = None


class Trace(BaseModel):
    """One MCP tool invocation, from receipt to response.

    Populated in stages:

    1. Constructor sets ``trace_id``, ``tool``, ``started_at``, ``input``.
    2. Guardrail pipeline appends to ``guardrail_results``.
    3. Cache layer sets ``cache_lookup``.
    4. Router populates ``route_decision``.
    5. Each backend call appends via :meth:`add_backend_call`.
    6. :class:`TraceScope.__aexit__` sets ``ended_at``, ``status``,
       ``total_latency_ms``, ``output``/``error``.
    """

    trace_id: str
    parent_trace_id: str | None = None
    tool: str
    started_at: datetime
    ended_at: datetime | None = None
    status: Literal["running", "success", "error", "cancelled"] = "running"

    input: dict[str, Any]
    output: dict[str, Any] | None = None
    error: str | None = None

    guardrail_results: list[GuardrailResult] = Field(default_factory=list)
    cache_lookup: CacheLookupResult | None = None
    route_decision: dict[str, Any] | None = None
    """Dict form of :class:`~nexus.router.base.RouteDecision`.  Kept as a plain
    dict here so this module doesn't import from ``router``."""
    backend_calls: list[BackendCall] = Field(default_factory=list)

    total_tokens_in: int = 0
    total_tokens_out: int = 0
    total_cost_usd: Decimal = Decimal("0")
    total_latency_ms: int | None = None

    user_feedback: Literal["up", "down"] | None = None
    tags: list[str] = Field(default_factory=list)

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # ------------------------------------------------------------------
    # Mutation helpers — call these instead of touching lists directly so
    # aggregate totals stay in sync.
    # ------------------------------------------------------------------

    def add_backend_call(self, call: BackendCall) -> None:
        """Append a backend call and roll up its numbers into the trace."""
        self.backend_calls.append(call)
        self.total_tokens_in += call.tokens_in
        self.total_tokens_out += call.tokens_out
        self.total_cost_usd += call.cost_usd

    def add_guardrail_result(self, result: GuardrailResult) -> None:
        self.guardrail_results.append(result)

    def set_cache_lookup(self, lookup: CacheLookupResult) -> None:
        self.cache_lookup = lookup


# ---------------------------------------------------------------------------
# Context propagation
# ---------------------------------------------------------------------------

_current_trace: contextvars.ContextVar[Trace | None] = contextvars.ContextVar(
    "nexus_current_trace",
    default=None,
)


def current_trace() -> Trace | None:
    """Return the trace currently in scope, or ``None`` outside any scope.

    Backends, guardrails, cache and router all call this to attach their
    output to the enclosing trace without needing an explicit handle.
    ``contextvars`` is asyncio-native — the value is preserved across
    ``await`` points and isolated per task.
    """
    return _current_trace.get()


# ---------------------------------------------------------------------------
# Trace scope (async context manager)
# ---------------------------------------------------------------------------


class TraceScope:
    """Async context manager that opens a trace on entry and persists on exit.

    Handles:

    * ID generation (`trace_id` is a short hash of time + tool + random bytes).
    * Parent linkage — nested scopes automatically inherit the enclosing
      trace's ID as their parent.
    * Timing — sets ``ended_at`` and ``total_latency_ms`` on exit.
    * Status — ``success`` if the block completed, ``error`` if an exception
      escaped, with the exception summarised in ``error``.
    * Persistence — writes to SQLite on exit; failure to persist is logged
      but never masks the original exception.
    * ContextVar reset — the previous ``current_trace()`` (if any) is restored
      on exit, even if the persist call raises.
    """

    def __init__(
        self,
        db: TracesDB,
        *,
        tool: str,
        input_data: dict[str, Any],
        parent_trace_id: str | None = None,
        tags: list[str] | None = None,
    ) -> None:
        self._db = db
        self._tool = tool
        self._input = input_data
        self._explicit_parent = parent_trace_id
        self._tags = tags or []
        self._token: contextvars.Token[Trace | None] | None = None
        self.trace: Trace | None = None

    async def __aenter__(self) -> Trace:
        now = utcnow()
        # Parent = explicit override → current context trace → None.
        parent_id = self._explicit_parent
        if parent_id is None:
            parent = current_trace()
            parent_id = parent.trace_id if parent is not None else None

        trace_id = short_hash(now.isoformat(), self._tool, os.urandom(8).hex(), length=16)
        self.trace = Trace(
            trace_id=trace_id,
            parent_trace_id=parent_id,
            tool=self._tool,
            started_at=now,
            input=self._input,
            tags=self._tags,
        )
        self._token = _current_trace.set(self.trace)
        return self.trace

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        assert self.trace is not None, "TraceScope exited without entering"

        self.trace.ended_at = utcnow()
        self.trace.total_latency_ms = int(
            (self.trace.ended_at - self.trace.started_at).total_seconds() * 1000
        )
        if exc is not None:
            self.trace.status = "error"
            # Truncate to protect DB from megabyte-long exception dumps.
            self.trace.error = f"{exc_type.__name__ if exc_type else 'Error'}: {str(exc)[:2000]}"
        else:
            self.trace.status = "success"

        # Persist — swallow persistence errors so a broken DB doesn't cascade
        # into user-visible tool failures.
        try:
            await self._db.persist_trace(self.trace)
        except Exception as persist_exc:  # noqa: BLE001
            _log.error(
                "trace.persist_failed",
                trace_id=self.trace.trace_id,
                tool=self._tool,
                error=str(persist_exc),
            )
        finally:
            if self._token is not None:
                _current_trace.reset(self._token)
                self._token = None

        # Returning ``None`` (falsy) means we do NOT suppress the exception.
        return None


def trace(
    tool: str,
    input_data: dict[str, Any],
    *,
    db: TracesDB | None = None,
    parent_trace_id: str | None = None,
    tags: list[str] | None = None,
) -> TraceScope:
    """Return a :class:`TraceScope` wrapping ``tool``.

    Usage::

        async with trace("route_task", {"prompt": prompt}) as tr:
            result = await router.route(...)
            tr.output = result.model_dump()
            return result

    If ``db`` is omitted, we look up the process-global :class:`TracesDB`
    singleton set by the server at boot.  In tests, pass a mock explicitly.
    """
    # Late import to avoid a circular during module init: traces_db imports
    # nothing from tracing, but this function bridges them at *call* time.
    from nexus.observability.traces_db import get_traces_db

    resolved_db = db or get_traces_db()
    return TraceScope(
        db=resolved_db,
        tool=tool,
        input_data=input_data,
        parent_trace_id=parent_trace_id,
        tags=tags,
    )
