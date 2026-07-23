"""Router protocol + shared record types.

Every routing implementation (rules, semantic, bandit, cascade) satisfies the
same :class:`Router` protocol and speaks the same vocabulary — so tools can
swap routers by config without changing call sites.

Design notes
------------

* :class:`TaskDescription` is what the caller *knows* about the work.
* :class:`RouteConstraints` is what the caller *requires* (budgets, privacy,
  capabilities).
* :class:`RouteDecision` is what the router *chose*, including a fallback
  chain so the executor doesn't have to redo the reasoning if the primary
  errors out.

The router **does not** run generations.  It picks — no side effects on the
backends.  Execution + fallback happen in :class:`RouterPipeline`.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class NoRouteError(Exception):
    """No viable route exists under the given constraints.

    Raised when:

    * All candidate models are excluded or fail capability checks.
    * ``require_local`` is set and no local backend is healthy.
    * ``require_cloud`` is set and no cloud backend is healthy.
    * The entire fallback chain has been exhausted with errors (raised
      then by the :class:`RouterPipeline`, carrying the aggregated errors).
    """


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


class TaskDescription(BaseModel):
    """What the router knows about the work.

    ``task_type`` is optional — when supplied by the caller (a tool that
    knows its own classification), the router skips its classifier and uses
    the hint directly.  When absent, the router classifies the prompt.
    """

    prompt: str
    task_type: str | None = None
    """One of ``"general"``, ``"code"``, ``"fast"``, ``"reasoning"``,
    ``"creative"``, or a custom name declared in ``config.router.task_types``."""

    system: str | None = None
    hints: dict[str, Any] = Field(default_factory=dict)
    """Free-form hints from the caller — e.g. ``{"expected_length": "short"}``.
    Routers ignore keys they don't recognise."""

    pii_detected: bool | None = None
    """Set by the input guardrail pipeline (M3) — routers may use this to
    force ``require_local=True`` even if the caller didn't ask."""

    estimated_complexity: int | None = None
    """1-5, from the cognitive-load estimator (F50, M2).  Influences
    cascade tier selection."""


class RouteConstraints(BaseModel):
    """Hard requirements the router must honour."""

    max_cost_usd: Decimal | None = None
    """Refuse any route whose estimated cost exceeds this.  ``None`` = no cap."""

    max_latency_ms: int | None = None
    """Prefer routes with estimated latency ≤ this.  Not strictly enforced —
    real latency depends on load — but candidates well over the cap are
    filtered out."""

    require_local: bool = False
    """Reject cloud backends entirely.  Used for PII-flagged inputs and
    privacy-budget exhaustion (F54)."""

    require_cloud: bool = False
    """Reject local backends.  Rare — used mainly by tools that need a
    specific cloud model (fact-check across families)."""

    exclude_models: list[str] = Field(default_factory=list)
    """Fully-qualified model names the router must not pick."""

    prefer_models: list[str] = Field(default_factory=list)
    """Router considers these first, in order, before its usual selection.
    Only applied when all constraints still pass."""

    requires_vision: bool = False
    requires_tools: bool = False
    requires_embeddings: bool = False

    model_config = ConfigDict(arbitrary_types_allowed=True)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

RouteStrategy = Literal["single", "cascade", "ensemble"]


class RouteDecision(BaseModel):
    """The router's choice — everything the executor needs.

    ``fallback_chain`` is ordered from best-alternative to last-resort;
    the executor tries each in sequence if the primary errors.
    ``estimated_cost_usd`` / ``estimated_latency_ms`` are best-effort
    heuristics — real numbers land in the response after execution.
    """

    backend: str
    """Provider slug (``"ollama"``) — matches ``backend.name``."""

    model: str
    """Qualified model string (``"ollama/llama3.1:8b"``)."""

    reason: str
    """One-line human-readable justification — feeds :func:`explain_route`."""

    confidence: float = Field(..., ge=0.0, le=1.0)
    """How certain the router is.  Rules-based ≈ 0.5-0.7; semantic classifier
    up to 0.95; bandit anywhere depending on trials."""

    fallback_chain: list[str] = Field(default_factory=list)
    """Ordered qualified-model strings tried on primary failure."""

    strategy: RouteStrategy = "single"
    """``single`` = one call; ``cascade`` = try tiers small → large;
    ``ensemble`` = fan out then judge.  Set by cascade / ensemble routers."""

    estimated_cost_usd: Decimal = Decimal("0")
    estimated_latency_ms: int = 0

    task_type: str | None = None
    """The classified or supplied task type — echoed for the trace + explainer."""

    model_config = ConfigDict(arbitrary_types_allowed=True)


# ---------------------------------------------------------------------------
# Router protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class Router(Protocol):
    """Structural type every router variant satisfies.

    Uses :class:`typing.Protocol` (not ABC) so tests can supply mock routers
    without inheritance boilerplate.  ``@runtime_checkable`` lets us
    ``isinstance(x, Router)`` at runtime for CLI diagnostics.
    """

    async def route(
        self,
        task: TaskDescription,
        constraints: RouteConstraints | None = None,
    ) -> RouteDecision: ...
