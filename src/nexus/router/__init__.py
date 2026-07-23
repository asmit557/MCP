"""Router — decides which backend + model handles a task.

The public surface splits into:

* **Decision types** — :class:`TaskDescription`, :class:`RouteConstraints`,
  :class:`RouteDecision`, :class:`NoRouteError`.  These are the vocabulary
  every router variant speaks.
* **Router implementations** — :class:`RulesRouter` (keyword heuristics)
  satisfies the :class:`Router` protocol.  Bandit and semantic routers
  were removed in the M6 trim — rules cover the solo-user case, and
  multi-arm exploration needs traffic volume nobody has yet.
* **Execution** — :class:`RouterPipeline` takes a task, calls the router,
  runs the resulting decision through the fallback chain against the
  backend registry, records everything to the trace.  This is what MCP
  tools actually invoke.
* **Explainer** — :func:`explain_route` renders a decision as a
  human-readable string for the ``why_did_you_route`` tool.
"""

from __future__ import annotations

from nexus.router.base import (
    NoRouteError,
    RouteConstraints,
    RouteDecision,
    RouteStrategy,
    Router,
    TaskDescription,
)
from nexus.router.cascade import (
    CascadeError,
    CascadePipeline,
    CascadeResult,
    TierResult,
    TierSpec,
)
from nexus.router.estimator import CognitiveLoadEstimator, EstimateResult
from nexus.router.explainer import explain_route
from nexus.router.pipeline import RouterPipeline
from nexus.router.privacy_budget import (
    BudgetDecision,
    BudgetStatus,
    PrivacyBudget,
    build_from_config as build_privacy_budget,
)
from nexus.router.rules import RulesRouter

__all__ = [
    "BudgetDecision",
    "BudgetStatus",
    "CascadeError",
    "CascadePipeline",
    "CascadeResult",
    "CognitiveLoadEstimator",
    "EstimateResult",
    "PrivacyBudget",
    "build_privacy_budget",
    "NoRouteError",
    "RouteConstraints",
    "RouteDecision",
    "RouteStrategy",
    "Router",
    "RouterPipeline",
    "RulesRouter",
    "TaskDescription",
    "TierResult",
    "TierSpec",
    "explain_route",
]
