"""Rules-based router — keyword heuristics + config-driven defaults.

The M1 router.  Classifies prompts by pattern matching, then looks up the
appropriate model from ``config.router.task_types``.  Honours constraints
(local/cloud, exclude/prefer, capabilities) and builds a fallback chain.

This is the workhorse until M2's semantic router lands.  It's not clever,
but it's:

* **Deterministic** — same prompt → same decision.  Easy to reason about
  and easy to test.
* **Zero-cost** — pure Python, no embeddings, no network.  Sub-millisecond.
* **Config-driven** — behaviour is fully controlled by
  ``router.task_types`` in YAML.  Users can override per-task defaults
  without touching code.

Where it falls short (fixed in M2):

* The keyword lists are English-only and won't catch domain jargon.
* No online learning — repeated wrong classifications never improve.
* Confidence is fixed per rule, not calibrated to actual outcomes.
"""

from __future__ import annotations

import re
from decimal import Decimal
from typing import Any

import structlog

from nexus.backends.registry import BackendRegistry
from nexus.router.base import (
    NoRouteError,
    RouteConstraints,
    RouteDecision,
    TaskDescription,
)
from nexus.utils.cost import estimate_cost
from nexus.utils.tokens import count_tokens

_log = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Classification patterns — plain regex, English-focussed, evaluated in order.
# First match wins; if none match, the classifier falls through to "general".
# ---------------------------------------------------------------------------

_CODE_PATTERN = re.compile(
    r"\b("
    r"def\s+\w+|class\s+\w+|function\s+\w+|return\s|import\s+\w+|"
    r"async\s+def|await\s+\w+|"
    r"python|javascript|typescript|java\b|rust\b|golang|c\+\+|"
    r"regex|regexp|"
    r"traceback|stack ?trace|"
    r"npm\s|pip\s+install|cargo\s|"
    r"dockerfile|docker[- ]compose|kubectl|"
    r"git\s+(commit|push|pull|rebase|merge|clone)|"
    r"select\s+.+\s+from|insert\s+into|update\s+.+\s+set|"
    r"for\s+\w+\s+in\s+range|while\s+\w+\s*[:<>!=]|"
    r"try\s*:|except\s+\w+"
    r")\b",
    re.IGNORECASE,
)

_REASONING_PATTERN = re.compile(
    r"\b("
    r"prove\s+that|proof\s+of|step[- ]by[- ]step|show\s+your\s+work|"
    r"reason\s+about|derive|derivation|theorem|lemma|corollary|"
    r"walk\s+me\s+through|explain\s+the\s+reasoning|"
    r"first[- ]principles|from\s+first\s+principles|"
    r"why\s+does|why\s+is|why\s+are|why\s+do|"
    r"solve\s+for|calculate|compute\s+the"
    r")\b",
    re.IGNORECASE,
)

_CREATIVE_PATTERN = re.compile(
    r"\b("
    r"write\s+a\s+(story|poem|song|haiku|limerick|sonnet|essay|screenplay|dialogue)|"
    r"brainstorm|imagine|make\s+up|invent|compose|craft\s+a\s+(?:story|scene)|"
    r"fictional|fictionalise"
    r")\b",
    re.IGNORECASE,
)

# "Fast" is short + no complex indicators — checked after other matchers miss.
_FAST_SHORT_THRESHOLD_CHARS = 60


# ---------------------------------------------------------------------------
# Rules router
# ---------------------------------------------------------------------------


class RulesRouter:
    """Config + keyword-heuristics routing.

    Reads ``config.router.task_types`` at construction time and caches the
    task-type → model map.  Config changes require a fresh construction —
    the dashboard's config editor will trigger this via a subsequent
    ``reload_config``.
    """

    def __init__(self, config: Any, registry: BackendRegistry) -> None:
        # config: nexus.config.NexusConfig — Any-typed to avoid the import.
        self._config = config
        self._registry = registry

        # Cache the task-type → model map for O(1) lookup.
        self._task_type_defaults: dict[str, str] = {
            tt.name: tt.default_model for tt in config.router.task_types
        }
        # Cache which task-types allow caching (F4 uses this later).
        self._task_type_cacheable: dict[str, bool] = {
            tt.name: tt.cache for tt in config.router.task_types
        }
        # Global fallback chain from config (already-qualified model strings).
        self._global_fallback: list[str] = list(config.router.fallback_chain)

        _log.debug(
            "router.rules_ready",
            task_types=list(self._task_type_defaults.keys()),
            fallback_depth=len(self._global_fallback),
        )

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    async def route(
        self,
        task: TaskDescription,
        constraints: RouteConstraints | None = None,
    ) -> RouteDecision:
        constraints = constraints or RouteConstraints()

        # 1. Classify if the caller didn't hint.
        task_type = task.task_type or self._classify(task.prompt)

        # 2. Pick the primary model.
        try:
            primary = self._pick_primary(task_type, task, constraints)
        except NoRouteError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise NoRouteError(f"router failed to pick a model: {exc}") from exc

        # 3. Build a fallback chain (excluding the primary + excluded models).
        fallback_chain = self._build_fallback(primary, constraints)

        # 4. Estimate cost / latency for the decision record.
        est_cost, est_latency = self._estimate(primary, task.prompt)

        # 5. Reason string.
        reason = self._reason(task_type, primary, task, constraints)

        # 6. Confidence — rules-based is capped around 0.7; when the caller
        # supplied ``task_type`` we bump to 0.85 (we're deferring to their
        # judgement, not our sniff).
        confidence = 0.85 if task.task_type else 0.6

        return RouteDecision(
            backend=primary.split("/", 1)[0],
            model=primary,
            reason=reason,
            confidence=confidence,
            fallback_chain=fallback_chain,
            strategy="single",
            estimated_cost_usd=est_cost,
            estimated_latency_ms=est_latency,
            task_type=task_type,
        )

    # ------------------------------------------------------------------
    # Classification
    # ------------------------------------------------------------------

    def _classify(self, prompt: str) -> str:
        """Return the best-guess task type for ``prompt``.

        Order matters: code and reasoning both use technical vocabulary,
        so we check code first (more specific patterns) and reasoning
        second (which uses general "prove/explain" verbs).  Creative last
        because "write a story about a Python bug" would otherwise
        misclassify as code.
        """
        if _CODE_PATTERN.search(prompt):
            return "code" if "code" in self._task_type_defaults else "general"
        if _REASONING_PATTERN.search(prompt):
            return "reasoning" if "reasoning" in self._task_type_defaults else "general"
        if _CREATIVE_PATTERN.search(prompt):
            return "creative" if "creative" in self._task_type_defaults else "general"
        if len(prompt.strip()) < _FAST_SHORT_THRESHOLD_CHARS:
            return "fast" if "fast" in self._task_type_defaults else "general"
        return "general"

    # ------------------------------------------------------------------
    # Model selection
    # ------------------------------------------------------------------

    def _pick_primary(
        self,
        task_type: str,
        task: TaskDescription,
        constraints: RouteConstraints,
    ) -> str:
        """Return the qualified model string the primary route uses."""
        # Step 1: try the caller's preferred models in order.
        for pref in constraints.prefer_models:
            if self._model_is_viable(pref, constraints):
                return pref

        # Step 2: try the task-type default.
        candidate = self._task_type_defaults.get(task_type)
        if candidate and self._model_is_viable(candidate, constraints):
            return candidate

        # Step 3: walk the global fallback chain.
        for candidate in self._global_fallback:
            if self._model_is_viable(candidate, constraints):
                return candidate

        # Step 4: nothing worked.
        raise NoRouteError(
            f"no viable model for task_type={task_type!r} under constraints"
        )

    def _model_is_viable(self, qualified_model: str, constraints: RouteConstraints) -> bool:
        """Predicate: can we route to ``qualified_model`` under these constraints?"""
        if qualified_model in constraints.exclude_models:
            return False
        if "/" not in qualified_model:
            return False

        backend = self._registry.get_for_model(qualified_model)
        if backend is None:
            # Provider not enabled or not registered — can't route.
            return False

        # Local / cloud checks
        if constraints.require_local and backend.kind != "local":
            return False
        if constraints.require_cloud and backend.kind != "cloud":
            return False

        # Capability checks against the backend's declared caps.  This is a
        # coarse gate (the backend advertises "supports vision"; the specific
        # model might not).  Fine-grained per-model gating lands with the
        # semantic router in M2.
        if constraints.requires_vision and not backend.supports_vision:
            return False
        if constraints.requires_tools and not backend.supports_tools:
            return False
        if constraints.requires_embeddings and not backend.supports_embeddings:
            return False

        # Cost cap check — if the caller set ``max_cost_usd`` and this model's
        # per-token rate would blow it, filter out.  We use a nominal 1k in +
        # 500 out for the estimate; refine when we integrate the cognitive
        # load estimator (F50).
        if constraints.max_cost_usd is not None:
            estimated = estimate_cost(qualified_model, 1000, 500)
            if estimated > constraints.max_cost_usd:
                return False

        # (We deliberately do NOT gate on healthy_backends() here — the
        # executor's fallback loop handles reachability.  Filtering on
        # health at decision time would mean a briefly-unreachable backend
        # gets skipped even though it'd be back by execution.)

        return True

    # ------------------------------------------------------------------
    # Fallback chain
    # ------------------------------------------------------------------

    def _build_fallback(
        self, primary: str, constraints: RouteConstraints
    ) -> list[str]:
        """Ordered list of alternatives to try if ``primary`` errors.

        Order: caller's ``prefer_models`` (minus primary) → global fallback
        chain (minus primary).  Duplicates removed while preserving order.
        """
        seen: set[str] = {primary}
        chain: list[str] = []

        for candidate in [*constraints.prefer_models, *self._global_fallback]:
            if candidate in seen:
                continue
            seen.add(candidate)
            if self._model_is_viable(candidate, constraints):
                chain.append(candidate)

        return chain

    # ------------------------------------------------------------------
    # Estimates + reason
    # ------------------------------------------------------------------

    def _estimate(self, model: str, prompt: str) -> tuple[Decimal, int]:
        """Rough cost + latency estimate for the router's decision record.

        Not load-bearing — these numbers show up on the trace and dashboard
        but downstream code should trust the *actual* usage / latency in
        :class:`GenerationResponse`, not this pre-execution guess.
        """
        tokens_in = max(1, count_tokens(prompt, model))
        # Typical response length hint — refined by cognitive load estimator later.
        tokens_out = 500
        cost = estimate_cost(model, tokens_in, tokens_out)

        # Latency heuristic:  local ≈ 400 ms + 40 ms/10-tok; cloud ≈ 900 ms + 25 ms/10-tok.
        # These are rough M1 numbers — the semantic router refines with
        # per-model rolling averages from traces.
        backend = self._registry.get_for_model(model)
        if backend is not None and backend.kind == "local":
            latency = 400 + 40 * (tokens_out // 10)
        else:
            latency = 900 + 25 * (tokens_out // 10)

        return cost, latency

    def _reason(
        self,
        task_type: str,
        model: str,
        task: TaskDescription,
        constraints: RouteConstraints,
    ) -> str:
        """Compose a one-liner explaining this decision."""
        parts: list[str] = []
        if task.task_type:
            parts.append(f"caller hinted task_type={task.task_type!r}")
        else:
            parts.append(f"classified prompt as {task_type!r}")
        parts.append(f"picked {model}")
        if constraints.prefer_models and model in constraints.prefer_models:
            parts.append("via prefer_models")
        if constraints.require_local:
            parts.append("local-required")
        if constraints.require_cloud:
            parts.append("cloud-required")
        if constraints.max_cost_usd is not None:
            parts.append(f"cost cap ${constraints.max_cost_usd}")
        if constraints.exclude_models:
            parts.append(f"excluded {len(constraints.exclude_models)} model(s)")
        return "; ".join(parts)

    # ------------------------------------------------------------------
    # Diagnostics — used by ``explain_route`` + tests
    # ------------------------------------------------------------------

    def is_cacheable(self, task_type: str) -> bool:
        """Whether the given task type may serve from / write to the cache."""
        return self._task_type_cacheable.get(task_type, True)
