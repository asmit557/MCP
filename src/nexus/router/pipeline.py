"""RouterPipeline — decision → execute → fallback → attach to trace.

This is what MCP tools actually call.  It combines:

1. A :class:`Router` to pick the primary model + fallback chain.
2. The :class:`BackendRegistry` to resolve model → adapter.
3. Executor logic that tries primary → each fallback until one succeeds.
4. Trace attachment: the :class:`RouteDecision` lands in
   ``trace.route_decision``, and every :class:`BackendCall` is already
   attached by the adapter itself.

Design principles
-----------------

* **Non-retriable errors don't consume a fallback slot.**  If the primary
  errors with a schema violation (``BackendBadRequestError``), we don't
  even try the next model with the *same* request — the same request will
  fail the same way.  Callers must re-request with fixed input.
* **Auth / rate-limit / network errors DO consume a fallback slot.**  We
  keep going; the next model is a different backend with different keys
  and different rate ceilings.
* **The pipeline never swallows an error silently.**  If everything fails,
  a :class:`NoRouteError` is raised carrying a summary of what each
  attempted model returned.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any

import structlog

from nexus.backends.base import (
    BackendAuthError,
    BackendBadRequestError,
    BackendError,
    GenerationRequest,
    GenerationResponse,
    Message,
    ResponseFormat,
    TokenUsage,
    Tool,
)
from nexus.backends.registry import BackendRegistry
from nexus.cache.manager import CacheManager
from nexus.guardrails.pipeline import GuardrailPipeline
from nexus.observability.tracing import current_trace
from nexus.router.base import (
    NoRouteError,
    RouteConstraints,
    RouteDecision,
    Router,
    TaskDescription,
)
from nexus.router.privacy_budget import PrivacyBudget

_log = structlog.get_logger(__name__)


class RouterPipeline:
    """Route + execute a single generation request, honouring the fallback chain.

    In M2 this class grows guardrails-input → cache-lookup → route → execute
    → cache-write → guardrails-output stages.  Right now it's just
    route → execute.
    """

    def __init__(
        self,
        router: Router,
        registry: BackendRegistry,
        cache: CacheManager | None = None,
        *,
        cacheable_predicate: "callable[[str | None], bool] | None" = None,
        guardrails: GuardrailPipeline | None = None,
        privacy_budget: PrivacyBudget | None = None,
    ) -> None:
        """
        Args:
            router:              routing implementation (rules, semantic, bandit).
            registry:            backend adapter registry.
            cache:               unified cache manager.  ``None`` disables caching.
            cacheable_predicate: optional ``task_type -> bool`` that decides
                whether the store side should run.  When ``None``, every
                successful response is cached.  The rules router's
                :meth:`RulesRouter.is_cacheable` is the typical wiring.
            guardrails:          optional :class:`GuardrailPipeline` — input
                rules run before routing; output rules run after generation.
                ``None`` (or an empty pipeline) means no filtering.
        """
        self._router = router
        self._registry = registry
        self._cache = cache
        self._cacheable_predicate = cacheable_predicate
        self._guardrails = guardrails
        self._privacy_budget = privacy_budget

    def set_guardrails(self, guardrails: GuardrailPipeline | None) -> None:
        """Late-binding hook for the guardrail pipeline.

        Enables two-phase construction: the router pipeline can be built
        first (so guardrails that need pipeline access — e.g. Constitutional
        AI — have a reference to inject), then the guardrail pipeline is
        built with the router as a dependency, then attached back here.
        """
        self._guardrails = guardrails

    # ------------------------------------------------------------------
    # High-level entry point — used by the ``route_task`` MCP tool
    # ------------------------------------------------------------------

    async def run(
        self,
        prompt: str,
        *,
        task_type: str | None = None,
        system: str | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        top_p: float | None = None,
        stop: list[str] | None = None,
        tools: list[Tool] | None = None,
        response_format: ResponseFormat | None = None,
        seed: int | None = None,
        constraints: RouteConstraints | None = None,
        hints: dict[str, Any] | None = None,
        skip_guardrails: bool = False,
    ) -> GenerationResponse:
        """One-shot: classify, pick, execute with fallback, return response.

        Input guardrails run BEFORE routing.  If any input rule blocks, we
        short-circuit with a synthetic ``content_filter`` response and skip
        both routing and generation.

        Output guardrails run AFTER generation.  A block there overwrites the
        response content with a notice but preserves the trace.
        """
        tr = current_trace()
        trace_id = tr.trace_id if tr else None
        original_prompt_for_output = prompt

        # ---- Input guardrails ----
        # ``skip_guardrails`` lets Constitutional AI + LlamaGuard call the
        # pipeline recursively without re-triggering themselves.
        if (
            not skip_guardrails
            and self._guardrails is not None
            and not self._guardrails.is_empty()
        ):
            masked_prompt, input_blocked, _ = await self._guardrails.check_input(
                prompt,
                trace_id=trace_id,
                task_type=task_type,
            )
            if input_blocked:
                return _blocked_response(
                    stage="input",
                    original_prompt=prompt,
                )
            prompt = masked_prompt

        # ---- Privacy budget pre-check ----
        # Consulted *after* guardrails so masked prompts benefit from their
        # size (redacted PII may reduce byte count).  On ``block`` we
        # short-circuit; on ``force_local`` we inject the constraint.
        if not skip_guardrails and self._privacy_budget is not None:
            budget_decision = await self._privacy_budget.check_before_route(
                prompt=prompt, system=system
            )
            if budget_decision.blocked:
                return _blocked_response(
                    stage="privacy_budget",
                    original_prompt=prompt,
                    reason=budget_decision.reason,
                )
            if budget_decision.force_local:
                # Inject or overlay require_local on constraints.
                constraints = (constraints or RouteConstraints()).model_copy(
                    update={"require_local": True}
                )

        task = TaskDescription(
            prompt=prompt,
            task_type=task_type,
            system=system,
            hints=hints or {},
        )
        decision = await self._router.route(task, constraints)

        # Attach the decision to the current trace so the dashboard can render
        # "why did we route here" without another lookup.
        if tr is not None:
            tr.route_decision = decision.model_dump(mode="json")

        # Build the wire-shape request.  We render user prompt as a single
        # user message here; tools that want multi-turn should call
        # ``execute_with_request`` directly with their own messages list.
        base_request = GenerationRequest(
            model=decision.model,
            messages=[Message(role="user", content=prompt)],
            system=system,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            stop=stop,
            tools=tools,
            response_format=response_format,
            seed=seed,
        )

        response = await self.execute_with_request(base_request, decision)

        # ---- Privacy budget post-record ----
        # Only cloud generations count.  Cached responses skip too — the
        # data didn't leave on this request even if it did originally.
        if (
            not skip_guardrails
            and self._privacy_budget is not None
            and response.model_used
            and not response.cached
        ):
            backend = self._registry.get_for_model(response.model_used)
            if backend is not None and backend.kind == "cloud":
                try:
                    await self._privacy_budget.record_cloud_call(
                        trace_id=trace_id or "",
                        backend=response.model_used,
                        prompt=prompt,
                        system=system,
                        response_content=response.content,
                    )
                except Exception as exc:  # noqa: BLE001
                    _log.warning(
                        "pipeline.budget_record_failed",
                        error=str(exc)[:200],
                    )

        # ---- Output guardrails ----
        if (
            not skip_guardrails
            and self._guardrails is not None
            and not self._guardrails.is_empty()
        ):
            masked_content, output_blocked, _ = await self._guardrails.check_output(
                response.content,
                trace_id=trace_id,
                model=response.model_used,
                task_type=decision.task_type,
                original_prompt=original_prompt_for_output,
            )
            if output_blocked:
                response.content = (
                    "[Response blocked by output content filter. "
                    "See trace.guardrail_results for details.]"
                )
                response.finish_reason = "content_filter"
            elif masked_content != response.content:
                response.content = masked_content

        return response

    # ------------------------------------------------------------------
    # Multi-turn entry — used by SessionStore + tools with message history
    # ------------------------------------------------------------------

    async def run_messages(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        model: str | None = None,
        task_type: str | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        top_p: float | None = None,
        stop: list[str] | None = None,
        tools: list[Tool] | None = None,
        response_format: ResponseFormat | None = None,
        seed: int | None = None,
        constraints: RouteConstraints | None = None,
        skip_guardrails: bool = False,
    ) -> GenerationResponse:
        """Multi-turn variant of :meth:`run`.

        Takes a full conversation history as ``messages``.  Route decision
        + input guardrail check + privacy budget all operate on the LAST
        user message.  If ``model`` is given, routing is skipped in favour
        of an explicit route decision — useful for pinned-session models.
        """
        tr = current_trace()
        trace_id = tr.trace_id if tr else None

        # Extract last user message for routing + guardrails.
        last_user_content = ""
        for msg in reversed(messages):
            if msg.role == "user" and isinstance(msg.content, str):
                last_user_content = msg.content
                break
        original_prompt_for_output = last_user_content

        # ---- Input guardrails on last user message ----
        if (
            not skip_guardrails
            and self._guardrails is not None
            and not self._guardrails.is_empty()
            and last_user_content
        ):
            masked, blocked, _ = await self._guardrails.check_input(
                last_user_content,
                trace_id=trace_id,
                task_type=task_type,
            )
            if blocked:
                return _blocked_response(
                    stage="input", original_prompt=last_user_content
                )
            if masked != last_user_content:
                # Rewrite the last user message with the masked version.
                messages = list(messages)
                for i in range(len(messages) - 1, -1, -1):
                    if messages[i].role == "user":
                        messages[i] = messages[i].model_copy(
                            update={"content": masked}
                        )
                        break
                last_user_content = masked

        # ---- Privacy budget pre-check ----
        if not skip_guardrails and self._privacy_budget is not None:
            budget_decision = await self._privacy_budget.check_before_route(
                prompt=last_user_content, system=system
            )
            if budget_decision.blocked:
                return _blocked_response(
                    stage="privacy_budget",
                    original_prompt=last_user_content,
                    reason=budget_decision.reason,
                )
            if budget_decision.force_local:
                constraints = (constraints or RouteConstraints()).model_copy(
                    update={"require_local": True}
                )

        # ---- Route (or synthesise decision if model is pinned) ----
        if model:
            provider = model.split("/", 1)[0] if "/" in model else "unknown"
            decision = RouteDecision(
                backend=provider,
                model=model,
                reason=f"session/caller pinned model: {model}",
                confidence=1.0,
                fallback_chain=[],
                strategy="single",
                task_type=task_type,
            )
        else:
            task = TaskDescription(
                prompt=last_user_content,
                task_type=task_type,
                system=system,
            )
            decision = await self._router.route(task, constraints)

        if tr is not None:
            tr.route_decision = decision.model_dump(mode="json")

        # ---- Build wire request with full message history ----
        base_request = GenerationRequest(
            model=decision.model,
            messages=list(messages),
            system=system,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            stop=stop,
            tools=tools,
            response_format=response_format,
            seed=seed,
        )
        response = await self.execute_with_request(base_request, decision)

        # ---- Privacy budget post-record ----
        if (
            not skip_guardrails
            and self._privacy_budget is not None
            and response.model_used
            and not response.cached
        ):
            backend = self._registry.get_for_model(response.model_used)
            if backend is not None and backend.kind == "cloud":
                try:
                    await self._privacy_budget.record_cloud_call(
                        trace_id=trace_id or "",
                        backend=response.model_used,
                        prompt=last_user_content,
                        system=system,
                        response_content=response.content,
                    )
                except Exception as exc:  # noqa: BLE001
                    _log.warning(
                        "pipeline.budget_record_failed",
                        error=str(exc)[:200],
                    )

        # ---- Output guardrails ----
        if (
            not skip_guardrails
            and self._guardrails is not None
            and not self._guardrails.is_empty()
        ):
            masked_content, output_blocked, _ = await self._guardrails.check_output(
                response.content,
                trace_id=trace_id,
                model=response.model_used,
                task_type=decision.task_type,
                original_prompt=original_prompt_for_output,
            )
            if output_blocked:
                response.content = (
                    "[Response blocked by output content filter. "
                    "See trace.guardrail_results for details.]"
                )
                response.finish_reason = "content_filter"
            elif masked_content != response.content:
                response.content = masked_content

        return response

    # ------------------------------------------------------------------
    # Lower-level entry — used by tools that build their own message list
    # ------------------------------------------------------------------

    async def execute_with_request(
        self,
        base_request: GenerationRequest,
        decision: RouteDecision,
    ) -> GenerationResponse:
        """Try ``decision.model`` then each fallback with ``base_request``.

        Per-attempt lifecycle:

        1. Swap the request's ``model`` in for this attempt's qualified name.
        2. **Cache lookup** — if cache configured, check for an exact hit.
           A hit returns immediately without touching a backend.
        3. Call the adapter's ``generate``.
        4. On success, **cache store** (subject to cacheability predicate).
        """
        chain = [decision.model, *decision.fallback_chain]
        errors: list[str] = []

        for i, qualified_model in enumerate(chain):
            backend = self._registry.get_for_model(qualified_model)
            if backend is None:
                errors.append(f"{qualified_model}: no registered backend")
                continue

            # Build the per-attempt request — same content, different model.
            attempt_request = base_request.model_copy(update={"model": qualified_model})

            attempt_kind = "primary" if i == 0 else f"fallback[{i - 1}]"
            _log.debug(
                "pipeline.attempt",
                attempt=attempt_kind,
                model=qualified_model,
                backend=backend.name,
            )

            # ---- Cache lookup ----
            if self._cache is not None:
                hit = await self._cache.lookup(attempt_request)
                if hit is not None:
                    if i > 0:
                        _log.info(
                            "pipeline.fallback_cache_hit",
                            primary=decision.model,
                            served_by=qualified_model,
                            chain_position=i,
                        )
                    return hit

            try:
                response = await backend.generate(attempt_request)
                if i > 0:
                    # A fallback saved us — log so the dashboard can surface it.
                    _log.info(
                        "pipeline.fallback_succeeded",
                        primary=decision.model,
                        served_by=qualified_model,
                        chain_position=i,
                    )
                # ---- Cache store — subject to cacheability predicate ----
                if self._cache is not None and self._should_cache(decision.task_type):
                    await self._cache.store(attempt_request, response)
                return response

            except BackendBadRequestError as exc:
                # 4xx (non-auth) — schema/model-not-found.  These will fail
                # the same way on the next model IF it's the same request
                # shape.  Only continue if there's reason to believe another
                # model handles it differently (e.g. tool-use unsupported).
                errors.append(f"{qualified_model}: bad request ({exc})")
                _log.warning(
                    "pipeline.bad_request",
                    model=qualified_model,
                    error=str(exc)[:200],
                )
                # We DO try the next model — a downstream backend may accept
                # a request the primary rejected (e.g. structured-output
                # schema strictness varies).
                continue

            except BackendAuthError as exc:
                # Auth won't recover for the same provider — skip to next
                # DIFFERENT provider.  We don't try the same backend twice
                # in the fallback chain anyway, so a plain continue is right.
                errors.append(f"{qualified_model}: auth ({exc})")
                _log.warning("pipeline.auth_failed", model=qualified_model)
                continue

            except BackendError as exc:
                # Transient / connectivity — count it and move on.
                errors.append(
                    f"{qualified_model}: {type(exc).__name__} ({exc})"
                )
                _log.info(
                    "pipeline.backend_error",
                    model=qualified_model,
                    kind=type(exc).__name__,
                    error=str(exc)[:200],
                )
                continue

            except Exception as exc:  # noqa: BLE001
                # Unexpected — surface loudly but still try fallbacks so
                # one broken adapter doesn't take down the whole request.
                errors.append(f"{qualified_model}: unexpected ({exc})")
                _log.error(
                    "pipeline.unexpected_error",
                    model=qualified_model,
                    error=str(exc)[:200],
                    exc_info=True,
                )
                continue

        # Every model failed — surface as NoRouteError with the audit trail.
        raise NoRouteError(
            "All models in the route + fallback chain failed:\n  "
            + "\n  ".join(errors)
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _should_cache(self, task_type: str | None) -> bool:
        """Whether the current task type opts in to caching.

        Delegates to the caller-supplied predicate (typically
        :meth:`RulesRouter.is_cacheable`).  Absent predicate → cache everything
        that succeeded.
        """
        if self._cacheable_predicate is None:
            return True
        try:
            return bool(self._cacheable_predicate(task_type))
        except Exception:  # noqa: BLE001
            # Broken predicate should not break request serving.
            return True


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _blocked_response(
    *,
    stage: str,
    original_prompt: str,
    reason: str | None = None,
) -> GenerationResponse:
    """Synthetic response returned when a policy layer blocks a request.

    Never touches a backend — no cost, no latency, no model attribution.
    ``stage`` distinguishes ``"input"`` (guardrails), ``"privacy_budget"``,
    ``"output"`` (post-generation guardrails), etc.  ``reason`` gets embedded
    in the content so a caller reading the response has the rationale
    without opening the trace.
    """
    content_parts = [f"[Request blocked at {stage} stage."]
    if reason:
        content_parts.append(f"Reason: {reason}.")
    content_parts.append(
        "See trace for details.]"
    )
    return GenerationResponse(
        content=" ".join(content_parts),
        tool_calls=[],
        finish_reason="content_filter",
        usage=TokenUsage(tokens_in=0, tokens_out=0),
        model_used="policy-blocked",
        latency_ms=0,
        cost_usd=Decimal("0"),
        cached=False,
    )
