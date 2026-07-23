"""Guardrail pipeline — runs rules, propagates masks, attaches trace records.

Call flow
---------

The router pipeline calls :meth:`GuardrailPipeline.check_input` BEFORE
routing and :meth:`GuardrailPipeline.check_output` AFTER the backend
responds.  Each call returns ``(possibly-modified content, blocked flag,
results)``.  A ``block`` action stops the rule iteration and short-circuits
the outer request with a synthetic content-filter response.

Mask propagation
----------------

When a rule returns ``action="mask"`` with a ``modified_content`` string,
the next rule in the chain sees the sanitised text.  So a PII masker
followed by an injection blocker composes: the injection check runs against
already-redacted content.

Trace attachment
----------------

Every :class:`~nexus.observability.GuardrailResult` is appended to
``current_trace().guardrail_results``, which the SQLite persistence layer
writes to the ``guardrail_results`` table.  The dashboard's trace-detail
page renders them.  When there's no active trace (dry runs, test harnesses),
attachment silently no-ops.
"""

from __future__ import annotations

import inspect
from typing import Any

import structlog

from nexus.guardrails.base import BaseGuardrail, GuardContext
from nexus.guardrails.constitutional import ConstitutionalGuard
from nexus.guardrails.injection import InjectionGuard
from nexus.guardrails.llamaguard import LlamaGuardGuard
from nexus.guardrails.pii import RegexPIIGuard
from nexus.observability.tracing import GuardrailResult, current_trace

_log = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Built-in registry
# ---------------------------------------------------------------------------
#
# ``name → class`` for the guardrails that ship in-repo.  Users can extend
# by passing a custom map to :meth:`GuardrailPipeline.from_config`.

BUILT_IN_GUARDRAILS: dict[str, type[BaseGuardrail]] = {
    "pii": RegexPIIGuard,
    "pii:regex": RegexPIIGuard,
    "pii_detector": RegexPIIGuard,  # spec-name alias
    "injection": InjectionGuard,
    "injection:heuristic": InjectionGuard,
    "prompt_injection": InjectionGuard,  # spec-name alias
    "llamaguard": LlamaGuardGuard,
    "safety:llamaguard": LlamaGuardGuard,
    "llama_guard": LlamaGuardGuard,
    "constitutional": ConstitutionalGuard,
    "safety:constitutional": ConstitutionalGuard,
    "constitutional_ai": ConstitutionalGuard,
}


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class GuardrailPipeline:
    """Runs a chain of input rules + a chain of output rules."""

    def __init__(
        self,
        input_rules: list[BaseGuardrail] | None = None,
        output_rules: list[BaseGuardrail] | None = None,
    ) -> None:
        # Filter defensively — if a caller passed a rule that doesn't apply
        # to a stage (e.g. injection on output), drop it silently rather
        # than letting it run and log a warning per request.
        self._input_rules: list[BaseGuardrail] = [
            r for r in (input_rules or []) if r.applies_to("input")
        ]
        self._output_rules: list[BaseGuardrail] = [
            r for r in (output_rules or []) if r.applies_to("output")
        ]

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_config(
        cls,
        config: Any,
        *,
        registry: dict[str, type[BaseGuardrail]] | None = None,
        dependencies: dict[str, Any] | None = None,
    ) -> "GuardrailPipeline":
        """Build a pipeline from a :class:`~nexus.config.GuardrailsConfig`.

        Args:
            config:       The guardrails config section (input / output
                          rule lists).
            registry:     Name → class map.  Defaults to :data:`BUILT_IN_GUARDRAILS`.
            dependencies: Shared runtime objects rule constructors may
                          request by parameter name.  Common keys:
                          ``registry`` (:class:`BackendRegistry`),
                          ``pipeline`` (:class:`RouterPipeline`).  Only
                          rules whose ``__init__`` declares a matching
                          parameter receive the injection — LlamaGuard picks
                          up ``registry``; PII/injection rules ignore it.

        Unknown guardrail names + dependency-injection failures are logged
        and skipped — a single misconfigured rule must not brick the layer.
        """
        reg = registry or BUILT_IN_GUARDRAILS
        deps = dependencies or {}

        input_rules = [
            r for r in (_build_rule(rc, reg, deps) for rc in config.input) if r is not None
        ]
        output_rules = [
            r for r in (_build_rule(rc, reg, deps) for rc in config.output) if r is not None
        ]
        return cls(input_rules=input_rules, output_rules=output_rules)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def check_input(
        self,
        content: str,
        *,
        trace_id: str | None = None,
        task_type: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[str, bool, list[GuardrailResult]]:
        """Run input guardrails on ``content``.

        Returns:
            ``(content_after_masks, blocked, results)``.  ``content`` is the
            possibly-masked string to hand off to routing/generation.
            ``blocked=True`` means a rule voted ``block`` — the caller must
            NOT proceed to generate.
        """
        return await self._run(
            content=content,
            rules=self._input_rules,
            stage="input",
            trace_id=trace_id,
            model=None,
            task_type=task_type,
            original_prompt=content,
            metadata=metadata,
        )

    async def check_output(
        self,
        content: str,
        *,
        trace_id: str | None = None,
        model: str | None = None,
        task_type: str | None = None,
        original_prompt: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[str, bool, list[GuardrailResult]]:
        """Run output guardrails on the generated content.

        Same shape as :meth:`check_input`.  A ``blocked=True`` here means
        the response was rejected — the caller should overwrite the
        response content with a content-filter notice.

        ``original_prompt`` is the user's original ask, forwarded so rules
        like Constitutional AI can critique the response against it.
        """
        return await self._run(
            content=content,
            rules=self._output_rules,
            stage="output",
            trace_id=trace_id,
            model=model,
            task_type=task_type,
            original_prompt=original_prompt,
            metadata=metadata,
        )

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @property
    def input_rule_names(self) -> list[str]:
        return [r.name for r in self._input_rules]

    @property
    def output_rule_names(self) -> list[str]:
        return [r.name for r in self._output_rules]

    def is_empty(self) -> bool:
        return not (self._input_rules or self._output_rules)

    # ==================================================================
    # Internals
    # ==================================================================

    async def _run(
        self,
        *,
        content: str,
        rules: list[BaseGuardrail],
        stage: str,
        trace_id: str | None,
        model: str | None,
        task_type: str | None,
        original_prompt: str | None,
        metadata: dict[str, Any] | None,
    ) -> tuple[str, bool, list[GuardrailResult]]:
        if not rules:
            return content, False, []

        ctx = GuardContext(
            stage=stage,  # type: ignore[arg-type]
            trace_id=trace_id,
            model=model,
            task_type=task_type,
            original_prompt=original_prompt,
            metadata=metadata or {},
        )

        current = content
        results: list[GuardrailResult] = []
        blocked = False

        for rule in rules:
            try:
                result = await rule.check(current, ctx)
            except Exception as exc:  # noqa: BLE001
                _log.warning(
                    "guardrail.check_failed",
                    guardrail=rule.name,
                    stage=stage,
                    error=str(exc)[:200],
                )
                # A broken rule must not block the request.  Record a
                # synthetic pass so the trace shows what went wrong.
                result = GuardrailResult(
                    guardrail_name=rule.name,
                    stage=stage,  # type: ignore[arg-type]
                    passed=True,
                    action="log",
                    findings=[],
                    reason=f"guardrail raised: {type(exc).__name__}: {exc}",
                )

            results.append(result)
            _attach_to_trace(result)

            if result.action == "block":
                blocked = True
                break
            # Both mask and revise return updated content that downstream
            # rules should see.
            if result.action in ("mask", "revise") and result.modified_content is not None:
                current = result.modified_content

        return current, blocked, results


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_rule(
    rule_config: Any,
    registry: dict[str, type[BaseGuardrail]],
    dependencies: dict[str, Any],
) -> BaseGuardrail | None:
    """Instantiate one guardrail from a ``GuardrailRuleConfig`` entry.

    Auto-injects any ``dependencies`` whose keys match the constructor's
    keyword-only parameters.  Returns ``None`` on unknown name, missing
    required dependency, or construction failure — all logged.
    """
    name = rule_config.name
    cls = registry.get(name)
    if cls is None:
        _log.warning(
            "guardrail.unknown_rule",
            name=name,
            known=sorted(registry.keys()),
        )
        return None

    kwargs: dict[str, Any] = dict(rule_config.config or {})

    # Signature inspection: which dependencies does this class want?
    try:
        sig = inspect.signature(cls.__init__)
    except (TypeError, ValueError):
        sig = None

    if sig is not None:
        for dep_name, dep_value in dependencies.items():
            if dep_name in sig.parameters and dep_name not in kwargs:
                kwargs[dep_name] = dep_value

        # Detect required dependencies the caller didn't supply.
        missing: list[str] = []
        for param_name, param in sig.parameters.items():
            if param_name in ("self", "mode"):
                continue
            if param.default is not inspect.Parameter.empty:
                continue
            if param.kind in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            ):
                continue
            if param_name in kwargs:
                continue
            missing.append(param_name)
        if missing:
            _log.warning(
                "guardrail.missing_required_dependency",
                name=name,
                missing=missing,
                available=sorted(dependencies.keys()),
                hint="pass the dependency to GuardrailPipeline.from_config",
            )
            return None

    try:
        return cls(mode=rule_config.mode, **kwargs)
    except Exception as exc:  # noqa: BLE001
        _log.warning(
            "guardrail.construct_failed",
            name=name,
            error=str(exc)[:200],
        )
        return None


def _attach_to_trace(result: GuardrailResult) -> None:
    """Append a result to the enclosing trace, if any."""
    tr = current_trace()
    if tr is None:
        return
    tr.add_guardrail_result(result)
