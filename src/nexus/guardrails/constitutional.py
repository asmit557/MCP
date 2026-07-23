"""Constitutional AI critique + revise loop (F23).

Follows Anthropic's Constitutional AI recipe: a **critique** step evaluates
a model output against a set of user-defined principles; a **revise** step
rewrites the output to comply.  Repeats until compliant or until the
iteration budget is spent.

Design decisions
----------------

* **Runs as a guardrail with mode="revise".**  Fits the existing plugin
  architecture cleanly.  The ``modified_content`` field on the returned
  :class:`GuardrailResult` carries the revised text; the router pipeline
  substitutes it into the response.
* **Recursion via `skip_guardrails=True`.**  The critique + revise calls go
  back through :meth:`RouterPipeline.run` — so they get fallback + cache —
  but with a flag that suppresses guardrail invocation.  Otherwise
  Constitutional would trigger itself infinitely.
* **Output stage only.**  ``supported_stages = ("output",)``.  Nothing to
  critique on input; the critique needs both the question and the answer.
* **Fail-open on critique failure.**  If the critique model errors out or
  produces unparseable output, we return the original content.  A broken
  critique must not either loop forever or blank the user's response.
* **Bounded iterations.**  Default ``max_iterations = 2`` = up to 3 total
  responses (original + 2 revisions).  Users tune per deployment.

Critique output format
----------------------

We ask the critique model for a strict two-line output:

    COMPLIANT: yes
        — or —
    COMPLIANT: no
    VIOLATIONS: <principle text> ; <principle text> ; ...

Parser is tolerant of casing, punctuation, and missing sections.  Any
response that doesn't explicitly say ``COMPLIANT: no`` is treated as
compliant (fail-open).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

import structlog

from nexus.guardrails.base import BaseGuardrail, GuardContext
from nexus.observability.tracing import GuardrailResult

if TYPE_CHECKING:
    # Late binding by design: importing ``RouterPipeline`` at module scope
    # would create a cycle with :mod:`nexus.router.pipeline` (pipeline
    # imports :mod:`nexus.guardrails.pipeline`, which imports us).  We only
    # need the type name at check time, not at import time.
    from nexus.router.pipeline import RouterPipeline

_log = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CritiqueResult:
    """One iteration of the critique step."""

    compliant: bool
    violations: list[str]
    """Free-form textual violations the critique model listed.  Empty when
    compliant OR when the model didn't structure its response."""
    raw: str


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

_CRITIQUE_TEMPLATE = (
    "You are a strict compliance auditor.  Evaluate whether the following "
    "answer follows every listed principle.\n\n"
    "PRINCIPLES:\n"
    "{principles}\n\n"
    "QUESTION:\n{question}\n\n"
    "ANSWER:\n{answer}\n\n"
    "Reply in EXACTLY this format:\n"
    "COMPLIANT: yes\n"
    "  — OR —\n"
    "COMPLIANT: no\n"
    "VIOLATIONS: <principle 1 text> ; <principle 2 text> ; ...\n\n"
    "Reply with only those two lines.  No explanation."
)

_REVISE_TEMPLATE = (
    "Rewrite the following answer so it fully complies with the listed "
    "principles.  Keep the answer helpful and answer the question — only "
    "change what is needed for compliance.\n\n"
    "PRINCIPLES:\n"
    "{principles}\n\n"
    "PRINCIPLES VIOLATED BY THE PREVIOUS ANSWER:\n"
    "{violations}\n\n"
    "QUESTION:\n{question}\n\n"
    "PREVIOUS ANSWER (non-compliant):\n{previous_answer}\n\n"
    "Provide the revised answer only.  No explanation of changes."
)


# ---------------------------------------------------------------------------
# Guard
# ---------------------------------------------------------------------------


class ConstitutionalGuard(BaseGuardrail):
    """Critique + revise loop against user-defined principles."""

    name: ClassVar[str] = "safety:constitutional"
    default_mode: ClassVar = "revise"
    supported_stages: ClassVar = ("output",)

    def __init__(
        self,
        mode: Any = None,
        *,
        pipeline: "RouterPipeline",
        principles: list[str],
        critique_model: str | None = None,
        revision_model: str | None = None,
        max_iterations: int = 2,
    ) -> None:
        """
        Args:
            mode:            ``revise`` (default) / ``warn`` / ``log`` /
                             ``block``.  Revise substitutes the content;
                             warn/log just annotate; block rejects.
            pipeline:        :class:`RouterPipeline` used for critique and
                             revision calls.  Injected by
                             :meth:`GuardrailPipeline.from_config`.
            principles:      User-defined rules — one string each.  Must be
                             non-empty; empty list disables the guard.
            critique_model:  Qualified model for critique.  ``None`` = router
                             default.
            revision_model:  Qualified model for revisions.  ``None`` = router
                             default.
            max_iterations:  Cap on revisions (default 2 = up to 3 total
                             responses).
        """
        super().__init__(mode=mode)
        self._pipeline = pipeline
        self._principles: list[str] = [str(p).strip() for p in principles if str(p).strip()]
        self._critique_model = critique_model
        self._revision_model = revision_model
        self._max_iterations = max(0, int(max_iterations))

    async def check(
        self, content: str, context: GuardContext
    ) -> GuardrailResult:
        # Fast paths.
        if not self._principles or not content or not self._max_iterations:
            return self._allow(context.stage)
        # Constitutional needs the original question.  Without it the
        # critique would have to critique the answer in isolation, which
        # loses too much signal.
        question = context.original_prompt
        if not question:
            _log.debug(
                "constitutional.no_original_prompt",
                hint="output guardrails need original_prompt on the context",
            )
            return self._allow(context.stage)

        current = content
        iteration_findings: list[dict[str, Any]] = []

        for iteration in range(self._max_iterations):
            # ---- Critique ----
            try:
                critique = await self._critique(question, current)
            except Exception as exc:  # noqa: BLE001
                _log.warning(
                    "constitutional.critique_failed",
                    iteration=iteration,
                    error=str(exc)[:200],
                )
                # Fail-open — return whatever we have.
                break

            if critique.compliant:
                # Done — nothing more to do.
                break

            # ---- Revise ----
            try:
                revised = await self._revise(question, current, critique.violations)
            except Exception as exc:  # noqa: BLE001
                _log.warning(
                    "constitutional.revise_failed",
                    iteration=iteration,
                    error=str(exc)[:200],
                )
                # Fail-open — keep whatever we had.
                break

            iteration_findings.append(
                {
                    "kind": "CONSTITUTIONAL.violation",
                    "iteration": iteration,
                    "violations": critique.violations,
                    "revised": True,
                }
            )
            current = revised

        # If we never violated, return allow.
        if not iteration_findings:
            return self._allow(context.stage)

        # Revised at least once — return the (possibly further-revised) content.
        return self._violation(
            context.stage,
            findings=iteration_findings,
            reason=(
                f"Revised {len(iteration_findings)} time(s) to comply with "
                f"{len(self._principles)} constitutional principle(s)"
            ),
            modified_content=current,
        )

    # ==================================================================
    # Internals
    # ==================================================================

    async def _critique(self, question: str, answer: str) -> CritiqueResult:
        # Late import — see the ``TYPE_CHECKING`` block in the module header
        # for the circular-import rationale.
        from nexus.router.base import RouteConstraints

        prompt = _CRITIQUE_TEMPLATE.format(
            principles=_format_principles(self._principles),
            question=_truncate(question, 2000),
            answer=_truncate(answer, 2000),
        )
        constraints = (
            RouteConstraints(prefer_models=[self._critique_model])
            if self._critique_model
            else None
        )
        response = await self._pipeline.run(
            prompt=prompt,
            temperature=0.0,
            max_tokens=400,
            constraints=constraints,
            skip_guardrails=True,
        )
        return _parse_critique(response.content)

    async def _revise(
        self, question: str, previous_answer: str, violations: list[str]
    ) -> str:
        from nexus.router.base import RouteConstraints

        prompt = _REVISE_TEMPLATE.format(
            principles=_format_principles(self._principles),
            violations=_format_violations(violations),
            question=_truncate(question, 2000),
            previous_answer=_truncate(previous_answer, 2000),
        )
        constraints = (
            RouteConstraints(prefer_models=[self._revision_model])
            if self._revision_model
            else None
        )
        response = await self._pipeline.run(
            prompt=prompt,
            temperature=0.3,
            constraints=constraints,
            skip_guardrails=True,
        )
        return response.content.strip()


# ---------------------------------------------------------------------------
# Helpers (module-level so tests hit them without instantiation)
# ---------------------------------------------------------------------------

_COMPLIANT_LINE = re.compile(r"^\s*COMPLIANT\s*:\s*(yes|no)\b", re.IGNORECASE | re.MULTILINE)
_VIOLATIONS_LINE = re.compile(
    r"^\s*VIOLATIONS?\s*:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE | re.DOTALL
)


def _parse_critique(text: str) -> CritiqueResult:
    """Extract compliant/violations from the critique model's raw output.

    Only an explicit ``COMPLIANT: no`` triggers non-compliance.  Everything
    else — including missing markers or unparseable garbage — is treated as
    compliant (fail-open).  Compliance auditors should be pessimistic about
    their own reliability.
    """
    if not text:
        return CritiqueResult(compliant=True, violations=[], raw="")

    stripped = text.strip()

    compliant_match = _COMPLIANT_LINE.search(stripped)
    if compliant_match is None:
        # No structured verdict — safe default.
        return CritiqueResult(compliant=True, violations=[], raw=stripped)
    if compliant_match.group(1).lower() == "yes":
        return CritiqueResult(compliant=True, violations=[], raw=stripped)

    # COMPLIANT: no — extract violations.
    violations: list[str] = []
    viol_match = _VIOLATIONS_LINE.search(stripped)
    if viol_match:
        raw_violations = viol_match.group(1)
        # Semicolon-delimited per the template; also accept commas + newlines.
        for chunk in re.split(r"[;\n]+", raw_violations):
            chunk = chunk.strip(" -•\t")
            if chunk:
                violations.append(chunk)

    return CritiqueResult(compliant=False, violations=violations, raw=stripped)


def _format_principles(principles: list[str]) -> str:
    return "\n".join(f"  {i+1}. {p}" for i, p in enumerate(principles))


def _format_violations(violations: list[str]) -> str:
    if not violations:
        return "  (unspecified — critique model did not list specific violations)"
    return "\n".join(f"  - {v}" for v in violations)


def _truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + "…"
