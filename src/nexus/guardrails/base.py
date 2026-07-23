"""Guardrail protocol + shared record types.

Every rule inherits :class:`BaseGuardrail` and implements ``check``.  The
return type — :class:`~nexus.observability.GuardrailResult` — is defined in
the observability subsystem because it's a persisted record (one row per
result in the ``guardrail_results`` table).

Design invariants
-----------------

* **Guardrails never raise** during a normal check.  Failures (regex error,
  optional-backend down) are caught and downgraded to an "allow with error
  reason" result — a broken guardrail must not brick every generation.
* **Idempotency** — a rule can be called multiple times on the same content
  and returns the same result.  Enables retries and dry-runs.
* **Content is opaque** — rules receive the raw text; they don't get access
  to backend state, sessions, or other subsystems.  Composition happens at
  the pipeline level.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal

import structlog

from nexus.observability.tracing import GuardrailResult

_log = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Context
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class GuardContext:
    """Everything a guardrail knows about the request being checked.

    Passed into :meth:`BaseGuardrail.check` — the rule inspects only what it
    needs.  Kept small on purpose: too much context tempts rules into
    reaching for state they shouldn't touch.
    """

    stage: Literal["input", "output"]
    """Which phase of the pipeline is running.  Rules can be stage-scoped
    (injection detection makes sense pre-generation; toxicity post-generation)."""

    trace_id: str | None = None
    """Populated when called inside a trace scope; ``None`` for dry runs."""

    model: str | None = None
    """Qualified model that produced the content (output stage only).
    ``None`` on input."""

    task_type: str | None = None
    """The router-classified task type, when known."""

    original_prompt: str | None = None
    """The user's original prompt.  Available on both input and output stages —
    on output, rules like Constitutional AI critique the response against the
    original ask."""

    metadata: dict[str, Any] = field(default_factory=dict)
    """Free-form kwargs — user context, session id, etc.  Rules ignore
    keys they don't recognise."""


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------


GuardMode = Literal["block", "mask", "warn", "log", "revise"]
"""Behaviour when a rule detects a violation.

* ``block``  — abort the request (input) or replace the response (output).
* ``mask``   — replace matched spans with a redaction token; continue.
* ``warn``   — flag on the trace + log; continue.
* ``log``    — silent record; continue.
* ``revise`` — replace the content wholesale with a model-generated
               revision (Constitutional AI style).  Output stage only.
"""


class BaseGuardrail(ABC):
    """Abstract base for every guardrail rule."""

    # ---- Class-level metadata (override in subclass) -------------------

    name: ClassVar[str] = "base"
    """Unique-ish identifier used in config + traces.  Convention:
    lowercase snake_case, colon-separated categories (``"pii:regex"``,
    ``"safety:llamaguard"``)."""

    default_mode: ClassVar[GuardMode] = "warn"
    """Fallback mode if none supplied at construction."""

    supported_stages: ClassVar[tuple[str, ...]] = ("input", "output")
    """Stages this rule can meaningfully run at.  Injection detection is
    ``("input",)`` only; PII detection covers both."""

    # ---- Constructor + shared machinery -------------------------------

    def __init__(self, mode: GuardMode | None = None, **kwargs: Any) -> None:
        self.mode: GuardMode = mode or self.default_mode
        # kwargs accepted for subclass-specific configuration; the base
        # simply stashes anything unknown so subclasses can grab it via
        # ``getattr`` if needed.  Individual guardrails should still declare
        # their own ``__init__`` for explicit parameters.
        self._extra: dict[str, Any] = kwargs

    def applies_to(self, stage: str) -> bool:
        """Whether this rule wants to run at ``stage``."""
        return stage in self.supported_stages

    @abstractmethod
    async def check(
        self, content: str, context: GuardContext
    ) -> GuardrailResult: ...

    # ---- Helpers subclasses use to build results ----------------------

    def _allow(self, stage: Literal["input", "output"]) -> GuardrailResult:
        """Build a passing result — no findings, no action."""
        return GuardrailResult(
            guardrail_name=self.name,
            stage=stage,
            passed=True,
            action="allow",
            findings=[],
            reason=None,
            modified_content=None,
        )

    def _violation(
        self,
        stage: Literal["input", "output"],
        *,
        findings: list[dict[str, Any]],
        reason: str,
        modified_content: str | None = None,
    ) -> GuardrailResult:
        """Build a violation result whose action follows ``self.mode``.

        Encapsulates the mode → action mapping so subclasses stay focused on
        detection logic and don't reinvent the block/mask/warn/log choice.
        """
        action: Literal["allow", "block", "mask", "warn", "log", "revise"]
        if self.mode == "block":
            action = "block"
        elif self.mode == "mask":
            action = "mask"
        elif self.mode == "revise":
            action = "revise"
        elif self.mode == "warn":
            action = "warn"
        else:
            action = "log"

        # ``passed`` is False only when we're actively blocking; other actions
        # let the request through with modifications or annotations.
        passed = action != "block"

        # Mask/revise modes without a ``modified_content`` argument are subclass
        # bugs; we downgrade to warn rather than let the pipeline forward stale
        # text.
        if action in ("mask", "revise") and modified_content is None:
            _log.warning(
                "guardrail.modification_without_content",
                guardrail=self.name,
                stage=stage,
                action=action,
                hint="downgrading to 'warn' — subclass should return modified_content",
            )
            action = "warn"
            modified_content = None

        return GuardrailResult(
            guardrail_name=self.name,
            stage=stage,
            passed=passed,
            action=action,
            findings=findings,
            reason=reason,
            modified_content=modified_content if action in ("mask", "revise") else None,
        )
