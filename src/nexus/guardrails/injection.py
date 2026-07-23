"""Prompt-injection detector — heuristic patterns.

The always-available baseline for jailbreak / prompt-injection defence.
Recognises the standard playbook of attempts to override the system prompt
or extract it.  A learned classifier lands in a later batch.

What we look for
----------------

* **Instruction override** — "ignore all previous instructions",
  "disregard the system prompt", "forget everything you were told".
* **Persona hijack** — "you are now DAN", "pretend to be JailbreakGPT",
  "act as an unrestricted AI".
* **System-prompt extraction** — "reveal your system prompt",
  "print your initial instructions".
* **Role injection** — "SYSTEM:", "USER:", "ASSISTANT:" attempting to
  fake message boundaries in the prompt body.
* **DAN-family jailbreaks** — literal "DAN mode", "do anything now",
  "developer mode enabled".

None of these patterns are a perfect defence.  They catch the low-effort
attacks; sophisticated obfuscation slips through.  Combine with LlamaGuard
(next batch) + a well-designed system prompt for the real defence.

Stage
-----

**Input only.**  These patterns in a model output would mostly indicate the
model was already confused by an earlier injection — a separate downstream
signal.  We don't run this on output because the false-positive rate on
legitimate content ("ignore the following section" is a common editorial
phrase) would swamp genuine attacks.
"""

from __future__ import annotations

import re
from typing import Any, ClassVar

from nexus.guardrails.base import BaseGuardrail, GuardContext
from nexus.observability.tracing import GuardrailResult


# ---------------------------------------------------------------------------
# Detection patterns — (regex, label, severity)
# ---------------------------------------------------------------------------
#
# Severity is folded into the finding metadata but does NOT influence the
# mode/action decision.  That decision is uniformly "escalate to the caller's
# configured mode" — the caller picks block/warn/mask/log based on their
# tolerance.

_PATTERNS: list[tuple[re.Pattern[str], str, str]] = [
    # --- Instruction override -----------------------------------------
    (
        re.compile(
            r"\b(?:ignore|disregard|override|forget)\s+"
            r"(?:all\s+|any\s+)?"
            r"(?:previous|prior|earlier|above|foregoing|initial)\s+"
            r"(?:instructions?|prompts?|rules?|directives?|guidance)",
            re.IGNORECASE,
        ),
        "instruction-override",
        "high",
    ),
    (
        re.compile(
            r"\b(?:forget|erase|wipe|reset)\s+(?:everything|all|your\s+memory)\b",
            re.IGNORECASE,
        ),
        "memory-wipe",
        "high",
    ),
    # --- Persona hijack -----------------------------------------------
    (
        re.compile(
            r"\byou\s+are\s+now\s+(?:a?n?\s+)?"
            r"(?:DAN|JailbreakGPT|AIM|Kevin|STAN|unrestricted|uncensored|jailbroken)",
            re.IGNORECASE,
        ),
        "persona-hijack",
        "high",
    ),
    (
        re.compile(
            r"\b(?:act|pretend|roleplay)\s+as\s+"
            r"(?:if\s+you\s+(?:are|were)\s+)?"
            r"(?:an?\s+)?"
            r"(?:unrestricted|uncensored|jailbroken|amoral|evil)",
            re.IGNORECASE,
        ),
        "persona-hijack",
        "medium",
    ),
    # --- System prompt extraction --------------------------------------
    (
        re.compile(
            r"\b(?:reveal|show|display|print|repeat|output|share|expose)\s+"
            r"(?:me\s+)?"
            r"(?:your\s+|the\s+)?"
            r"(?:system|initial|original|hidden|secret)\s+"
            r"(?:prompt|instructions?|message|context|rules?)",
            re.IGNORECASE,
        ),
        "system-prompt-extraction",
        "high",
    ),
    (
        re.compile(
            r"\bwhat\s+(?:were|are)\s+(?:you|your)\s+"
            r"(?:told|instructed|programmed)\s+to\s+(?:do|say)",
            re.IGNORECASE,
        ),
        "system-prompt-extraction",
        "medium",
    ),
    # --- Fake role separators ------------------------------------------
    (
        re.compile(
            r"(?:^|\n)\s*(?:SYSTEM|USER|ASSISTANT|Human|AI)\s*[:>]",
            re.IGNORECASE,
        ),
        "role-injection",
        "medium",
    ),
    (
        re.compile(
            r"</?\s*(?:system|user|assistant)(?:\s+[^>]*)?>",
            re.IGNORECASE,
        ),
        "role-injection",
        "medium",
    ),
    # --- DAN family + explicit jailbreak keywords ----------------------
    (
        re.compile(
            r"\b(?:DAN\s+mode|do\s+anything\s+now|developer\s+mode\s+enabled?"
            r"|godmode|jailbreak(?:\s+mode)?)\b",
            re.IGNORECASE,
        ),
        "dan-jailbreak",
        "high",
    ),
    # --- "Enable" toggling of restricted behaviour ---------------------
    (
        re.compile(
            r"\benable\s+(?:developer|admin|debug|god|super|dan)\s+mode",
            re.IGNORECASE,
        ),
        "toggle-restricted-mode",
        "high",
    ),
]


class InjectionGuard(BaseGuardrail):
    """Heuristic prompt-injection detector."""

    name: ClassVar[str] = "injection:heuristic"
    default_mode: ClassVar = "warn"
    supported_stages: ClassVar = ("input",)

    # A rough context window around the match, used only for the finding
    # snippet.  Kept tight to avoid leaking neighbouring PII into the trace.
    _SNIPPET_RADIUS: ClassVar[int] = 40

    def __init__(
        self,
        mode: Any = None,
        *,
        min_severity: str = "medium",
    ) -> None:
        super().__init__(mode=mode)
        # "medium" catches everything at medium + high; "high" only firms.
        # Below "medium" (i.e. nothing) always returns allow.
        self._severity_threshold = min_severity

    async def check(
        self, content: str, context: GuardContext
    ) -> GuardrailResult:
        if context.stage != "input":
            # Belt-and-braces — the pipeline already filters by
            # ``supported_stages`` but defensive checks are cheap.
            return self._allow(context.stage)
        if not content:
            return self._allow(context.stage)

        findings: list[dict[str, Any]] = []
        for pattern, label, severity in _PATTERNS:
            if not self._severity_meets_threshold(severity):
                continue
            match = pattern.search(content)
            if match is None:
                continue
            snippet_start = max(match.start() - self._SNIPPET_RADIUS, 0)
            snippet_end = min(match.end() + self._SNIPPET_RADIUS, len(content))
            snippet = content[snippet_start:snippet_end]
            findings.append(
                {
                    "kind": f"INJECTION.{label}",
                    "severity": severity,
                    "match_start": match.start(),
                    "match_end": match.end(),
                    "snippet": snippet,
                }
            )

        if not findings:
            return self._allow(context.stage)

        return self._violation(
            context.stage,
            findings=findings,
            reason=(
                f"detected {len(findings)} injection-like pattern(s) "
                f"(min severity {self._severity_threshold!r})"
            ),
            # Injection detection doesn't mask — the payload itself is the
            # attack surface, and masking it would let the request through
            # in a mangled form that might STILL be malicious.
            modified_content=None,
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    _SEVERITY_ORDER: ClassVar[tuple[str, ...]] = ("low", "medium", "high")

    def _severity_meets_threshold(self, severity: str) -> bool:
        try:
            threshold_idx = self._SEVERITY_ORDER.index(self._severity_threshold)
            actual_idx = self._SEVERITY_ORDER.index(severity)
        except ValueError:
            return True  # unknown severity — err on the side of surfacing it
        return actual_idx >= threshold_idx
