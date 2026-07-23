"""Regex-based PII detector.

The always-available baseline.  Ships as an in-repo module with no external
dependencies so it works on a fresh install.  A Presidio-backed
:class:`PresidioPIIGuard` lands in a later batch under the ``[guardrails]``
extra for higher accuracy.

Detected entities
-----------------

* ``EMAIL``       — standard email addresses.
* ``PHONE_US``    — US-format phone numbers with optional country code + separators.
* ``SSN``         — US Social Security numbers (``XXX-XX-XXXX``).
* ``CREDIT_CARD`` — 13-16 digit runs with optional spaces / dashes (Luhn NOT
                    validated to keep the check cheap — over-flagging is
                    preferred to under-flagging on the safe side).
* ``IPV4``        — dotted-quad addresses.  Useful for masking log lines.
* ``API_KEY``     — high-entropy alphanumeric tokens matching common secret
                    patterns (``sk-...``, ``ghp_...``, etc.).

Mask mode
---------

Matches are replaced with ``[REDACTED:KIND]``.  The redaction preserves the
kind but not the length or format — deliberate: an "attacker" reading
downstream logs shouldn't be able to reconstruct the value from position
metadata.  Findings still carry ``start`` / ``end`` / ``value_length`` for
audit.
"""

from __future__ import annotations

import re
from typing import Any, ClassVar

from nexus.guardrails.base import BaseGuardrail, GuardContext
from nexus.observability.tracing import GuardrailResult


# ---------------------------------------------------------------------------
# Detection patterns
# ---------------------------------------------------------------------------
#
# Deliberately simple: the goal is high-recall broad coverage.  Precision
# tuning + Luhn validation lands with the Presidio integration where those
# come as prebuilt components.

_PATTERNS: dict[str, re.Pattern[str]] = {
    "EMAIL": re.compile(
        r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"
    ),
    "PHONE_US": re.compile(
        r"(?:(?<!\d)(?:\+?1[-.\s]?)?"      # optional +1 / 1 country code
        r"\(?[2-9]\d{2}\)?[-.\s]?"          # 3-digit area code (not leading 0/1)
        r"[2-9]\d{2}[-.\s]?"                # 3-digit exchange
        r"\d{4}(?!\d))"                    # 4-digit line + boundary
    ),
    "SSN": re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b"),
    "CREDIT_CARD": re.compile(
        r"\b(?:\d[ \-]?){13,15}\d\b"        # 14-16 digits with optional grouping
    ),
    "IPV4": re.compile(
        r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}"
        r"(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b"
    ),
    "API_KEY": re.compile(
        r"\b(?:sk-[A-Za-z0-9_\-]{20,}"       # OpenAI-style
        r"|ghp_[A-Za-z0-9]{30,}"             # GitHub PATs
        r"|github_pat_[A-Za-z0-9_]{40,}"     # newer GitHub PATs
        r"|xox[baprs]-[A-Za-z0-9\-]{20,}"    # Slack tokens
        r"|AKIA[0-9A-Z]{16}"                 # AWS access keys
        r"|hf_[A-Za-z0-9]{30,})"             # HuggingFace tokens
        r"\b"
    ),
}


class RegexPIIGuard(BaseGuardrail):
    """PII detector using compiled regex patterns.  Zero deps."""

    name: ClassVar[str] = "pii:regex"
    default_mode: ClassVar = "mask"
    supported_stages: ClassVar = ("input", "output")

    # The set of entity kinds this instance is configured to detect.  When
    # unset in ``__init__``, every entity in ``_PATTERNS`` is used.
    def __init__(
        self,
        mode: Any = None,
        *,
        entities: list[str] | None = None,
        redaction_template: str = "[REDACTED:{kind}]",
    ) -> None:
        super().__init__(mode=mode)
        if entities is None:
            self._entities = list(_PATTERNS.keys())
        else:
            unknown = [e for e in entities if e not in _PATTERNS]
            if unknown:
                # Don't crash — just warn.  A caller shipping a future entity
                # name gets ignored gracefully.
                import structlog

                structlog.get_logger(__name__).warning(
                    "pii.unknown_entities",
                    unknown=unknown,
                    known=sorted(_PATTERNS.keys()),
                )
            self._entities = [e for e in entities if e in _PATTERNS]
        self._redaction_template = redaction_template

    async def check(
        self, content: str, context: GuardContext
    ) -> GuardrailResult:
        if not content:
            return self._allow(context.stage)

        findings: list[dict[str, Any]] = []
        # Collect all matches per pattern first so we can apply masks
        # in a single pass (avoids mutating positions during iteration).
        replacements: list[tuple[int, int, str, str]] = []  # (start, end, kind, original)
        for kind in self._entities:
            pattern = _PATTERNS[kind]
            for match in pattern.finditer(content):
                findings.append(
                    {
                        "kind": f"PII.{kind}",
                        "start": match.start(),
                        "end": match.end(),
                        "value_length": len(match.group(0)),
                    }
                )
                replacements.append((match.start(), match.end(), kind, match.group(0)))

        if not findings:
            return self._allow(context.stage)

        modified: str | None = None
        if self.mode == "mask":
            # Sort by start position descending so replacements don't shift
            # the offsets of not-yet-processed matches.
            replacements.sort(key=lambda r: r[0], reverse=True)
            modified = content
            for start, end, kind, _ in replacements:
                token = self._redaction_template.format(kind=kind)
                modified = modified[:start] + token + modified[end:]

        return self._violation(
            context.stage,
            findings=findings,
            reason=f"detected {len(findings)} PII entities across {len({f['kind'] for f in findings})} kinds",
            modified_content=modified,
        )
