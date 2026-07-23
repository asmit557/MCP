"""Guardrails — configurable pre/post filter chain for every generation.

M3 surface:

* :class:`BaseGuardrail`      — abstract base every rule inherits.
* :class:`GuardContext`       — per-request context passed to each rule.
* :class:`RegexPIIGuard`      — regex-based PII detection (email, phone, SSN,
                                credit card, IPv4).  No external deps.  A
                                Presidio-backed upgrade lands in a later batch.
* :class:`InjectionGuard`     — heuristic prompt-injection detection
                                (ignore-previous, DAN-style jailbreaks,
                                system-prompt extraction).
* :class:`GuardrailPipeline`  — orchestrator: runs input rules, threads
                                masked content between them, runs output rules,
                                auto-attaches results to the current trace.

Router pipeline integration
---------------------------

:class:`~nexus.router.pipeline.RouterPipeline` calls
``guardrails.check_input`` BEFORE the router picks a model and
``guardrails.check_output`` AFTER the backend responds.  A ``block`` action
short-circuits with a synthetic ``content_filter`` response; ``mask``
propagates the sanitised content through the rest of the pipeline.

Coming later:

* :mod:`nexus.guardrails.llamaguard`     — safety classification via a
                                            local LlamaGuard model.
* :mod:`nexus.guardrails.constitutional` — critique + revise loop (F23).
* :mod:`nexus.guardrails.presidio`       — the polished PII detector.
"""

from __future__ import annotations

from nexus.guardrails.base import BaseGuardrail, GuardContext
from nexus.guardrails.constitutional import ConstitutionalGuard, CritiqueResult
from nexus.guardrails.injection import InjectionGuard
from nexus.guardrails.llamaguard import LlamaGuardGuard, SafetyVerdict
from nexus.guardrails.pii import RegexPIIGuard
from nexus.guardrails.pipeline import BUILT_IN_GUARDRAILS, GuardrailPipeline

__all__ = [
    "BUILT_IN_GUARDRAILS",
    "BaseGuardrail",
    "ConstitutionalGuard",
    "CritiqueResult",
    "GuardContext",
    "GuardrailPipeline",
    "InjectionGuard",
    "LlamaGuardGuard",
    "RegexPIIGuard",
    "SafetyVerdict",
]
