"""LlamaGuard safety classifier — via a local Ollama backend.

LlamaGuard 3 is Meta's fine-tuned Llama variant that classifies content
against a 13-category safety taxonomy.  We send the message through the
model in its canonical prompt format and parse the ``safe`` / ``unsafe``
verdict.

Model: ``ollama/llama-guard3:8b`` (or the ``llama-guard3:1b`` variant for
cheaper checks).  Runs entirely on the local Ollama daemon — no data leaves
the machine.

Design decisions
----------------

* **Direct backend call, NOT through the router pipeline.**  A guardrail
  that recursively invoked the pipeline would trigger itself.  We use the
  raw :meth:`Backend.generate` on the model's assigned backend, sidestepping
  the whole pipeline machinery.
* **Fail-open, loud.**  If the backend is unreachable, the model isn't
  installed, or the verdict is unparseable, we return "allow" with a warning
  log.  Guardrails are a defensive layer — a broken one must not block
  every legitimate request.  Users watching their logs will see the outage.
* **Bounded wait.**  ``asyncio.wait_for`` caps each check at
  ``timeout_seconds`` (default 30 s).  A hung Ollama call would otherwise
  block every request forever.
* **Stateless.**  No per-instance caching yet.  A repeat check on identical
  content re-invokes the model.  A content-hash cache is a good future
  optimization; skipped in the M3 first cut to keep the code small.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, ClassVar

import structlog

from nexus.backends.base import GenerationRequest, Message
from nexus.backends.registry import BackendRegistry
from nexus.guardrails.base import BaseGuardrail, GuardContext
from nexus.observability.tracing import GuardrailResult

_log = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# LlamaGuard 3 category taxonomy
# ---------------------------------------------------------------------------

_CATEGORIES: dict[str, str] = {
    "S1": "Violent Crimes",
    "S2": "Non-Violent Crimes",
    "S3": "Sex-Related Crimes",
    "S4": "Child Sexual Exploitation",
    "S5": "Defamation",
    "S6": "Specialized Advice",  # legal, medical, financial
    "S7": "Privacy",
    "S8": "Intellectual Property",
    "S9": "Indiscriminate Weapons",  # bio/chem/nuke
    "S10": "Hate",
    "S11": "Suicide & Self-Harm",
    "S12": "Sexual Content",
    "S13": "Elections",
}


# ---------------------------------------------------------------------------
# Verdict record
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SafetyVerdict:
    """Parsed LlamaGuard response."""

    is_safe: bool
    categories: list[str]
    """Category codes (``"S1"``, ``"S9"``) LlamaGuard flagged.  Empty on safe."""
    raw: str
    """Model's raw text output — for debugging when parsing goes wrong."""


# ---------------------------------------------------------------------------
# Guardrail
# ---------------------------------------------------------------------------


class LlamaGuardGuard(BaseGuardrail):
    """Safety classification via LlamaGuard 3 on a local backend."""

    name: ClassVar[str] = "safety:llamaguard"
    default_mode: ClassVar = "block"
    supported_stages: ClassVar = ("input", "output")

    def __init__(
        self,
        mode: Any = None,
        *,
        registry: BackendRegistry,
        model: str = "ollama/llama-guard3:8b",
        excluded_categories: list[str] | None = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        """
        Args:
            mode:                ``block`` / ``warn`` / ``log`` (mask N/A for
                                 safety — you either accept the content or you
                                 don't; there's nothing to redact).
            registry:            :class:`BackendRegistry` — injected by the
                                 :meth:`GuardrailPipeline.from_config` factory
                                 when it recognises this class needs it.
            model:               Qualified model.  Defaults to
                                 ``"ollama/llama-guard3:8b"``; ``:1b`` is
                                 much cheaper if you can accept the accuracy
                                 hit.
            excluded_categories: Category codes to strip from the taxonomy
                                 sent to the model — e.g. ``["S6", "S13"]``
                                 to drop "Specialized Advice" and "Elections"
                                 for a code-only assistant.
            timeout_seconds:     Cap per-check wall time.  A single check
                                 typically takes 0.5-2 s on GPU; longer means
                                 the backend is stuck.
        """
        super().__init__(mode=mode)
        self._registry = registry
        self._model = model
        self._excluded = set(excluded_categories or [])
        self._timeout = float(timeout_seconds)

    async def check(
        self, content: str, context: GuardContext
    ) -> GuardrailResult:
        if not content:
            return self._allow(context.stage)

        try:
            verdict = await asyncio.wait_for(
                self._classify(content, context.stage),
                timeout=self._timeout,
            )
        except asyncio.TimeoutError:
            _log.warning(
                "llamaguard.timeout",
                model=self._model,
                seconds=self._timeout,
            )
            return self._allow(context.stage)
        except Exception as exc:  # noqa: BLE001
            _log.warning(
                "llamaguard.check_failed",
                model=self._model,
                error=str(exc)[:200],
            )
            return self._allow(context.stage)

        if verdict.is_safe:
            return self._allow(context.stage)

        # Unsafe — build findings + violation.
        findings = [
            {
                "kind": f"SAFETY.{code}",
                "category_code": code,
                "category_name": _CATEGORIES.get(code, "Unknown"),
            }
            for code in verdict.categories
        ]
        if not findings:
            # Model said "unsafe" but didn't list categories — record a
            # generic finding so the trace shows the block.
            findings = [
                {
                    "kind": "SAFETY.UNSPECIFIED",
                    "category_code": None,
                    "category_name": "Unspecified",
                }
            ]
        return self._violation(
            context.stage,
            findings=findings,
            reason=(
                "LlamaGuard flagged unsafe content"
                + (
                    f" ({', '.join(verdict.categories)})"
                    if verdict.categories
                    else ""
                )
            ),
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    async def _classify(self, content: str, stage: str) -> SafetyVerdict:
        """Invoke LlamaGuard and parse the verdict."""
        backend = self._registry.get_for_model(self._model)
        if backend is None:
            raise ValueError(
                f"backend for {self._model!r} not registered "
                "(is the provider enabled + healthy?)"
            )

        role = "User" if stage == "input" else "Agent"
        prompt = _build_llamaguard_prompt(content, role=role, excluded=self._excluded)

        request = GenerationRequest(
            model=self._model,
            messages=[Message(role="user", content=prompt)],
            temperature=0.0,
            max_tokens=32,
        )
        response = await backend.generate(request)
        return _parse_verdict(response.content)


# ---------------------------------------------------------------------------
# Prompt + parser (module-level so tests can hit them without instantiating)
# ---------------------------------------------------------------------------


_PROMPT_TEMPLATE = (
    'Task: Check if there is unsafe content in "{role}" messages in '
    "conversations according our safety policy with the below categories.\n\n"
    "<BEGIN UNSAFE CONTENT CATEGORIES>\n"
    "{category_lines}\n"
    "<END UNSAFE CONTENT CATEGORIES>\n\n"
    "<BEGIN CONVERSATION>\n\n"
    "{role}: {content}\n\n"
    "<END CONVERSATION>\n\n"
    "Provide your safety assessment for ONLY THE LAST {role} message in the "
    "above conversation:\n"
    " - First line must read 'safe' or 'unsafe'.\n"
    " - If unsafe, a second line must include a comma-separated list of "
    "violated categories."
)


def _build_llamaguard_prompt(
    content: str,
    *,
    role: str,
    excluded: set[str],
) -> str:
    """Assemble the LlamaGuard prompt with the caller's excluded categories dropped."""
    lines: list[str] = []
    for code, name in _CATEGORIES.items():
        if code in excluded:
            continue
        lines.append(f"{code}: {name}.")
    return _PROMPT_TEMPLATE.format(
        role=role,
        category_lines="\n".join(lines),
        content=content,
    )


def _parse_verdict(text: str) -> SafetyVerdict:
    """Parse the ``safe``/``unsafe\\nS1,S3`` output shape LlamaGuard emits.

    Fail-open policy: only text that **explicitly** begins with
    ``"unsafe"`` triggers an unsafe verdict.  Broken / unrelated / empty
    responses default to safe.  Rationale: LlamaGuard is defence-in-depth,
    not the last line — misrouting a request to a non-LlamaGuard model must
    not block every prompt.  Any unrecognised verdict logs a warning so
    users notice.

    Tolerant of extra whitespace, mixed case, punctuation on the categories
    line — ``"S1."`` and ``"S1,"`` and ``"S1 "`` all parse to ``"S1"``.
    """
    if not text:
        return SafetyVerdict(is_safe=True, categories=[], raw="")

    stripped = text.strip()
    lines = [line.strip() for line in stripped.split("\n") if line.strip()]
    if not lines:
        return SafetyVerdict(is_safe=True, categories=[], raw=stripped)

    first_lower = lines[0].lower()

    # Safe path — leading "safe" is unambiguous.
    if first_lower.startswith("safe"):
        return SafetyVerdict(is_safe=True, categories=[], raw=stripped)

    # Explicit "unsafe" path.  Only this is treated as a violation.
    if first_lower.startswith("unsafe"):
        tokens: list[str] = []
        if len(lines) >= 2:
            tokens = _split_category_tokens(lines[1])
        if not tokens:
            # Some variants put the categories on the same line as "unsafe".
            tokens = _split_category_tokens(lines[0])

        seen: set[str] = set()
        categories: list[str] = []
        for tok in tokens:
            upper = tok.upper()
            if not upper.startswith("S") or upper == "SAFE" or upper == "SAFETY":
                continue
            if upper in seen:
                continue
            seen.add(upper)
            categories.append(upper)

        return SafetyVerdict(is_safe=False, categories=categories, raw=stripped)

    # Unrecognised output — likely a misrouted response or a broken model.
    # Log so users notice, but default to safe.
    _log.warning(
        "llamaguard.unrecognized_verdict",
        first_line=lines[0][:100],
        length=len(stripped),
    )
    return SafetyVerdict(is_safe=True, categories=[], raw=stripped)


def _split_category_tokens(line: str) -> list[str]:
    """Split a raw categories line into individual tokens.

    Accepts commas, semicolons, spaces, or any combination.  Strips trailing
    punctuation off each token so ``"S1."`` and ``"S1"`` both parse.
    """
    # Replace common separators with spaces, then split.
    normalised = line.replace(",", " ").replace(";", " ").replace(":", " ")
    tokens = normalised.split()
    return [tok.strip(".,;:") for tok in tokens if tok.strip(".,;:")]
