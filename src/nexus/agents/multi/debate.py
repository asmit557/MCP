"""Debate orchestration — N panelists argue, a judge decides.

Pattern
-------

Each **round** every panelist sees the question + all prior turns
(including turns from the other panelists in earlier rounds) and produces
a stance / rebuttal.  After ``rounds`` iterations a **judge** LLM
synthesises the discussion into a single answer.

When to use
-----------

Good for questions where reasoning benefits from adversarial pressure —
factual disputes, design trade-offs, code review.  Costly for simple
questions (a debate with 3 panelists × 2 rounds = 7 LLM calls before the
judge); prefer :class:`DelegateAgent` when the task has a natural
divide-and-conquer shape.

Cost
----

Every panelist call sees the full prior transcript, so token usage grows
roughly O(rounds² · panelists).  Cap ``rounds`` at 2-3 for anything you
plan to run frequently.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING, Any

import structlog

from nexus.agents.multi.delegate import AgentMessage, AgentSpec

if TYPE_CHECKING:
    from nexus.router.pipeline import RouterPipeline

_log = structlog.get_logger(__name__)


_DEFAULT_JUDGE_SYSTEM = (
    "You are a judge synthesising a panel debate.  Read the transcript, "
    "weigh the arguments, and produce a single answer.  Note where the "
    "panelists disagreed."
)


@dataclass(frozen=True, slots=True)
class DebateTurn:
    round_index: int
    panelist: str
    message: AgentMessage


@dataclass(frozen=True, slots=True)
class DebateResult:
    question: str
    turns: list[DebateTurn]
    verdict: str
    total_tokens_in: int
    total_tokens_out: int
    total_cost_usd: Decimal
    total_latency_ms: int


class DebateOrchestrator:
    """N panelists × R rounds, judged into a single verdict."""

    def __init__(
        self,
        pipeline: "RouterPipeline",
        *,
        panelists: list[AgentSpec],
        judge: AgentSpec | None = None,
    ) -> None:
        if not panelists:
            raise ValueError("debate needs at least one panelist")
        self._pipeline = pipeline
        self._panelists = list(panelists)
        self._judge = judge or AgentSpec(
            name="judge",
            system_prompt=_DEFAULT_JUDGE_SYSTEM,
            temperature=0.2,
        )

    async def debate(
        self, question: str, *, rounds: int = 2
    ) -> DebateResult:
        if rounds < 1:
            raise ValueError("rounds must be >= 1")

        start = time.time()
        turns: list[DebateTurn] = []

        for round_idx in range(rounds):
            for spec in self._panelists:
                transcript = _render_transcript(turns)
                if not transcript:
                    prompt = (
                        f"Question: {question}\n\n"
                        "You are the first to respond.  State your position "
                        "with reasoning."
                    )
                else:
                    prompt = (
                        f"Question: {question}\n\n"
                        f"Transcript so far:\n{transcript}\n\n"
                        "Respond.  Engage with the strongest opposing view, "
                        "cite panelists by name when disagreeing."
                    )
                msg = await self._call(spec, prompt, role="panelist")
                turns.append(
                    DebateTurn(round_index=round_idx, panelist=spec.name, message=msg)
                )

        # Judge synthesises.
        transcript = _render_transcript(turns)
        verdict_prompt = (
            f"Question: {question}\n\n"
            f"Debate transcript:\n{transcript}\n\n"
            "Write the final verdict:"
        )
        verdict = await self._call(self._judge, verdict_prompt, role="judge")

        total_in = sum(t.message.tokens_in for t in turns) + verdict.tokens_in
        total_out = sum(t.message.tokens_out for t in turns) + verdict.tokens_out
        total_cost = sum(
            (t.message.cost_usd for t in turns), Decimal("0")
        ) + verdict.cost_usd
        latency = int((time.time() - start) * 1000)
        _log.info(
            "debate.done",
            question=question[:120],
            rounds=rounds,
            panelists=len(self._panelists),
            turns=len(turns),
            latency_ms=latency,
        )
        return DebateResult(
            question=question,
            turns=turns,
            verdict=verdict.content,
            total_tokens_in=total_in,
            total_tokens_out=total_out,
            total_cost_usd=total_cost,
            total_latency_ms=latency,
        )

    async def _call(
        self, spec: AgentSpec, prompt: str, *, role: str
    ) -> AgentMessage:
        start = time.time()
        hints: dict[str, Any] | None = (
            {"backend": spec.model_hint} if spec.model_hint else None
        )
        response = await self._pipeline.run(
            prompt=prompt,
            system=spec.system_prompt,
            temperature=spec.temperature,
            hints=hints,
        )
        return AgentMessage(
            agent=spec.name,
            role=role,
            content=(response.content or "").strip(),
            tokens_in=response.usage.tokens_in,
            tokens_out=response.usage.tokens_out,
            cost_usd=response.cost_usd,
            latency_ms=int((time.time() - start) * 1000),
        )


def _render_transcript(turns: list[DebateTurn]) -> str:
    return "\n\n".join(
        f"Round {t.round_index + 1} — {t.panelist}:\n{t.message.content}"
        for t in turns
    )
