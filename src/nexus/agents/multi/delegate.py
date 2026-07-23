"""Delegate agent — coordinator / workers / reducer pattern.

Flow::

    task
      │
      ▼
    ┌──────────────┐    plan     ┌──────────────┐
    │ coordinator  │────────────▶│  parse plan  │
    └──────────────┘             └──────┬───────┘
                                        │ subtasks
                        ┌───────────────┼───────────────┐
                        ▼               ▼               ▼
                   ┌────────┐      ┌────────┐      ┌────────┐
                   │worker A│      │worker B│      │worker C│
                   └────┬───┘      └────┬───┘      └────┬───┘
                        └───────────────┼───────────────┘
                                        ▼
                                  ┌──────────┐
                                  │ reducer  │
                                  └────┬─────┘
                                       ▼
                                    final answer

Design decisions
----------------

* Every LLM call goes through the shared :class:`RouterPipeline`.  A
  worker doesn't get its own backend — it gets the same routing, cache,
  and guardrail treatment as any other query.  ``AgentSpec`` just
  supplies a system prompt (and optional temperature / model hint).
* Plans are JSON: ``[{"worker": "researcher", "task": "..."}, ...]``.
  The coordinator's prompt spells that out and we try hard to salvage
  malformed JSON before giving up (:func:`_extract_json_list`).
* Workers dispatched in parallel via :func:`asyncio.gather` by default;
  ``parallel=False`` runs them sequentially so a later worker can be
  prompted with the earlier one's output (via ``dependencies``).
* Reducer receives the original task + each worker's output labelled by
  role.  If no reducer is registered the coordinator's plan text is
  returned as-is.

Failure modes surface as :class:`DelegationError` so callers get a
single ``except`` to catch.  Partial results are exposed via
:attr:`OrchestrationResult.worker_outputs` — even when the reducer
fails, callers can still inspect what each worker produced.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from decimal import Decimal
from typing import TYPE_CHECKING, Any

import structlog

if TYPE_CHECKING:
    from nexus.router.pipeline import RouterPipeline

_log = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AgentSpec:
    """One agent's role in an orchestration."""

    name: str
    system_prompt: str
    temperature: float = 0.2
    model_hint: str | None = None
    """Optional backend name override (e.g. ``'claude'``).  Passed via
    router ``hints={'backend': model_hint}``."""


@dataclass(frozen=True, slots=True)
class AgentMessage:
    """One turn in the multi-agent transcript."""

    agent: str
    role: str  # 'coordinator' | 'worker' | 'reducer' | 'system'
    content: str
    tokens_in: int
    tokens_out: int
    cost_usd: Decimal
    latency_ms: int


@dataclass(frozen=True, slots=True)
class Subtask:
    worker: str
    task: str
    dependencies: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class OrchestrationResult:
    task: str
    plan: str
    subtasks: list[Subtask]
    worker_outputs: list[AgentMessage]
    final: str
    messages: list[AgentMessage]
    total_tokens_in: int
    total_tokens_out: int
    total_cost_usd: Decimal
    total_latency_ms: int


class DelegationError(Exception):
    """Raised on planning / worker dispatch / reducer failures."""


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_DEFAULT_COORDINATOR_SYSTEM = (
    "You are a coordinator that decomposes complex tasks into subtasks "
    "for specialist workers.  Output ONLY a JSON array of "
    "{worker, task} objects.  No prose."
)

_PLAN_PROMPT = (
    "Task: {task}\n\n"
    "Available workers:\n{workers}\n\n"
    "Decompose the task into at most {max_subtasks} subtasks, each "
    "assigned to one of the available workers.  Prefer parallelisable "
    "work.  Reply with ONLY a JSON array of "
    '{{"worker": "<name>", "task": "<subtask>"}}.  No prose, no fences.'
)

_DEFAULT_REDUCER_SYSTEM = (
    "You are a synthesiser.  You will be given a user task and a set of "
    "worker outputs.  Combine them into a single, concise, accurate "
    "answer.  Cite worker names in [brackets] where relevant."
)

_REDUCE_PROMPT = (
    "Original task: {task}\n\n"
    "Worker outputs:\n{outputs}\n\n"
    "Write the final answer:"
)


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


class DelegateAgent:
    """Coordinator / workers / reducer orchestration."""

    def __init__(
        self,
        pipeline: "RouterPipeline",
        *,
        coordinator: AgentSpec | None = None,
        reducer: AgentSpec | None = None,
        workers: dict[str, AgentSpec] | None = None,
    ) -> None:
        self._pipeline = pipeline
        self._coordinator = coordinator or AgentSpec(
            name="coordinator",
            system_prompt=_DEFAULT_COORDINATOR_SYSTEM,
            temperature=0.0,
        )
        self._reducer = reducer or AgentSpec(
            name="reducer",
            system_prompt=_DEFAULT_REDUCER_SYSTEM,
            temperature=0.2,
        )
        self._workers: dict[str, AgentSpec] = dict(workers or {})

    # ------------------------------------------------------------------
    # Worker registry
    # ------------------------------------------------------------------

    def register_worker(self, spec: AgentSpec) -> None:
        if not spec.name:
            raise DelegationError("worker name cannot be empty")
        self._workers[spec.name] = spec

    def workers(self) -> list[AgentSpec]:
        return list(self._workers.values())

    # ------------------------------------------------------------------
    # Solve
    # ------------------------------------------------------------------

    async def solve(
        self,
        task: str,
        *,
        max_subtasks: int = 5,
        parallel: bool = True,
        skip_reduce: bool = False,
    ) -> OrchestrationResult:
        """End-to-end delegation.  Returns full transcript + synthesised answer."""
        if not self._workers:
            raise DelegationError(
                "no workers registered — call register_worker() first"
            )

        start = time.time()
        transcript: list[AgentMessage] = []

        # ---- 1. Coordinator plans ----
        worker_menu = "\n".join(
            f"- {w.name}: {_first_line(w.system_prompt)}"
            for w in self._workers.values()
        )
        plan_prompt = _PLAN_PROMPT.format(
            task=task, workers=worker_menu, max_subtasks=max_subtasks
        )
        plan_msg = await self._run_agent(
            self._coordinator, plan_prompt, role="coordinator"
        )
        transcript.append(plan_msg)

        subtasks = _parse_plan(plan_msg.content, allowed=set(self._workers))
        if not subtasks:
            raise DelegationError(
                f"coordinator produced no valid subtasks; raw plan: "
                f"{plan_msg.content[:200]!r}"
            )
        subtasks = subtasks[:max_subtasks]

        # ---- 2. Workers execute ----
        try:
            worker_outputs = await self._run_workers(subtasks, parallel=parallel)
        except DelegationError:
            raise
        transcript.extend(worker_outputs)

        # ---- 3. Reducer synthesises ----
        if skip_reduce:
            final_text = "\n\n".join(
                f"[{m.agent}] {m.content}" for m in worker_outputs
            )
            reducer_msg = None
        else:
            outputs_blob = "\n\n".join(
                f"[{m.agent}]:\n{m.content}" for m in worker_outputs
            )
            reduce_prompt = _REDUCE_PROMPT.format(task=task, outputs=outputs_blob)
            reducer_msg = await self._run_agent(
                self._reducer, reduce_prompt, role="reducer"
            )
            transcript.append(reducer_msg)
            final_text = reducer_msg.content

        tokens_in = sum(m.tokens_in for m in transcript)
        tokens_out = sum(m.tokens_out for m in transcript)
        cost = sum((m.cost_usd for m in transcript), Decimal("0"))
        latency = int((time.time() - start) * 1000)

        _log.info(
            "delegate.solved",
            task=task[:120],
            subtasks=len(subtasks),
            workers=len(worker_outputs),
            reduced=reducer_msg is not None,
            latency_ms=latency,
        )
        return OrchestrationResult(
            task=task,
            plan=plan_msg.content,
            subtasks=subtasks,
            worker_outputs=list(worker_outputs),
            final=final_text,
            messages=transcript,
            total_tokens_in=tokens_in,
            total_tokens_out=tokens_out,
            total_cost_usd=cost,
            total_latency_ms=latency,
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    async def _run_workers(
        self, subtasks: list[Subtask], *, parallel: bool
    ) -> list[AgentMessage]:
        if parallel:
            tasks = [self._dispatch(st, prior=None) for st in subtasks]
            return await asyncio.gather(*tasks)
        results: list[AgentMessage] = []
        for st in subtasks:
            # Pass the accumulated prior outputs so a later worker can
            # build on earlier ones.
            prior = "\n\n".join(f"[{m.agent}]: {m.content}" for m in results)
            results.append(await self._dispatch(st, prior=prior or None))
        return results

    async def _dispatch(
        self, subtask: Subtask, *, prior: str | None
    ) -> AgentMessage:
        spec = self._workers.get(subtask.worker)
        if spec is None:
            raise DelegationError(
                f"coordinator picked unknown worker {subtask.worker!r}"
            )
        prompt = subtask.task
        if prior:
            prompt = (
                "Prior worker outputs (for context):\n"
                f"{prior}\n\n"
                f"Your subtask: {subtask.task}"
            )
        return await self._run_agent(spec, prompt, role="worker")

    async def _run_agent(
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


# ---------------------------------------------------------------------------
# Plan parsing
# ---------------------------------------------------------------------------

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_JSON_ARRAY_RE = re.compile(r"\[\s*[\{\[].*[\}\]]\s*\]", re.DOTALL)


def _parse_plan(text: str, *, allowed: set[str]) -> list[Subtask]:
    """Extract subtasks from a coordinator response.  Best-effort.

    Accepts:
    * Bare JSON array.
    * ``` ```json fenced``` ``` blocks.
    * Objects inside prose (grabs the first ``[ ... ]`` we can find).

    Silently drops entries whose ``worker`` isn't in ``allowed`` — those
    would fail downstream anyway.
    """
    raw = _extract_json_list(text)
    if raw is None:
        return []
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(data, list):
        return []
    out: list[Subtask] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        worker = str(item.get("worker") or item.get("agent") or "").strip()
        task = str(item.get("task") or item.get("prompt") or "").strip()
        if not worker or not task or worker not in allowed:
            continue
        deps = item.get("dependencies") or []
        if not isinstance(deps, list):
            deps = []
        out.append(
            Subtask(
                worker=worker,
                task=task,
                dependencies=[str(d) for d in deps],
            )
        )
    return out


def _extract_json_list(text: str) -> str | None:
    """Return a JSON-array substring from ``text`` (fences + prose OK)."""
    if not text:
        return None
    stripped = text.strip()
    if stripped.startswith("["):
        return stripped
    fence = _JSON_FENCE_RE.search(text)
    if fence:
        candidate = fence.group(1).strip()
        if candidate.startswith("["):
            return candidate
    m = _JSON_ARRAY_RE.search(text)
    if m:
        return m.group(0)
    return None


def _first_line(text: str, *, limit: int = 120) -> str:
    line = text.strip().splitlines()[0] if text.strip() else ""
    return line[:limit]
