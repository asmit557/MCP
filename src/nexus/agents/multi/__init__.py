"""Multi-agent orchestration (F13, F30).

Two patterns are shipped:

* :class:`DelegateAgent` — a coordinator LLM decomposes a task into
  subtasks, dispatches each to a named worker LLM (parallel by default),
  then a reducer LLM synthesises the final answer.
* :class:`DebateOrchestrator` — N panelists argue a question over
  ``rounds`` iterations with visibility of prior turns; a final judge
  synthesises the outcome.

Both patterns route every agent call through the shared
:class:`RouterPipeline`, so guardrails, privacy budget, caching, and cost
tracking apply uniformly.  Nothing here bypasses the safety chain.

Agents are described by :class:`AgentSpec` (name + system prompt +
optional model / temperature hints).  Message transcripts return as
:class:`AgentMessage` lists so callers can render / audit the full
exchange.
"""

from __future__ import annotations

from nexus.agents.multi.debate import (
    DebateOrchestrator,
    DebateResult,
    DebateTurn,
)
from nexus.agents.multi.delegate import (
    AgentMessage,
    AgentSpec,
    DelegateAgent,
    DelegationError,
    OrchestrationResult,
    Subtask,
)

__all__ = [
    "AgentMessage",
    "AgentSpec",
    "DebateOrchestrator",
    "DebateResult",
    "DebateTurn",
    "DelegateAgent",
    "DelegationError",
    "OrchestrationResult",
    "Subtask",
]
