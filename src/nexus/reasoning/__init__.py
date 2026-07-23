"""Reasoning tools — extended-reasoning + self-consistency wrappers.

Two functions on the M2 surface:

* :func:`think_hard` — run a reasoning-tuned model (DeepSeek-R1, QwQ, o1),
  strip ``<think>`` chain-of-thought, return only the final answer.  The
  point is to give Claude the *conclusion* without spending its context
  window on the reasoning model's internal deliberation.

* :func:`solve_consistently` — sample the same problem N times at high
  temperature, aggregate via majority vote or semantic medoid.  A classic
  accuracy-boost technique on math / logic / factual tasks.

Both consume :class:`RouterPipeline` so fallback chains, cache, guardrails,
and trace attach all work for free.  Neither owns persistent state — they
are stateless helpers exposed via functions, not a class.

Coming in later milestones:

* :mod:`nexus.reasoning.debate`         — two-model adversarial debate (F20)
* :mod:`nexus.reasoning.tree_of_thoughts` — beam-search over branches (F22)
* :mod:`nexus.reasoning.consensus`      — cross-family fact check (F46)
"""

from __future__ import annotations

from nexus.reasoning.cot_offload import (
    ReasoningError,
    ReasoningResult,
    is_reasoning_model,
    strip_think_tags,
    think_hard,
)
from nexus.reasoning.self_consistency import (
    AggregateMethod,
    ConsistencyResult,
    solve_consistently,
)

__all__ = [
    "AggregateMethod",
    "ConsistencyResult",
    "ReasoningError",
    "ReasoningResult",
    "is_reasoning_model",
    "solve_consistently",
    "strip_think_tags",
    "think_hard",
]
