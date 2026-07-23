"""Agentic tools that ride on top of the router pipeline.

Each subpackage is one agent — SQL over local data, sandboxed code
execution, multi-agent delegate, human-in-the-loop, web research.  Agents
share the pipeline (so guardrails / privacy budget / cost tracking apply
uniformly) but otherwise have independent state and dependencies.
"""

from __future__ import annotations
