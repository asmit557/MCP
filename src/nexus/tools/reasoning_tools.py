"""Reasoning + estimation MCP tools.

* ``think_hard``          — extended chain-of-thought on a reasoning-tuned model (F19).
* ``solve_consistently``  — N-sample majority vote / semantic clustering (F21).
* ``estimate``            — cognitive-load prediction 1-5 + token projection (F50).

All three run through :class:`RouterPipeline` internally so caching,
fallback, and trace attach come for free.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from nexus.observability import trace
from nexus.reasoning import (
    ReasoningError,
    solve_consistently as _solve_consistently,
    think_hard as _think_hard,
)

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from nexus.server import NexusApp


def register(mcp: "FastMCP", app: "NexusApp") -> None:
    """Register the reasoning tools."""

    @mcp.tool()
    async def think_hard(
        problem: str,
        model: str | None = None,
        budget_tokens: int = 10000,
        include_reasoning: bool = False,
        system: str | None = None,
        temperature: float = 0.6,
    ) -> dict[str, Any]:
        """Offload extended reasoning to a reasoning-tuned model.

        Runs the problem on a model built for deep chain-of-thought
        (DeepSeek-R1, QwQ, o1, o3).  Internal ``<think>`` blocks are
        stripped by default so only the final answer returns to you —
        keeps context clean while the reasoning model burns its own tokens.

        Args:
            problem:            Task or question to reason about.
            model:              Qualified model string (e.g.
                ``"ollama/deepseek-r1:14b"``).  Default: a reasoning-tuned
                model per config; falls back to ``"ollama/deepseek-r1:14b"``.
                Non-reasoning models are accepted but log a warning — their
                output may lack the scaffolded reasoning this tool implies.
            budget_tokens:      Max output tokens.  Reasoning models eat
                a lot (10k default) — raise on complex proofs.
            include_reasoning:  When ``True``, the full stripped
                ``<think>`` content ships back too.  Default ``False``
                because Claude usually only wants the conclusion.
            system:             Optional system prompt.  A gentle
                "reason step-by-step" instruction is appended.
            temperature:        Sampling temperature (default 0.6 for
                reasoning models).

        Returns:
            ``{answer, model_used, is_reasoning_model, reasoning_trace?,
                tokens_in, tokens_out, cost_usd, latency_ms,
                reasoning_stripped_chars, trace_id}``.
        """
        input_data = {
            "problem_len": len(problem),
            "model": model,
            "budget_tokens": budget_tokens,
            "include_reasoning": include_reasoning,
        }
        async with trace("think_hard", input_data) as tr:
            if app.pipeline is None:
                out: dict[str, Any] = {"error": "router pipeline not initialised"}
                tr.output = out
                return out

            try:
                result = await _think_hard(
                    app.pipeline,
                    problem,
                    model=model,
                    budget_tokens=budget_tokens,
                    include_reasoning=include_reasoning,
                    system=system,
                    temperature=temperature,
                )
            except ReasoningError as exc:
                out = {"error": str(exc), "error_type": "ReasoningError"}
                tr.output = out
                return out
            except Exception as exc:  # noqa: BLE001
                out = {"error": str(exc)[:1000], "error_type": type(exc).__name__}
                tr.output = out
                return out

            out = {
                "answer": result.answer,
                "model_used": result.model_used,
                "is_reasoning_model": result.is_reasoning_model,
                "reasoning_trace": result.reasoning_trace,
                "reasoning_stripped_chars": result.reasoning_stripped_chars,
                "tokens_in": result.usage.tokens_in,
                "tokens_out": result.usage.tokens_out,
                "cost_usd": float(result.cost_usd),
                "latency_ms": result.latency_ms,
                "trace_id": tr.trace_id,
            }
            tr.output = out
            return out

    @mcp.tool()
    async def solve_consistently(
        problem: str,
        samples: int = 5,
        model: str | None = None,
        system: str | None = None,
        temperature: float = 0.8,
        max_tokens: int | None = None,
        extractor_prompt: str | None = None,
        aggregate: str = "auto",
        concurrency: int = 4,
    ) -> dict[str, Any]:
        """Sample the problem N times, aggregate answers via voting or clustering.

        Well-established accuracy boost for math / logic / factual tasks:
        the correct reasoning path lands the majority of samples in the
        same region of answer space; incidental errors disagree.

        Args:
            problem:          Task / question.
            samples:          How many independent generations (5-10 for
                              math/logic; 3-5 for open-ended).
            model:            Qualified model.  Default lets the router pick.
            system:           Optional system prompt.
            temperature:      Sampling temp (default 0.8 — enough variety
                              to expose disagreement).
            max_tokens:       Per-sample output cap.
            extractor_prompt: If set, a second call per sample extracts
                              the final answer.  Useful when model responses
                              are verbose.
            aggregate:        ``"exact_match"`` | ``"semantic"`` | ``"auto"``.
                              Auto uses semantic when embeddings are
                              configured, else exact-match.
            concurrency:      Parallel samples (default 4).

        Returns:
            ``{answer, confidence, samples[], vote_counts, aggregate_method,
                successful_samples, failed_samples, total_cost_usd,
                total_latency_ms, trace_id}``.
        """
        input_data = {
            "problem_len": len(problem),
            "samples": samples,
            "model": model,
            "temperature": temperature,
            "aggregate": aggregate,
        }
        async with trace("solve_consistently", input_data) as tr:
            if app.pipeline is None:
                out: dict[str, Any] = {"error": "router pipeline not initialised"}
                tr.output = out
                return out

            try:
                result = await _solve_consistently(
                    app.pipeline,
                    problem,
                    samples=samples,
                    model=model,
                    system=system,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    extractor_prompt=extractor_prompt,
                    aggregate=aggregate,  # type: ignore[arg-type]
                    embeddings=app.embeddings,
                    concurrency=concurrency,
                )
            except ReasoningError as exc:
                out = {"error": str(exc), "error_type": "ReasoningError"}
                tr.output = out
                return out
            except Exception as exc:  # noqa: BLE001
                out = {"error": str(exc)[:1000], "error_type": type(exc).__name__}
                tr.output = out
                return out

            out = {
                "answer": result.answer,
                "confidence": result.confidence,
                "aggregate_method": result.aggregate_method,
                "samples": result.samples,
                "vote_counts": result.vote_counts,
                "successful_samples": result.successful_samples,
                "failed_samples": result.failed_samples,
                "total_cost_usd": float(result.total_cost_usd),
                "total_latency_ms": result.total_latency_ms,
                "trace_id": tr.trace_id,
            }
            tr.output = out
            return out

    @mcp.tool()
    async def estimate(prompt: str) -> dict[str, Any]:
        """Predict cognitive load 1-5 + projected output tokens for a prompt.

        Use before submitting expensive prompts to preview cost, or to
        pick a cascade starting tier.

        Args:
            prompt: The prompt to analyse.

        Returns:
            ``{level, confidence, heuristic_score, semantic_score,
                estimated_tokens_out, explanation, trace_id}``.
            ``level`` is 1 (trivial) to 5 (expert / research-grade).
            ``confidence`` reflects agreement between heuristic + semantic
            strategies.
        """
        input_data = {"prompt_len": len(prompt)}
        async with trace("estimate", input_data) as tr:
            if app.estimator is None:
                out: dict[str, Any] = {"error": "estimator not initialised"}
                tr.output = out
                return out
            result = await app.estimator.estimate(prompt)
            out = {
                "level": result.level,
                "confidence": result.confidence,
                "heuristic_score": result.heuristic_score,
                "semantic_score": result.semantic_score,
                "estimated_tokens_out": result.estimated_tokens_out,
                "explanation": result.explanation,
                "trace_id": tr.trace_id,
            }
            tr.output = out
            return out
