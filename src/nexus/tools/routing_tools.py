"""Routing MCP tools — the core value surface of Nexus.

* ``route_task``       — the main entry: prompt → routed generation.
* ``generate_json``    — structured output: prompt + JSON Schema → dict.
* ``explain_route``    — human-readable rationale for a route.
* ``cascade_task``     — speculative cascade over tiers (F3).

All run through the :class:`RouterPipeline` so fallback, cache, and full
trace attachment come for free.
"""

from __future__ import annotations

from decimal import Decimal
from typing import TYPE_CHECKING, Any

from nexus.observability import trace
from nexus.router.base import RouteConstraints, TaskDescription
from nexus.router.cascade import CascadeError, TierSpec
from nexus.router.explainer import explain_route as format_route_explanation
from nexus.structured.pipeline import StructuredOutputError

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from nexus.server import NexusApp


def register(mcp: "FastMCP", app: "NexusApp") -> None:
    """Register routing + structured-output tools."""

    @mcp.tool()
    async def route_task(
        prompt: str,
        system: str | None = None,
        task_type: str | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        require_local: bool = False,
        require_cloud: bool = False,
        max_cost_usd: float | None = None,
        prefer_models: list[str] | None = None,
        exclude_models: list[str] | None = None,
    ) -> dict[str, Any]:
        """Route a prompt to the best model and return the response.

        Nexus classifies the prompt (unless ``task_type`` is given), picks a
        model based on config + capability + constraints, and generates a
        response.  Fallbacks fire automatically on backend errors.  Every
        call is cached (unless the task type disables it) so identical
        prompts skip inference.

        Args:
            prompt:         User input to send to the model.
            system:         Optional system prompt / persona.
            task_type:      Hint the classifier — ``"code"``, ``"reasoning"``,
                ``"creative"``, ``"fast"``, ``"general"``, or a custom label
                from ``config.router.task_types``.  When absent, Nexus
                classifies by keyword sniff.
            temperature:    Sampling temperature (0.0 = deterministic).
            max_tokens:     Cap on response length.
            require_local:  Refuse to route to cloud backends (privacy).
            require_cloud:  Refuse local backends (cross-family checks, etc.).
            max_cost_usd:   Refuse routes whose estimated cost exceeds this.
            prefer_models:  Ordered list of qualified names to try first
                (e.g. ``["ollama/qwen2.5-coder:32b"]``).
            exclude_models: Qualified names to never route to.

        Returns:
            Response text plus routing metadata: ``content``, ``model_used``,
            ``usage``, ``cost_usd``, ``latency_ms``, ``cached``, ``trace_id``.
        """
        input_data = {
            "prompt": prompt[:2000],  # truncate for the trace input
            "task_type": task_type,
            "require_local": require_local,
            "require_cloud": require_cloud,
            "max_cost_usd": max_cost_usd,
        }
        async with trace("route_task", input_data) as tr:
            if app.pipeline is None:
                result: dict[str, Any] = {"error": "router pipeline not initialised"}
                tr.output = result
                return result

            constraints = RouteConstraints(
                require_local=require_local,
                require_cloud=require_cloud,
                max_cost_usd=Decimal(str(max_cost_usd)) if max_cost_usd is not None else None,
                prefer_models=prefer_models or [],
                exclude_models=exclude_models or [],
            )

            try:
                response = await app.pipeline.run(
                    prompt=prompt,
                    system=system,
                    task_type=task_type,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    constraints=constraints,
                )
            except Exception as exc:  # noqa: BLE001
                result = {
                    "error": str(exc)[:1000],
                    "error_type": type(exc).__name__,
                }
                tr.output = result
                return result

            result = {
                "content": response.content,
                "model_used": response.model_used,
                "usage": {
                    "tokens_in": response.usage.tokens_in,
                    "tokens_out": response.usage.tokens_out,
                    "total": response.usage.total,
                },
                "cost_usd": float(response.cost_usd),
                "latency_ms": response.latency_ms,
                "cached": response.cached,
                "finish_reason": response.finish_reason,
                "tool_calls": [
                    {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                    for tc in response.tool_calls
                ],
                "trace_id": tr.trace_id,
            }
            tr.output = result
            return result

    @mcp.tool()
    async def generate_json(
        prompt: str,
        json_schema: dict[str, Any],
        system: str | None = None,
        task_type: str | None = None,
        temperature: float = 0.0,
        max_repair_attempts: int = 2,
        require_local: bool = False,
        prefer_models: list[str] | None = None,
    ) -> dict[str, Any]:
        """Generate a JSON value that validates against ``json_schema``.

        Uses provider-native structured output where available (OpenAI
        ``json_schema``, Ollama ``format``), plus a repair loop that
        re-prompts the model with the specific validation error on failure.

        Args:
            prompt:              Task description.
            json_schema:         A JSON Schema (draft 2020-12 compatible) the
                output must conform to.
            system:              Optional system prompt.
            task_type:           Classification hint (see ``route_task``).
            temperature:         Sampling temperature (defaults to 0.0 —
                deterministic outputs are best for structured generation).
            max_repair_attempts: How many times to re-prompt after a
                parse or schema failure.  Default 2 → up to 3 attempts total.
            require_local:       Force local backends (privacy).
            prefer_models:       Ordered qualified-name list to try first.

        Returns:
            ``{"data": {...}, "model_used": ..., "trace_id": ..., "repair_attempts": N}``
            on success, or ``{"error": ..., "last_output": ...}`` on total failure.
        """
        input_data = {
            "prompt": prompt[:1000],
            "schema_keys": list(json_schema.get("properties", {}).keys())
            if isinstance(json_schema, dict) else [],
            "task_type": task_type,
        }
        async with trace("generate_json", input_data) as tr:
            if app.structured is None:
                result: dict[str, Any] = {"error": "structured pipeline not initialised"}
                tr.output = result
                return result

            constraints = RouteConstraints(
                require_local=require_local,
                prefer_models=prefer_models or [],
            )
            # Rebuild pipeline with caller's repair limit — the default one
            # in NexusApp uses 2; if the caller asks for more, honour it.
            structured = app.structured
            if max_repair_attempts != structured._max_repair_attempts:  # noqa: SLF001
                from nexus.structured.pipeline import StructuredOutputPipeline

                structured = StructuredOutputPipeline(
                    app.pipeline,  # type: ignore[arg-type]
                    max_repair_attempts=max_repair_attempts,
                )

            try:
                data, response = await structured.generate_json(
                    prompt=prompt,
                    schema=json_schema,
                    system=system,
                    task_type=task_type,
                    temperature=temperature,
                    constraints=constraints,
                )
            except StructuredOutputError as exc:
                result = {
                    "error": str(exc),
                    "attempts": exc.attempts,
                    "last_output": exc.last_output,
                    "last_error": exc.last_error,
                }
                tr.output = result
                return result
            except Exception as exc:  # noqa: BLE001
                result = {"error": str(exc)[:1000], "error_type": type(exc).__name__}
                tr.output = result
                return result

            result = {
                "data": data,
                "model_used": response.model_used,
                "usage": {
                    "tokens_in": response.usage.tokens_in,
                    "tokens_out": response.usage.tokens_out,
                    "total": response.usage.total,
                },
                "cost_usd": float(response.cost_usd),
                "trace_id": tr.trace_id,
            }
            tr.output = result
            return result

    @mcp.tool()
    async def explain_route(
        trace_id: str | None = None,
        prompt: str | None = None,
        task_type: str | None = None,
    ) -> dict[str, Any]:
        """Explain a routing decision — from a past trace or a hypothetical prompt.

        Two modes:

        * **Trace mode** — pass ``trace_id`` to explain the decision recorded
          for that trace.  Reads the persisted ``route_decision`` field; no
          re-routing.
        * **Hypothetical mode** — pass ``prompt`` (and optional ``task_type``)
          to see what the router *would* choose.  Runs the router without
          executing the generation.

        Returns:
            ``{"explanation": "...", "decision": {...}}`` on success.
        """
        input_data = {"trace_id": trace_id, "prompt": (prompt or "")[:500]}
        async with trace("explain_route", input_data) as tr:
            if trace_id is not None:
                if app.traces_db is None:
                    result: dict[str, Any] = {"error": "database not initialised"}
                    tr.output = result
                    return result
                target_trace = await app.traces_db.get_trace(trace_id)
                if target_trace is None:
                    result = {"error": "trace not found", "trace_id": trace_id}
                    tr.output = result
                    return result
                if not target_trace.route_decision:
                    result = {
                        "error": "trace has no route decision",
                        "trace_id": trace_id,
                        "tool": target_trace.tool,
                    }
                    tr.output = result
                    return result
                # Reconstruct RouteDecision for the pretty-printer.
                from nexus.router.base import RouteDecision

                decision = RouteDecision.model_validate(target_trace.route_decision)
                explanation = format_route_explanation(decision)
                result = {
                    "mode": "trace",
                    "trace_id": trace_id,
                    "decision": target_trace.route_decision,
                    "explanation": explanation,
                }
                tr.output = result
                return result

            if prompt is None:
                result = {"error": "either trace_id or prompt is required"}
                tr.output = result
                return result

            if app.router is None:
                result = {"error": "router not initialised"}
                tr.output = result
                return result

            task = TaskDescription(prompt=prompt, task_type=task_type)
            decision = await app.router.route(task)
            explanation = format_route_explanation(decision)
            result = {
                "mode": "hypothetical",
                "prompt": prompt,
                "decision": decision.model_dump(mode="json"),
                "explanation": explanation,
            }
            tr.output = result
            return result

    # ================================================================
    # M2 additions — cascade
    # ================================================================

    @mcp.tool()
    async def cascade_task(
        prompt: str,
        tiers: list[dict[str, Any]],
        verifier_model: str | None = None,
        system: str | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Speculative cascade: try tiers cheap→expensive, escalate on low confidence.

        Each tier gets one generation.  A verifier (LLM-as-judge) rates the
        answer 0-1; if ≥ ``confidence_min`` the tier's answer is accepted,
        otherwise we escalate.  The terminal tier accepts unconditionally.

        Args:
            prompt:          The task/question.
            tiers:           Ordered list of ``{"model": str,
                             "confidence_min": float}`` dicts.  Cheapest
                             first, terminal (frontier) last.  E.g.:
                             ``[{"model": "ollama/llama3.2:3b",
                                 "confidence_min": 0.85},
                                {"model": "openai/gpt-4o",
                                 "confidence_min": 0}]``.
            verifier_model:  Qualified model used as the judge.  When
                             omitted, the cascade uses ``tiers[0]``.
            system:          Optional shared system prompt.
            temperature:     Sampling temperature for generation.
            max_tokens:      Output cap per tier attempt.

        Returns:
            ``{content, model_used, winning_tier, trail[], total_cost_usd,
                total_latency_ms, trace_id}``.
            ``trail`` is one entry per tier attempt with confidence, cost,
            accepted flag.
        """
        input_data = {
            "prompt_len": len(prompt),
            "tier_count": len(tiers),
            "verifier_model": verifier_model,
        }
        async with trace("cascade_task", input_data) as tr:
            if app.cascade is None:
                out: dict[str, Any] = {"error": "cascade pipeline not initialised"}
                tr.output = out
                return out
            if not tiers:
                out = {"error": "tiers list is empty"}
                tr.output = out
                return out
            try:
                tier_specs = [
                    TierSpec(
                        model=str(t["model"]),
                        confidence_min=float(t.get("confidence_min", 0.0)),
                    )
                    for t in tiers
                ]
            except (KeyError, TypeError, ValueError) as exc:
                out = {"error": f"invalid tier spec: {exc}"}
                tr.output = out
                return out

            try:
                result = await app.cascade.execute(
                    prompt,
                    tier_specs,
                    system=system,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    verifier_model=verifier_model,
                )
            except CascadeError as exc:
                out = {
                    "error": str(exc),
                    "error_type": "CascadeError",
                    "trail": [
                        {
                            "tier_index": t.tier_index,
                            "model": t.model,
                            "accepted": t.accepted,
                            "error": t.error,
                        }
                        for t in exc.trail
                    ],
                }
                tr.output = out
                return out
            except Exception as exc:  # noqa: BLE001
                out = {"error": str(exc)[:1000], "error_type": type(exc).__name__}
                tr.output = out
                return out

            out = {
                "content": result.response.content,
                "model_used": result.response.model_used,
                "winning_tier": result.winning_tier,
                "trail": [
                    {
                        "tier_index": t.tier_index,
                        "model": t.model,
                        "confidence": round(t.confidence, 3),
                        "threshold": t.threshold,
                        "accepted": t.accepted,
                        "content_length": t.content_length,
                        "latency_ms": t.latency_ms,
                        "tokens_in": t.tokens_in,
                        "tokens_out": t.tokens_out,
                        "cost_usd": float(t.cost_usd),
                        "error": t.error,
                    }
                    for t in result.trail
                ],
                "total_cost_usd": float(result.total_cost_usd),
                "total_latency_ms": result.total_latency_ms,
                "trace_id": tr.trace_id,
            }
            tr.output = out
            return out

