"""Route explainer — pretty-prints a :class:`RouteDecision`.

This is what the ``why_did_you_route`` / ``explain_route`` MCP tool returns
(F55).  Small standalone module so we can grow the explanation over time
(add bandit trial counts, cascade tier scoring, PII overrides) without
touching the router itself.

Format is Markdown-flavoured plain text — renders nicely in Claude's UI, in
the dashboard's trace-detail modal, and in terminal via Rich.
"""

from __future__ import annotations

from nexus.router.base import RouteDecision


def explain_route(decision: RouteDecision) -> str:
    """Render a decision as a human-readable Markdown block.

    Example output::

        **Route decision**

        - Task type:        `code`
        - Chose:            `ollama/qwen2.5-coder:7b` (backend: `ollama`)
        - Strategy:         single
        - Confidence:       0.60
        - Reason:           classified prompt as 'code'; picked ollama/…
        - Estimated cost:   $0.000000  (0 cents on local)
        - Estimated latency: ~1400 ms
        - Fallback chain:   ollama/llama3.1:8b → groq/llama-3.3-70b-versatile
    """
    cost = decision.estimated_cost_usd
    cost_display = _format_cost(cost)

    lines: list[str] = [
        "**Route decision**",
        "",
        f"- Task type:         `{decision.task_type or 'unspecified'}`",
        f"- Chose:             `{decision.model}` (backend: `{decision.backend}`)",
        f"- Strategy:          {decision.strategy}",
        f"- Confidence:        {decision.confidence:.2f}",
        f"- Reason:            {decision.reason}",
        f"- Estimated cost:    {cost_display}",
        f"- Estimated latency: ~{decision.estimated_latency_ms} ms",
    ]
    if decision.fallback_chain:
        chain_display = " → ".join(f"`{m}`" for m in decision.fallback_chain)
        lines.append(f"- Fallback chain:    {chain_display}")
    else:
        lines.append("- Fallback chain:    _(none — this route stands alone)_")

    return "\n".join(lines)


def _format_cost(cost: object) -> str:
    """Turn a Decimal cost into a friendly string.

    Free (``$0.000000``) — annotated ``(local, free)``.
    Sub-cent — annotated in scientific-ish form so users see it's small.
    Otherwise — plain currency.
    """
    from decimal import Decimal

    if not isinstance(cost, Decimal):
        cost = Decimal(str(cost))

    if cost == 0:
        return "$0.00 (free)"
    if cost < Decimal("0.01"):
        return f"${cost:.6f} (< 1¢)"
    return f"${cost:.4f}"
