"""Prometheus-format metrics endpoint (M6).

Emits ``text/plain; version=0.0.4`` matching the Prometheus exposition
format so `prometheus <https://prometheus.io/>`_ or any scrape-compatible
tool can ingest it without an extra Python dep.

What we expose
--------------

* **``nexus_info``** — build labels (version + schema).
* **Backends**: enabled / healthy per kind.
* **Traces**: total + per-status counts + per-tool counts.
* **Backend calls**: total, tokens, cost (cumulative sums).
* **Cache**: entries + hits per layer.
* **Subsystems**: sessions, memory items, RAG chunks per collection,
  KG entities + relations, personas.
* **M5 subsystems**: firewall events by action, firewall rules,
  scheduler jobs by status.

Design
------

Every counter is computed from an aggregate SQL query so the exposed
values reflect current DB state without an in-process counter cache.
Cheap enough for a periodic scrape (the metrics endpoint is not a hot
path).  Errors on individual metrics land as ``# ERROR`` comments and
never crash the whole response — a scrape should always succeed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastapi import FastAPI, Response

from nexus import __version__

if TYPE_CHECKING:
    from nexus.server import NexusApp


CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"


def register(app: FastAPI) -> None:
    """Attach ``GET /metrics`` to ``app``."""

    @app.get("/metrics")
    async def metrics() -> Response:
        nexus_app: NexusApp = app.state.nexus
        lines: list[str] = []
        writer = _Writer(lines)

        # ---- Build info ----
        _emit_info(writer, nexus_app)

        # ---- Backends ----
        await _emit_backends(writer, nexus_app)

        # ---- Traces + backend calls ----
        await _emit_traces(writer, nexus_app)
        await _emit_backend_calls(writer, nexus_app)

        # ---- Subsystem counts ----
        await _emit_subsystem_counts(writer, nexus_app)

        # ---- M5 subsystems ----
        await _emit_m5_counts(writer, nexus_app)

        body = "\n".join(lines) + "\n"
        return Response(content=body, media_type=CONTENT_TYPE)


# ---------------------------------------------------------------------------
# Writer helpers
# ---------------------------------------------------------------------------


class _Writer:
    """Small helper that builds Prometheus text-format output.

    Keeps line buffering + escaping in one place so callers don't
    reinvent it per metric.  Every metric declares HELP + TYPE once,
    then emits any number of sample lines.
    """

    def __init__(self, lines: list[str]) -> None:
        self._lines = lines
        self._declared: set[str] = set()

    def metric(
        self,
        name: str,
        *,
        help: str,
        kind: str = "gauge",
    ) -> None:
        """Declare a metric — idempotent per response."""
        if name in self._declared:
            return
        self._declared.add(name)
        self._lines.append(f"# HELP {name} {help}")
        self._lines.append(f"# TYPE {name} {kind}")

    def sample(
        self,
        name: str,
        value: float,
        labels: dict[str, str] | None = None,
    ) -> None:
        if labels:
            label_str = ",".join(
                f'{k}="{_escape(v)}"' for k, v in sorted(labels.items())
            )
            self._lines.append(f"{name}{{{label_str}}} {_fmt(value)}")
        else:
            self._lines.append(f"{name} {_fmt(value)}")

    def comment(self, text: str) -> None:
        self._lines.append(f"# {text}")


def _escape(v: str) -> str:
    return v.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _fmt(v: float) -> str:
    # Prometheus scrapers want integer-looking values without a decimal.
    if isinstance(v, int) or float(v).is_integer():
        return str(int(v))
    return f"{v:g}"


# ---------------------------------------------------------------------------
# Metric emitters
# ---------------------------------------------------------------------------


def _emit_info(w: _Writer, app: "NexusApp") -> None:
    try:
        from nexus.observability.traces_db import _CURRENT_SCHEMA_VERSION

        schema_version = _CURRENT_SCHEMA_VERSION
    except Exception:  # noqa: BLE001
        schema_version = "?"
    w.metric(
        "nexus_info",
        help="Nexus build info (labels only).",
        kind="gauge",
    )
    w.sample(
        "nexus_info",
        1,
        labels={"version": __version__, "schema_version": schema_version},
    )
    w.metric(
        "nexus_ready",
        help="1 when NexusApp.startup() has completed.",
        kind="gauge",
    )
    w.sample("nexus_ready", 1 if getattr(app, "_started", False) else 0)


async def _emit_backends(w: _Writer, app: "NexusApp") -> None:
    if app.registry is None:
        return
    try:
        enabled = app.registry.enabled_backends()
        healthy = {b.name for b in app.registry.healthy_backends()}
    except Exception as exc:  # noqa: BLE001
        w.comment(f"ERROR emitting backends: {exc}")
        return

    w.metric(
        "nexus_backends_enabled",
        help="1 per enabled backend, labelled by name + kind.",
        kind="gauge",
    )
    w.metric(
        "nexus_backends_healthy",
        help="1 per healthy backend (labelled by name).",
        kind="gauge",
    )
    for b in enabled:
        w.sample(
            "nexus_backends_enabled",
            1,
            labels={"backend": b.name, "kind": getattr(b, "kind", "unknown")},
        )
        w.sample(
            "nexus_backends_healthy",
            1 if b.name in healthy else 0,
            labels={"backend": b.name},
        )


async def _emit_traces(w: _Writer, app: "NexusApp") -> None:
    conn = _conn(app)
    if conn is None:
        return
    try:
        async with conn.execute(
            "SELECT COUNT(*) AS n FROM traces"
        ) as cur:
            total = int((await cur.fetchone())["n"] or 0)
        async with conn.execute(
            "SELECT status, COUNT(*) AS n FROM traces GROUP BY status"
        ) as cur:
            per_status = list(await cur.fetchall())
        async with conn.execute(
            "SELECT tool, COUNT(*) AS n FROM traces "
            "GROUP BY tool ORDER BY n DESC LIMIT 30"
        ) as cur:
            per_tool = list(await cur.fetchall())
    except Exception as exc:  # noqa: BLE001
        w.comment(f"ERROR emitting traces: {exc}")
        return

    w.metric(
        "nexus_traces_total",
        help="Total number of trace rows.",
        kind="counter",
    )
    w.sample("nexus_traces_total", total)

    w.metric(
        "nexus_traces_by_status",
        help="Trace count grouped by status.",
        kind="gauge",
    )
    for row in per_status:
        w.sample(
            "nexus_traces_by_status",
            int(row["n"] or 0),
            labels={"status": row["status"] or "unknown"},
        )

    w.metric(
        "nexus_traces_by_tool",
        help="Trace count grouped by tool (top 30 by count).",
        kind="gauge",
    )
    for row in per_tool:
        w.sample(
            "nexus_traces_by_tool",
            int(row["n"] or 0),
            labels={"tool": row["tool"] or "unknown"},
        )


async def _emit_backend_calls(w: _Writer, app: "NexusApp") -> None:
    conn = _conn(app)
    if conn is None:
        return
    try:
        async with conn.execute(
            """
            SELECT COUNT(*) AS n,
                   COALESCE(SUM(tokens_in), 0)  AS tin,
                   COALESCE(SUM(tokens_out), 0) AS tout,
                   COALESCE(SUM(cost_usd), 0)   AS cost
            FROM backend_calls
            """
        ) as cur:
            row = await cur.fetchone()
        async with conn.execute(
            """
            SELECT backend, model, COUNT(*) AS n,
                   COALESCE(SUM(tokens_in), 0)  AS tin,
                   COALESCE(SUM(tokens_out), 0) AS tout,
                   COALESCE(SUM(cost_usd), 0)   AS cost
            FROM backend_calls
            GROUP BY backend, model
            ORDER BY n DESC
            LIMIT 30
            """
        ) as cur:
            per_model = list(await cur.fetchall())
    except Exception as exc:  # noqa: BLE001
        w.comment(f"ERROR emitting backend_calls: {exc}")
        return

    w.metric(
        "nexus_backend_calls_total",
        help="Cumulative backend call count.",
        kind="counter",
    )
    w.sample("nexus_backend_calls_total", int(row["n"] or 0))

    w.metric(
        "nexus_tokens_in_total",
        help="Cumulative prompt tokens sent to backends.",
        kind="counter",
    )
    w.sample("nexus_tokens_in_total", int(row["tin"] or 0))

    w.metric(
        "nexus_tokens_out_total",
        help="Cumulative completion tokens returned by backends.",
        kind="counter",
    )
    w.sample("nexus_tokens_out_total", int(row["tout"] or 0))

    w.metric(
        "nexus_cost_usd_total",
        help="Cumulative USD cost across every backend call.",
        kind="counter",
    )
    w.sample("nexus_cost_usd_total", float(row["cost"] or 0.0))

    w.metric(
        "nexus_backend_calls_by_model",
        help="Backend call count per (backend, model) — top 30 by count.",
        kind="gauge",
    )
    for r in per_model:
        w.sample(
            "nexus_backend_calls_by_model",
            int(r["n"] or 0),
            labels={
                "backend": r["backend"] or "unknown",
                "model": r["model"] or "unknown",
            },
        )


async def _emit_subsystem_counts(w: _Writer, app: "NexusApp") -> None:
    conn = _conn(app)
    if conn is None:
        return

    # Cache layers.
    try:
        async with conn.execute(
            "SELECT COUNT(*) AS n FROM cache_exact"
        ) as cur:
            cache_exact = int((await cur.fetchone())["n"] or 0)
    except Exception:  # noqa: BLE001
        cache_exact = 0
    try:
        async with conn.execute(
            "SELECT COUNT(*) AS n FROM cache_semantic"
        ) as cur:
            cache_semantic = int((await cur.fetchone())["n"] or 0)
    except Exception:  # noqa: BLE001
        cache_semantic = 0
    w.metric(
        "nexus_cache_entries",
        help="Entry count per cache layer.",
        kind="gauge",
    )
    w.sample("nexus_cache_entries", cache_exact, labels={"layer": "exact"})
    w.sample("nexus_cache_entries", cache_semantic, labels={"layer": "semantic"})

    for table, metric, help_text in (
        ("sessions", "nexus_sessions_total", "Total session count."),
        ("memory_items", "nexus_memory_items_total", "Long-term memory item count."),
        ("rag_documents", "nexus_rag_documents_total", "Indexed RAG document count."),
        ("rag_chunks", "nexus_rag_chunks_total", "Indexed RAG chunk count."),
        ("kg_entities", "nexus_kg_entities_total", "Knowledge-graph entity count."),
        ("kg_relations", "nexus_kg_relations_total", "Knowledge-graph relation count."),
        ("personas", "nexus_personas_total", "Registered persona count."),
    ):
        try:
            async with conn.execute(f"SELECT COUNT(*) AS n FROM {table}") as cur:
                total = int((await cur.fetchone())["n"] or 0)
        except Exception as exc:  # noqa: BLE001
            w.comment(f"ERROR emitting {metric}: {exc}")
            continue
        w.metric(metric, help=help_text, kind="gauge")
        w.sample(metric, total)


async def _emit_m5_counts(w: _Writer, app: "NexusApp") -> None:
    conn = _conn(app)
    if conn is None:
        return

    # Firewall events by action
    try:
        async with conn.execute(
            "SELECT action, COUNT(*) AS n FROM firewall_events GROUP BY action"
        ) as cur:
            rows = list(await cur.fetchall())
        w.metric(
            "nexus_firewall_events_total",
            help="Firewall audit events by action.",
            kind="counter",
        )
        for row in rows:
            w.sample(
                "nexus_firewall_events_total",
                int(row["n"] or 0),
                labels={"action": row["action"] or "unknown"},
            )
    except Exception as exc:  # noqa: BLE001
        w.comment(f"ERROR emitting firewall_events_total: {exc}")

    # Firewall rules (enabled/disabled)
    try:
        async with conn.execute(
            "SELECT enabled, COUNT(*) AS n FROM firewall_rules GROUP BY enabled"
        ) as cur:
            rows = list(await cur.fetchall())
        w.metric(
            "nexus_firewall_rules",
            help="Firewall rules by enabled state.",
            kind="gauge",
        )
        for row in rows:
            w.sample(
                "nexus_firewall_rules",
                int(row["n"] or 0),
                labels={"state": "enabled" if row["enabled"] else "disabled"},
            )
    except Exception as exc:  # noqa: BLE001
        w.comment(f"ERROR emitting firewall_rules: {exc}")

    # Scheduler jobs by status
    try:
        async with conn.execute(
            "SELECT status, COUNT(*) AS n FROM scheduled_jobs GROUP BY status"
        ) as cur:
            rows = list(await cur.fetchall())
        w.metric(
            "nexus_scheduler_jobs",
            help="Scheduler jobs by status.",
            kind="gauge",
        )
        for row in rows:
            w.sample(
                "nexus_scheduler_jobs",
                int(row["n"] or 0),
                labels={"status": row["status"] or "unknown"},
            )
    except Exception as exc:  # noqa: BLE001
        w.comment(f"ERROR emitting scheduler_jobs: {exc}")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _conn(app: "NexusApp") -> Any | None:
    """Return the shared aiosqlite connection, or ``None`` if unavailable."""
    db = getattr(app, "traces_db", None)
    if db is None:
        return None
    try:
        return db.conn
    except Exception:  # noqa: BLE001
        return None
