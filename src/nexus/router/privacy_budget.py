"""Privacy budget (F54) — monthly cap on data leaving the machine to cloud.

Purpose
-------

Turn "how much of my prompts have I sent to OpenAI this month?" from an
anxious guess into a hard number.  Each cloud generation writes a row into
``privacy_budget_log`` recording ``(trace_id, backend, bytes_to_cloud)``.
The current-cycle sum is compared against a configured cap; when the cap
is reached we can either force-route to local models, warn, or block
outright.

Enforcement model
-----------------

Consulted twice per request from :class:`~nexus.router.pipeline.RouterPipeline`:

1. **Pre-route** — :meth:`check_before_route` returns a
   :class:`BudgetDecision`.  The pipeline uses that to:

   * short-circuit with a synthetic block response (``on_exhaust=block``),
   * or inject ``require_local=True`` into the route constraints
     (``on_exhaust=force_local``),
   * or just log the overrun and let the request through (``on_exhaust=warn``).

2. **Post-generation** — :meth:`record_cloud_call` writes actual bytes to
   ``privacy_budget_log`` for the cloud call that just completed.  Local
   generations are never recorded.

Cycle model
-----------

* Cycle = calendar month in UTC, starting at day 1 midnight.
* ``current_usage`` sums all ``privacy_budget_log`` rows where
  ``at >= cycle_start``.
* Alerts fire once per threshold per cycle; the in-memory dedupe set is
  cleared automatically on month rollover.
* Old rows are not deleted — they're kept for audit.  Add periodic sweeps
  in M4 if the log grows large.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal

import structlog

from nexus.observability.traces_db import TracesDB
from nexus.observability.tracing import utcnow

_log = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------

OnExhaustMode = Literal["force_local", "warn", "block"]


@dataclass(frozen=True, slots=True)
class BudgetStatus:
    """Snapshot of the current cycle's budget usage."""

    used_bytes: int
    max_bytes: int
    remaining_bytes: int
    usage_ratio: float
    """``used / max``, clamped to ``[0, 1]`` for display.  Values > 1 mean
    the budget has been exceeded (only reachable when ``on_exhaust=warn``)."""
    cycle_start: datetime
    on_exhaust: str
    alerts_fired: list[float]
    """Thresholds already alerted for this cycle."""


@dataclass(frozen=True, slots=True)
class BudgetDecision:
    """Router-facing decision produced by :meth:`PrivacyBudget.check_before_route`."""

    allow_cloud: bool
    """When ``False``, the request must not touch a cloud backend."""
    force_local: bool
    """When ``True``, inject ``require_local=True`` into route constraints."""
    blocked: bool
    """When ``True``, refuse the request outright with a synthetic response."""
    reason: str | None
    """Human-readable rationale.  ``None`` on normal allow."""
    estimated_bytes: int
    """Bytes the caller intends to send if allowed.  Used for logging."""


# ---------------------------------------------------------------------------
# Budget class
# ---------------------------------------------------------------------------


class PrivacyBudget:
    """Track + enforce monthly cloud-byte limits."""

    def __init__(
        self,
        db: TracesDB,
        *,
        max_bytes_per_month: int = 100_000_000,
        on_exhaust: OnExhaustMode = "force_local",
        alert_at: list[float] | None = None,
    ) -> None:
        if max_bytes_per_month < 0:
            raise ValueError("max_bytes_per_month must be >= 0")
        self._db = db
        self._max_bytes = int(max_bytes_per_month)
        self._on_exhaust: OnExhaustMode = on_exhaust
        self._alert_at: list[float] = sorted(alert_at or [0.5, 0.8, 0.95])

        # In-memory alert dedupe.  Cleared on month rollover.
        self._alerts_fired: set[float] = set()
        self._current_cycle: datetime = _month_start()
        self._alerts_lock = asyncio.Lock()

    # ------------------------------------------------------------------
    # Read side
    # ------------------------------------------------------------------

    async def current_usage(self, since: datetime | None = None) -> int:
        """Bytes sent to cloud since ``since`` (default = current cycle start)."""
        cycle_start = since or self._current_cycle_start_now()
        conn = self._db.conn
        async with conn.execute(
            "SELECT COALESCE(SUM(bytes_to_cloud), 0) AS total "
            "FROM privacy_budget_log WHERE at >= ?",
            (cycle_start.isoformat(),),
        ) as cur:
            row = await cur.fetchone()
        return int(row["total"] or 0)

    async def status(self) -> BudgetStatus:
        used = await self.current_usage()
        remaining = max(0, self._max_bytes - used)
        ratio = (used / self._max_bytes) if self._max_bytes > 0 else 0.0
        return BudgetStatus(
            used_bytes=used,
            max_bytes=self._max_bytes,
            remaining_bytes=remaining,
            usage_ratio=round(ratio, 4),
            cycle_start=self._current_cycle_start_now(),
            on_exhaust=self._on_exhaust,
            alerts_fired=sorted(self._alerts_fired),
        )

    # ------------------------------------------------------------------
    # Enforcement side
    # ------------------------------------------------------------------

    async def check_before_route(
        self,
        prompt: str,
        system: str | None = None,
    ) -> BudgetDecision:
        """Compute the decision the pipeline should honour for this request.

        Consults *current* usage, projects the request's bytes on top, and
        emits alerts as thresholds are crossed.  Never raises — a corrupt
        log or DB error yields an ``allow`` decision (fail-open, since the
        budget is a soft policy, not a security control).
        """
        estimated = _estimate_request_bytes(prompt, system)

        try:
            used = await self.current_usage()
        except Exception as exc:  # noqa: BLE001
            _log.warning("privacy_budget.usage_query_failed", error=str(exc)[:200])
            return BudgetDecision(
                allow_cloud=True,
                force_local=False,
                blocked=False,
                reason=None,
                estimated_bytes=estimated,
            )

        await self._maybe_fire_alerts(used)

        would_be = used + estimated
        exhausted = would_be > self._max_bytes

        if not exhausted:
            return BudgetDecision(
                allow_cloud=True,
                force_local=False,
                blocked=False,
                reason=None,
                estimated_bytes=estimated,
            )

        # Over budget — apply the configured policy.
        if self._on_exhaust == "block":
            return BudgetDecision(
                allow_cloud=False,
                force_local=False,
                blocked=True,
                reason=(
                    f"privacy budget exhausted: "
                    f"{used:,}/{self._max_bytes:,} bytes this cycle"
                ),
                estimated_bytes=estimated,
            )
        if self._on_exhaust == "force_local":
            return BudgetDecision(
                allow_cloud=False,
                force_local=True,
                blocked=False,
                reason=(
                    f"privacy budget exhausted: forcing local backend "
                    f"({used:,}/{self._max_bytes:,} bytes)"
                ),
                estimated_bytes=estimated,
            )
        # warn — let it through with a log line
        _log.warning(
            "privacy_budget.overrun_warn",
            used_bytes=used,
            max_bytes=self._max_bytes,
            estimated_bytes=estimated,
        )
        return BudgetDecision(
            allow_cloud=True,
            force_local=False,
            blocked=False,
            reason=(
                f"privacy budget exceeded (warn-only): "
                f"{used:,}/{self._max_bytes:,} bytes"
            ),
            estimated_bytes=estimated,
        )

    async def record_cloud_call(
        self,
        *,
        trace_id: str,
        backend: str,
        prompt: str,
        system: str | None,
        response_content: str,
    ) -> int:
        """Log a completed cloud generation's byte cost.  Returns bytes recorded.

        Called after the pipeline gets a successful cloud response.  Local
        generations never call this — the log only tracks data that actually
        left the machine.
        """
        total = (
            _estimate_request_bytes(prompt, system)
            + len(response_content.encode("utf-8"))
        )
        conn = self._db.conn
        async with self._db.write_lock:
            try:
                await conn.execute(
                    "INSERT INTO privacy_budget_log "
                    "(trace_id, bytes_to_cloud, backend, at) "
                    "VALUES (?, ?, ?, ?)",
                    (trace_id, total, backend, utcnow().isoformat()),
                )
                await conn.commit()
            except Exception as exc:  # noqa: BLE001
                _log.warning(
                    "privacy_budget.record_failed",
                    error=str(exc)[:200],
                )
                return 0
        return total

    async def reset(self) -> int:
        """Clear the entire budget log (typically only for tests / cycle rollover).

        Returns the number of rows deleted.
        """
        conn = self._db.conn
        async with self._db.write_lock:
            cur = await conn.execute("DELETE FROM privacy_budget_log")
            deleted = cur.rowcount or 0
            await conn.commit()
        async with self._alerts_lock:
            self._alerts_fired.clear()
        _log.info("privacy_budget.reset", rows_deleted=deleted)
        return deleted

    # ------------------------------------------------------------------
    # Config-level introspection (used by MCP tools + dashboard)
    # ------------------------------------------------------------------

    @property
    def max_bytes(self) -> int:
        return self._max_bytes

    @property
    def on_exhaust(self) -> OnExhaustMode:
        return self._on_exhaust

    @property
    def alert_thresholds(self) -> list[float]:
        return list(self._alert_at)

    # ==================================================================
    # Internals
    # ==================================================================

    def _current_cycle_start_now(self) -> datetime:
        return _month_start()

    async def _maybe_fire_alerts(self, used_bytes: int) -> None:
        """Emit a warning per newly-crossed threshold.  Handles month rollover."""
        current_cycle = self._current_cycle_start_now()
        async with self._alerts_lock:
            if current_cycle != self._current_cycle:
                # New month — reset dedupe.
                _log.info(
                    "privacy_budget.cycle_rollover",
                    old=self._current_cycle.isoformat(),
                    new=current_cycle.isoformat(),
                )
                self._current_cycle = current_cycle
                self._alerts_fired.clear()

            if self._max_bytes <= 0:
                return  # unlimited
            ratio = used_bytes / self._max_bytes
            for threshold in self._alert_at:
                if ratio >= threshold and threshold not in self._alerts_fired:
                    self._alerts_fired.add(threshold)
                    _log.warning(
                        "privacy_budget.threshold_crossed",
                        threshold=threshold,
                        used_bytes=used_bytes,
                        max_bytes=self._max_bytes,
                        ratio=round(ratio, 3),
                    )


# ---------------------------------------------------------------------------
# Helpers (module-level so tests can hit them)
# ---------------------------------------------------------------------------


def _month_start(now: datetime | None = None) -> datetime:
    """First moment of the current UTC calendar month."""
    n = now or utcnow()
    if n.tzinfo is None:
        n = n.replace(tzinfo=timezone.utc)
    return n.replace(day=1, hour=0, minute=0, second=0, microsecond=0)


def _estimate_request_bytes(prompt: str, system: str | None) -> int:
    """UTF-8 byte size of the outgoing request payload's text component.

    Approximate — doesn't account for JSON framing, tool schemas, etc.  Off
    by a few percent, which is fine at monthly-budget granularity.
    """
    total = len(prompt.encode("utf-8"))
    if system:
        total += len(system.encode("utf-8"))
    return total


# ---------------------------------------------------------------------------
# Config-driven factory
# ---------------------------------------------------------------------------


def build_from_config(db: TracesDB, config: Any) -> "PrivacyBudget | None":
    """Instantiate from a :class:`~nexus.config.PrivacyBudgetConfig`.

    Returns ``None`` when the budget is disabled — the pipeline treats that
    as "no privacy enforcement" and skips the pre-route check entirely.
    """
    if not getattr(config, "enabled", False):
        return None
    return PrivacyBudget(
        db,
        max_bytes_per_month=int(getattr(config, "max_bytes_per_month", 100_000_000)),
        on_exhaust=getattr(config, "on_exhaust", "force_local"),  # type: ignore[arg-type]
        alert_at=list(getattr(config, "alert_at", []) or None),
    )
