"""Unified cost ledger.

Rolls Nexus-internal spend (from ``backend_calls``) together with
external usage pulled from provider billing APIs into one report.  Two
import paths ship out of the box:

* **CSV** — ``import_csv(source, path)``.  Every provider that offers a
  billing dashboard also lets you export the underlying data as CSV.
  Users drop the download in, we parse per-source, dedup by
  ``unique_key``, and insert into the ``external_usage`` table.

* **API** — ``import_anthropic()`` / ``import_openai()``.  Both hit
  their usage endpoints using an admin API key pulled from the vault
  (``ANTHROPIC_ADMIN_KEY`` / ``OPENAI_ADMIN_KEY`` by default — override
  via ``config.costs.*_api_key_env``).  The vault stays untouched when
  disabled; API imports skip cleanly with a hint.

Design notes
------------

* **Dedup by unique_key.**  Each row carries a synthetic key
  ``{source}|{model}|{period_start}|{period_end}`` — re-running an
  import against overlapping windows is a no-op.
* **UTC everywhere.**  Timestamps stored as ISO-8601 UTC so periods
  ("month of July 2026") don't drift across local tzs.
* **Cheap summaries.**  Everything is aggregate SQL over the table plus
  a single scan of ``backend_calls`` for the same window.  No
  in-memory cost buckets — the dashboard reads the SQL directly.
"""

from __future__ import annotations

import csv
import io
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import structlog

from nexus.observability.traces_db import TracesDB
from nexus.observability.tracing import utcnow
from nexus.utils.hashing import short_hash

_log = structlog.get_logger(__name__)


class CostError(Exception):
    """Raised for validation errors surfaced to MCP tool callers."""


@dataclass(frozen=True, slots=True)
class ImportReport:
    """Summary from any ``import_*`` call."""

    source: str
    rows_read: int
    rows_inserted: int
    duplicates_skipped: int
    latency_ms: int


@dataclass(frozen=True, slots=True)
class Summary:
    """One rollup for a time window."""

    period_start: str
    period_end: str
    internal_cost_usd: float
    external_cost_usd: float
    total_cost_usd: float
    internal_call_count: int
    external_row_count: int
    by_source: dict[str, float] = field(default_factory=dict)


# The unique_key columns — kept as a tuple so a schema migration can
# extend it in one place without breaking existing dedup logic.
_UNIQUE_KEY_FIELDS = ("source", "model", "period_start", "period_end")


class CostLedger:
    """Imports + summaries — every method is idempotent."""

    def __init__(
        self,
        db: TracesDB,
        *,
        vault: Any = None,
        anthropic_env: str | None = "ANTHROPIC_ADMIN_KEY",
        openai_env: str | None = "OPENAI_ADMIN_KEY",
    ) -> None:
        self._db = db
        self._vault = vault
        self._anthropic_env = anthropic_env
        self._openai_env = openai_env

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def startup(self) -> None:
        """No-op — the table already exists from schema v14."""
        _log.info("costs.ready")

    # ------------------------------------------------------------------
    # CSV import
    # ------------------------------------------------------------------

    async def import_csv(
        self,
        source: str,
        path: str,
        *,
        currency: str = "USD",
    ) -> ImportReport:
        """Import usage rows from a CSV file.

        Recognised sources
        ------------------

        * ``anthropic`` — the "Usage report (CSV)" download from the
          Anthropic console.  Columns expected: ``date, model,
          input_tokens, output_tokens, cost_usd``.
        * ``openai`` — the OpenAI usage export.  Columns:
          ``date, model, requests, prompt_tokens, completion_tokens, cost``.
        * ``claude_pro_csv`` — freeform per-month CSV with columns
          ``period_start, period_end, cost_usd`` (Claude Pro doesn't
          export a real API breakdown).
        * ``generic`` — treat the file as ``{source_col, model,
          period_start, period_end, tokens_in, tokens_out, cost_usd}``.

        Args:
            source: One of the recognised source names above.  Non-standard
                values are accepted and stored verbatim — future importers
                can extend :func:`_parse_csv_row`.
            path: Filesystem path to the CSV.  ``.csv``, ``.tsv``, and
                comma / tab autodetection are all handled.
            currency: Only ``"USD"`` is supported for now; other codes
                raise.  Kept as an argument so the API is future-proof.
        """
        if currency.upper() != "USD":
            raise CostError(f"only USD is supported, got {currency!r}")
        p = Path(path).expanduser()
        if not p.is_file():
            raise CostError(f"not a file: {p}")

        start = time.time()
        try:
            raw = p.read_text(encoding="utf-8-sig", errors="replace")
        except OSError as exc:
            raise CostError(f"could not read {p}: {exc}") from exc

        # Sniff delimiter — CSV export dialects vary between providers.
        try:
            dialect = csv.Sniffer().sniff(raw[:2048], delimiters=",\t;")
        except csv.Error:
            dialect = csv.excel  # sensible default

        rows_read = 0
        rows_inserted = 0
        duplicates = 0
        for row in csv.DictReader(io.StringIO(raw), dialect=dialect):
            rows_read += 1
            parsed = _parse_csv_row(source, row)
            if parsed is None:
                continue
            inserted = await self._insert_row(**parsed)
            if inserted:
                rows_inserted += 1
            else:
                duplicates += 1
        return ImportReport(
            source=source,
            rows_read=rows_read,
            rows_inserted=rows_inserted,
            duplicates_skipped=duplicates,
            latency_ms=int((time.time() - start) * 1000),
        )

    # ------------------------------------------------------------------
    # API imports
    # ------------------------------------------------------------------

    async def import_anthropic(
        self,
        *,
        days: int = 30,
    ) -> ImportReport:
        """Pull the last ``days`` of usage from Anthropic's admin API.

        Requires an admin key stored in the vault under the name in
        ``config.costs.anthropic_api_key_env`` (default ``ANTHROPIC_ADMIN_KEY``).
        The vault must be enabled — we don't read env vars directly to
        keep the "single place for secrets" invariant.
        """
        return await self._api_import(
            source="anthropic",
            env_name=self._anthropic_env,
            days=days,
            fetch=self._fetch_anthropic,
        )

    async def import_openai(self, *, days: int = 30) -> ImportReport:
        """Pull the last ``days`` of usage from the OpenAI usage endpoint."""
        return await self._api_import(
            source="openai",
            env_name=self._openai_env,
            days=days,
            fetch=self._fetch_openai,
        )

    async def _api_import(
        self,
        *,
        source: str,
        env_name: str | None,
        days: int,
        fetch: Any,
    ) -> ImportReport:
        if days < 1 or days > 365:
            raise CostError("days must be between 1 and 365")
        if self._vault is None:
            raise CostError(
                "API import needs the vault (config.vault.enabled: true)"
            )
        if not env_name:
            raise CostError(f"no api key env configured for {source}")
        api_key = await self._vault.get(env_name)
        if not api_key:
            raise CostError(
                f"vault has no value for {env_name} — set it with vault_set"
            )
        start = time.time()
        end_dt = datetime.now(timezone.utc).replace(microsecond=0)
        start_dt = end_dt - timedelta(days=days)
        try:
            rows = await fetch(api_key, start_dt, end_dt)
        except Exception as exc:  # noqa: BLE001
            raise CostError(f"{source} usage fetch failed: {exc}") from exc

        rows_inserted = 0
        duplicates = 0
        for r in rows:
            r.setdefault("source", source)
            inserted = await self._insert_row(**r)
            if inserted:
                rows_inserted += 1
            else:
                duplicates += 1
        return ImportReport(
            source=source,
            rows_read=len(rows),
            rows_inserted=rows_inserted,
            duplicates_skipped=duplicates,
            latency_ms=int((time.time() - start) * 1000),
        )

    async def _fetch_anthropic(
        self, api_key: str, start_dt: datetime, end_dt: datetime
    ) -> list[dict[str, Any]]:
        """Call Anthropic's admin usage endpoint.

        Returns a list of already-parsed dicts ready for ``_insert_row``.
        The exact JSON shape isn't public-stable — we take a defensive
        pass and skip fields that look off.
        """
        import httpx

        # The admin API returns per-day usage per model; endpoint below
        # is the current documented one.  If it moves we'd surface a
        # 404 that the caller turns into a CostError.
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.get(
                "https://api.anthropic.com/v1/organizations/usage_report/messages",
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                },
                params={
                    "starting_at": start_dt.isoformat(),
                    "ending_at": end_dt.isoformat(),
                    "bucket_width": "1d",
                },
            )
            resp.raise_for_status()
            payload = resp.json()

        rows: list[dict[str, Any]] = []
        for bucket in payload.get("data") or []:
            for result in bucket.get("results") or []:
                rows.append({
                    "period_start": bucket.get("starting_at") or start_dt.isoformat(),
                    "period_end": bucket.get("ending_at") or end_dt.isoformat(),
                    "model": result.get("model") or "unknown",
                    "tokens_in": int(result.get("uncached_input_tokens") or 0),
                    "tokens_out": int(result.get("output_tokens") or 0),
                    "cost_usd": float(result.get("total_cost_usd") or 0),
                })
        return rows

    async def _fetch_openai(
        self, api_key: str, start_dt: datetime, end_dt: datetime
    ) -> list[dict[str, Any]]:
        """Call OpenAI's organisation usage endpoint."""
        import httpx

        # OpenAI's ``/v1/organization/usage`` needs an admin API key
        # (starts with ``sk-admin-``) — the user is expected to have
        # created one and stashed it in the vault.
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.get(
                "https://api.openai.com/v1/organization/usage/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                params={
                    "start_time": int(start_dt.timestamp()),
                    "end_time": int(end_dt.timestamp()),
                    "bucket_width": "1d",
                },
            )
            resp.raise_for_status()
            payload = resp.json()

        rows: list[dict[str, Any]] = []
        for bucket in payload.get("data") or []:
            start_iso = datetime.fromtimestamp(
                bucket.get("start_time", int(start_dt.timestamp())),
                tz=timezone.utc,
            ).isoformat()
            end_iso = datetime.fromtimestamp(
                bucket.get("end_time", int(end_dt.timestamp())),
                tz=timezone.utc,
            ).isoformat()
            for r in bucket.get("results") or []:
                rows.append({
                    "period_start": start_iso,
                    "period_end": end_iso,
                    "model": r.get("model") or "unknown",
                    "tokens_in": int(r.get("input_tokens") or 0),
                    "tokens_out": int(r.get("output_tokens") or 0),
                    "cost_usd": float(r.get("cost_usd") or 0),
                })
        return rows

    # ------------------------------------------------------------------
    # Summary + rollups
    # ------------------------------------------------------------------

    async def summary(
        self,
        *,
        period: str = "month",
        end: date | None = None,
    ) -> Summary:
        """Rollup for the trailing period.

        ``period`` accepts ``day`` / ``week`` / ``month`` / ``year`` /
        ``all``.  ``end`` defaults to today (UTC) — pass an explicit
        date to compute historical snapshots.
        """
        end_date = end or datetime.now(timezone.utc).date()
        start_date = _period_start(period, end_date)
        start_iso = _iso_date(start_date)
        end_iso = _iso_date(end_date + timedelta(days=1))  # exclusive upper bound

        internal_cost = 0.0
        internal_count = 0
        async with self._db.conn.execute(
            """
            SELECT COALESCE(SUM(cost_usd), 0) AS c,
                   COUNT(*) AS n
            FROM backend_calls
            WHERE started_at >= ? AND started_at < ?
            """,
            (start_iso, end_iso),
        ) as cur:
            row = await cur.fetchone()
        if row:
            internal_cost = float(row["c"] or 0)
            internal_count = int(row["n"] or 0)

        external_cost = 0.0
        external_count = 0
        by_source: dict[str, float] = {}
        async with self._db.conn.execute(
            """
            SELECT source, COALESCE(SUM(cost_usd), 0) AS c, COUNT(*) AS n
            FROM external_usage
            WHERE period_start >= ? AND period_start < ?
            GROUP BY source
            """,
            (start_iso, end_iso),
        ) as cur:
            for r in await cur.fetchall():
                cost = float(r["c"] or 0)
                by_source[r["source"]] = cost
                external_cost += cost
                external_count += int(r["n"] or 0)

        return Summary(
            period_start=start_iso,
            period_end=end_iso,
            internal_cost_usd=round(internal_cost, 6),
            external_cost_usd=round(external_cost, 6),
            total_cost_usd=round(internal_cost + external_cost, 6),
            internal_call_count=internal_count,
            external_row_count=external_count,
            by_source={k: round(v, 6) for k, v in by_source.items()},
        )

    async def by_backend(
        self, *, period: str = "month", end: date | None = None
    ) -> list[dict[str, Any]]:
        """Per-model cost + call count over the same window as ``summary``."""
        end_date = end or datetime.now(timezone.utc).date()
        start_date = _period_start(period, end_date)
        start_iso = _iso_date(start_date)
        end_iso = _iso_date(end_date + timedelta(days=1))

        rows: dict[tuple[str, str], dict[str, Any]] = {}

        async with self._db.conn.execute(
            """
            SELECT backend, model,
                   COALESCE(SUM(cost_usd), 0) AS c,
                   COALESCE(SUM(tokens_in), 0) AS ti,
                   COALESCE(SUM(tokens_out), 0) AS to_,
                   COUNT(*) AS n
            FROM backend_calls
            WHERE started_at >= ? AND started_at < ?
            GROUP BY backend, model
            """,
            (start_iso, end_iso),
        ) as cur:
            for r in await cur.fetchall():
                key = (r["backend"], r["model"])
                rows[key] = {
                    "backend": r["backend"],
                    "model": r["model"],
                    "source": "internal",
                    "cost_usd": round(float(r["c"] or 0), 6),
                    "tokens_in": int(r["ti"] or 0),
                    "tokens_out": int(r["to_"] or 0),
                    "call_count": int(r["n"] or 0),
                }

        async with self._db.conn.execute(
            """
            SELECT source, model,
                   COALESCE(SUM(cost_usd), 0) AS c,
                   COALESCE(SUM(tokens_in), 0) AS ti,
                   COALESCE(SUM(tokens_out), 0) AS to_,
                   COUNT(*) AS n
            FROM external_usage
            WHERE period_start >= ? AND period_start < ?
            GROUP BY source, model
            """,
            (start_iso, end_iso),
        ) as cur:
            for r in await cur.fetchall():
                key = (r["source"], r["model"] or "unknown")
                # Merge additively — internal + external for same source/model.
                base = rows.get(key) or {
                    "backend": r["source"],
                    "model": r["model"] or "unknown",
                    "source": "external",
                    "cost_usd": 0.0,
                    "tokens_in": 0,
                    "tokens_out": 0,
                    "call_count": 0,
                }
                base["cost_usd"] = round(
                    base["cost_usd"] + float(r["c"] or 0), 6
                )
                base["tokens_in"] += int(r["ti"] or 0)
                base["tokens_out"] += int(r["to_"] or 0)
                base["call_count"] += int(r["n"] or 0)
                rows[key] = base

        return sorted(rows.values(), key=lambda r: -r["cost_usd"])

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    async def _insert_row(
        self,
        *,
        source: str,
        period_start: str,
        period_end: str,
        tokens_in: int = 0,
        tokens_out: int = 0,
        cost_usd: float = 0.0,
        model: str | None = None,
        metadata_json: str | None = None,
    ) -> bool:
        """INSERT unless the ``unique_key`` already exists.  Return True on insert."""
        norm_start = _normalise_ts(period_start)
        norm_end = _normalise_ts(period_end)
        model_str = (model or "unknown").strip() or "unknown"
        unique_key = "|".join([source, model_str, norm_start, norm_end])
        row_id = short_hash(unique_key, length=16)

        async with self._db.conn.execute(
            "SELECT id FROM external_usage WHERE unique_key = ?", (unique_key,)
        ) as cur:
            if await cur.fetchone() is not None:
                return False

        async with self._db.write_lock:
            await self._db.conn.execute(
                """
                INSERT INTO external_usage
                    (id, source, period_start, period_end,
                     tokens_in, tokens_out, cost_usd, model,
                     imported_at, unique_key, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row_id, source, norm_start, norm_end,
                    int(tokens_in or 0), int(tokens_out or 0),
                    float(cost_usd or 0),
                    model_str,
                    utcnow().isoformat(),
                    unique_key, metadata_json,
                ),
            )
            await self._db.conn.commit()
        return True


# ---------------------------------------------------------------------------
# CSV parsing dispatch — one function per known provider
# ---------------------------------------------------------------------------


def _parse_csv_row(source: str, row: dict[str, str]) -> dict[str, Any] | None:
    """Dispatch to the right per-provider parser.  Return ``None`` on skip."""
    src = source.lower().strip()
    if src == "anthropic":
        return _parse_anthropic_csv(row)
    if src == "openai":
        return _parse_openai_csv(row)
    if src == "claude_pro_csv":
        return _parse_claude_pro_csv(row)
    return _parse_generic_csv(source, row)


def _parse_anthropic_csv(row: dict[str, str]) -> dict[str, Any] | None:
    try:
        day = _lookup(row, "date", "day")
        if not day:
            return None
        return {
            "source": "anthropic",
            "period_start": day,
            "period_end": day,
            "model": _lookup(row, "model", "model_name") or "unknown",
            "tokens_in": _int_or(_lookup(row, "input_tokens", "prompt_tokens"), 0),
            "tokens_out": _int_or(
                _lookup(row, "output_tokens", "completion_tokens"), 0
            ),
            "cost_usd": _float_or(_lookup(row, "cost_usd", "cost"), 0.0),
        }
    except Exception:  # noqa: BLE001
        return None


def _parse_openai_csv(row: dict[str, str]) -> dict[str, Any] | None:
    try:
        day = _lookup(row, "date", "day")
        if not day:
            return None
        return {
            "source": "openai",
            "period_start": day,
            "period_end": day,
            "model": _lookup(row, "model", "model_name") or "unknown",
            "tokens_in": _int_or(_lookup(row, "prompt_tokens", "input_tokens"), 0),
            "tokens_out": _int_or(
                _lookup(row, "completion_tokens", "output_tokens"), 0
            ),
            "cost_usd": _float_or(_lookup(row, "cost", "cost_usd"), 0.0),
        }
    except Exception:  # noqa: BLE001
        return None


def _parse_claude_pro_csv(row: dict[str, str]) -> dict[str, Any] | None:
    """Claude Pro billing: only ``period_start``, ``period_end``, and a cost."""
    try:
        return {
            "source": "claude_pro",
            "period_start": (
                _lookup(row, "period_start", "start", "from") or ""
            ),
            "period_end": _lookup(row, "period_end", "end", "to") or "",
            "model": "claude-pro-subscription",
            "cost_usd": _float_or(_lookup(row, "cost_usd", "amount"), 0.0),
        }
    except Exception:  # noqa: BLE001
        return None


def _parse_generic_csv(
    source: str, row: dict[str, str]
) -> dict[str, Any] | None:
    """Fallback: read columns literally; skip if the shape is unrecognisable."""
    try:
        return {
            "source": source,
            "period_start": _lookup(row, "period_start", "date", "day") or "",
            "period_end": _lookup(row, "period_end", "date", "day") or "",
            "model": _lookup(row, "model") or "unknown",
            "tokens_in": _int_or(_lookup(row, "tokens_in"), 0),
            "tokens_out": _int_or(_lookup(row, "tokens_out"), 0),
            "cost_usd": _float_or(_lookup(row, "cost_usd", "cost"), 0.0),
        }
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _lookup(row: dict[str, str], *keys: str) -> str | None:
    """Case-insensitive column lookup — CSVs from different eras vary."""
    lower = {k.lower().strip(): v for k, v in row.items() if isinstance(k, str)}
    for k in keys:
        v = lower.get(k.lower())
        if v is None:
            continue
        s = str(v).strip()
        if s:
            return s
    return None


def _int_or(raw: Any, default: int) -> int:
    try:
        return int(float(str(raw).strip() or default))
    except (TypeError, ValueError):
        return default


def _float_or(raw: Any, default: float) -> float:
    try:
        # Strip common currency prefixes like "$0.12".
        s = str(raw or default).strip().lstrip("$").replace(",", "")
        return float(Decimal(s))
    except (TypeError, ValueError, ArithmeticError):
        return default


def _iso_date(d: date) -> str:
    return d.isoformat()


def _normalise_ts(raw: str) -> str:
    """Coerce mixed timestamp shapes into ISO YYYY-MM-DD (or full ISO if present).

    Accepts ``2026-07-15``, ``2026-07-15T09:00:00Z``, and the RFC3339-with-
    offset shapes emitted by the provider APIs — leaves them alone if they
    already parse, otherwise returns the string verbatim so an oddly-shaped
    provider export doesn't lose data.
    """
    if not raw:
        return raw
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        return parsed.astimezone(timezone.utc).isoformat()
    except ValueError:
        # Might already be a bare date.
        try:
            date.fromisoformat(raw)
            return raw
        except ValueError:
            return raw


def _period_start(period: str, end_date: date) -> date:
    """Compute the start date for a trailing ``period`` ending at ``end_date``."""
    p = period.strip().lower()
    if p == "day":
        return end_date
    if p == "week":
        return end_date - timedelta(days=6)
    if p == "month":
        return end_date - timedelta(days=29)
    if p == "year":
        return end_date - timedelta(days=364)
    if p == "all":
        return date(2000, 1, 1)  # comfortably before Nexus existed
    raise CostError(f"unknown period: {period!r}")


__all__ = [
    "CostError",
    "CostLedger",
    "ImportReport",
    "Summary",
]
