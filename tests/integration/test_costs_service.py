"""Integration tests for :class:`CostLedger`.

Uses the real DB.  CSV parsers are exercised with tiny in-memory
fixtures written to tmp files; API imports are covered by a monkey-
patched fetch method so no network calls occur.
"""

from __future__ import annotations

import io
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from nexus.costs import CostError, CostLedger


@pytest.fixture
async def ledger(traces_db: Any) -> CostLedger:
    l = CostLedger(traces_db)
    await l.startup()
    return l


def _write_csv(tmp: Path, name: str, content: str) -> Path:
    p = tmp / name
    p.write_text(content, encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# CSV imports
# ---------------------------------------------------------------------------


class TestAnthropicCsv:
    async def test_imports_rows(
        self, ledger: CostLedger, tmp_path: Path
    ) -> None:
        p = _write_csv(
            tmp_path,
            "anthropic.csv",
            "date,model,input_tokens,output_tokens,cost_usd\n"
            "2026-07-01,claude-sonnet,1000,500,0.012\n"
            "2026-07-02,claude-sonnet,2000,900,0.024\n",
        )
        r = await ledger.import_csv("anthropic", str(p))
        assert r.rows_read == 2
        assert r.rows_inserted == 2
        assert r.duplicates_skipped == 0

    async def test_reimport_is_no_op(
        self, ledger: CostLedger, tmp_path: Path
    ) -> None:
        p = _write_csv(
            tmp_path,
            "anthropic.csv",
            "date,model,input_tokens,output_tokens,cost_usd\n"
            "2026-07-01,claude-sonnet,1000,500,0.012\n",
        )
        await ledger.import_csv("anthropic", str(p))
        r2 = await ledger.import_csv("anthropic", str(p))
        assert r2.rows_inserted == 0
        assert r2.duplicates_skipped == 1

    async def test_currency_prefix_handled(
        self, ledger: CostLedger, tmp_path: Path
    ) -> None:
        p = _write_csv(
            tmp_path,
            "anthropic.csv",
            "date,model,input_tokens,output_tokens,cost_usd\n"
            "2026-07-01,claude-sonnet,1000,500,$0.012\n",
        )
        r = await ledger.import_csv("anthropic", str(p))
        assert r.rows_inserted == 1


class TestOpenaiCsv:
    async def test_imports_rows(
        self, ledger: CostLedger, tmp_path: Path
    ) -> None:
        p = _write_csv(
            tmp_path,
            "openai.csv",
            "date,model,prompt_tokens,completion_tokens,cost\n"
            "2026-07-01,gpt-4o-mini,1200,600,0.008\n",
        )
        r = await ledger.import_csv("openai", str(p))
        assert r.rows_inserted == 1


class TestClaudeProCsv:
    async def test_period_only_row(
        self, ledger: CostLedger, tmp_path: Path
    ) -> None:
        p = _write_csv(
            tmp_path,
            "pro.csv",
            "period_start,period_end,cost_usd\n"
            "2026-07-01,2026-07-31,20.00\n",
        )
        r = await ledger.import_csv("claude_pro_csv", str(p))
        assert r.rows_inserted == 1


class TestValidation:
    async def test_missing_file(self, ledger: CostLedger) -> None:
        with pytest.raises(CostError, match="not a file"):
            await ledger.import_csv("anthropic", "/nope/never.csv")

    async def test_non_usd_rejected(
        self, ledger: CostLedger, tmp_path: Path
    ) -> None:
        p = _write_csv(
            tmp_path,
            "x.csv",
            "date,model,cost_usd\n2026-07-01,x,0.01\n",
        )
        with pytest.raises(CostError, match="USD"):
            await ledger.import_csv("anthropic", str(p), currency="EUR")


# ---------------------------------------------------------------------------
# API imports (fetch stubbed)
# ---------------------------------------------------------------------------


class _StubVault:
    def __init__(self, mapping: dict[str, str]) -> None:
        self._m = mapping

    async def get(self, name: str) -> str | None:
        return self._m.get(name)


class TestApiImport:
    async def test_requires_vault(
        self, ledger: CostLedger
    ) -> None:
        with pytest.raises(CostError, match="vault"):
            await ledger.import_anthropic(days=7)

    async def test_missing_key_raises(
        self, traces_db: Any
    ) -> None:
        l = CostLedger(traces_db, vault=_StubVault({}))
        await l.startup()
        with pytest.raises(CostError, match="ANTHROPIC_ADMIN_KEY"):
            await l.import_anthropic(days=7)

    async def test_stubbed_fetch_persists_rows(
        self, traces_db: Any
    ) -> None:
        vault = _StubVault({"ANTHROPIC_ADMIN_KEY": "sk-admin-fake"})
        l = CostLedger(traces_db, vault=vault)
        await l.startup()

        async def _fake_fetch(api_key: str, start_dt: Any, end_dt: Any) -> list[dict[str, Any]]:
            assert api_key == "sk-admin-fake"
            return [
                {
                    "period_start": "2026-07-01",
                    "period_end": "2026-07-01",
                    "model": "claude-sonnet",
                    "tokens_in": 100,
                    "tokens_out": 50,
                    "cost_usd": 0.05,
                },
                {
                    "period_start": "2026-07-02",
                    "period_end": "2026-07-02",
                    "model": "claude-sonnet",
                    "tokens_in": 200,
                    "tokens_out": 80,
                    "cost_usd": 0.09,
                },
            ]

        l._fetch_anthropic = _fake_fetch  # type: ignore[method-assign]
        r = await l.import_anthropic(days=7)
        assert r.rows_inserted == 2


# ---------------------------------------------------------------------------
# Summary + rollup
# ---------------------------------------------------------------------------


class TestSummary:
    async def test_month_period_totals(
        self, ledger: CostLedger, tmp_path: Path
    ) -> None:
        today = datetime.now(timezone.utc).date().isoformat()
        p = _write_csv(
            tmp_path,
            "sum.csv",
            f"date,model,input_tokens,output_tokens,cost_usd\n"
            f"{today},claude-sonnet,1000,500,1.50\n",
        )
        await ledger.import_csv("anthropic", str(p))
        s = await ledger.summary(period="month")
        assert s.external_cost_usd == pytest.approx(1.50)
        assert s.by_source.get("anthropic") == pytest.approx(1.50)
        assert s.total_cost_usd == pytest.approx(s.external_cost_usd + s.internal_cost_usd)

    async def test_all_period_includes_old_rows(
        self, ledger: CostLedger, tmp_path: Path
    ) -> None:
        p = _write_csv(
            tmp_path,
            "old.csv",
            "date,model,input_tokens,output_tokens,cost_usd\n"
            "2020-01-01,ancient,10,5,0.01\n",
        )
        await ledger.import_csv("anthropic", str(p))
        s = await ledger.summary(period="all")
        assert s.external_cost_usd >= 0.01

    async def test_unknown_period_rejected(
        self, ledger: CostLedger
    ) -> None:
        with pytest.raises(CostError, match="period"):
            await ledger.summary(period="fortnight")

    async def test_by_backend_rows_sorted_by_cost(
        self, ledger: CostLedger, tmp_path: Path
    ) -> None:
        today = datetime.now(timezone.utc).date().isoformat()
        p = _write_csv(
            tmp_path,
            "rows.csv",
            "date,model,input_tokens,output_tokens,cost_usd\n"
            f"{today},claude-opus,100,50,5.00\n"
            f"{today},claude-haiku,100,50,0.05\n",
        )
        await ledger.import_csv("anthropic", str(p))
        rows = await ledger.by_backend(period="month")
        assert rows[0]["cost_usd"] >= rows[-1]["cost_usd"]
