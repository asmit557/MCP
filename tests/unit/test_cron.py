"""Cron parser + next_after (M3 scheduler)."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from nexus.scheduler.cron import CronError, CronExpr, next_after


class TestParse:
    def test_star_expands_to_full_range(self) -> None:
        e = CronExpr.parse("* * * * *")
        assert e.minute == frozenset(range(0, 60))
        assert e.hour == frozenset(range(0, 24))

    def test_step_syntax(self) -> None:
        e = CronExpr.parse("*/15 * * * *")
        assert sorted(e.minute) == [0, 15, 30, 45]

    def test_list_syntax(self) -> None:
        e = CronExpr.parse("0 0 1,15 * *")
        assert sorted(e.day_of_month) == [1, 15]

    def test_range_syntax(self) -> None:
        e = CronExpr.parse("0 9-17 * * *")
        assert sorted(e.hour) == list(range(9, 18))

    def test_bare_int(self) -> None:
        e = CronExpr.parse("30 * * * *")
        assert e.minute == frozenset({30})

    def test_dow_normalisation_to_python_weekday(self) -> None:
        # Standard cron: 0=Sun..6=Sat.  Nexus normalises to Python weekday
        # where 0=Mon..6=Sun.  So "1-5" (Mon-Fri) → {0, 1, 2, 3, 4}.
        e = CronExpr.parse("0 9 * * 1-5")
        assert sorted(e.day_of_week) == [0, 1, 2, 3, 4]

    @pytest.mark.parametrize(
        "expr,snippet",
        [
            ("* * *", "5 fields"),
            ("99 * * * *", "out of range"),
            ("5-2 * * * *", "reversed"),
            ("*/0 * * * *", "step must be > 0"),
            ("a b c d e", "bad value"),
        ],
    )
    def test_invalid_raises(self, expr: str, snippet: str) -> None:
        with pytest.raises(CronError) as excinfo:
            CronExpr.parse(expr)
        assert snippet in str(excinfo.value)


class TestMatches:
    def test_every_minute_matches_any_time(self) -> None:
        e = CronExpr.parse("* * * * *")
        assert e.matches(datetime(2026, 6, 15, 13, 27, tzinfo=timezone.utc))

    def test_dom_dow_vixie_or_semantics(self) -> None:
        # 1st of month OR Sunday (weekday 6 in std cron, 6 shifted to 5 in Nexus)
        e = CronExpr.parse("0 0 1 * 0")
        # A Sunday that's the 15th should match (DOW alone qualifies).
        # 2026-11-15 is a Sunday.
        assert e.matches(datetime(2026, 11, 15, 0, 0, tzinfo=timezone.utc))
        # A Wednesday on the 1st should match (DOM alone qualifies).
        # 2026-07-01 is a Wednesday.
        assert e.matches(datetime(2026, 7, 1, 0, 0, tzinfo=timezone.utc))


class TestNextAfter:
    def test_finds_next_matching_time(self) -> None:
        e = CronExpr.parse("0 9 * * *")  # every day at 9am
        after = datetime(2026, 7, 20, 8, 47, tzinfo=timezone.utc)
        nxt = next_after(e, after)
        assert nxt == datetime(2026, 7, 20, 9, 0, tzinfo=timezone.utc)

    def test_rolls_to_next_day_when_already_past(self) -> None:
        e = CronExpr.parse("0 9 * * *")
        after = datetime(2026, 7, 20, 10, 0, tzinfo=timezone.utc)
        nxt = next_after(e, after)
        assert nxt == datetime(2026, 7, 21, 9, 0, tzinfo=timezone.utc)
