"""Tiny cron expression parser and evaluator.

Supports 5 fields — ``minute hour day-of-month month day-of-week`` — with
the usual notation:

* ``*`` — every unit.
* ``*/N`` — every N units starting from field minimum.
* ``a-b`` — inclusive range.
* ``a,b,c`` — union of listed values.
* Bare integer — single value.

DOM/DOW combining follows Vixie cron: if BOTH day-of-month and
day-of-week are constrained (neither is ``*``), a match on either one
qualifies (OR).  If only one is constrained, that one is required.  All
times are treated as UTC — callers should convert to local time if they
need day boundaries relative to the user.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

_MINUTE = (0, 59)
_HOUR = (0, 23)
_DOM = (1, 31)
_MONTH = (1, 12)
_DOW = (0, 6)  # 0=Monday to match Python's ``weekday()``.  Standard cron
# uses 0=Sunday; we normalise below.


class CronError(Exception):
    """Raised on invalid cron expressions."""


@dataclass(frozen=True, slots=True)
class CronExpr:
    """Parsed cron expression."""

    minute: frozenset[int]
    hour: frozenset[int]
    day_of_month: frozenset[int]
    month: frozenset[int]
    day_of_week: frozenset[int]
    dom_star: bool
    dow_star: bool
    raw: str

    @classmethod
    def parse(cls, expr: str) -> "CronExpr":
        parts = expr.strip().split()
        if len(parts) != 5:
            raise CronError(
                f"cron needs 5 fields (got {len(parts)}): {expr!r}"
            )
        min_s, hour_s, dom_s, mon_s, dow_s = parts
        # Standard cron uses 0=Sunday..6=Saturday.  Python's
        # ``datetime.weekday()`` uses 0=Monday..6=Sunday.  Shift on parse.
        raw_dow = _parse_field(dow_s, 0, 6, "day-of-week")
        shifted_dow = frozenset((d - 1) % 7 for d in raw_dow)
        return cls(
            minute=_parse_field(min_s, *_MINUTE, "minute"),
            hour=_parse_field(hour_s, *_HOUR, "hour"),
            day_of_month=_parse_field(dom_s, *_DOM, "day-of-month"),
            month=_parse_field(mon_s, *_MONTH, "month"),
            day_of_week=shifted_dow,
            dom_star=(dom_s == "*"),
            dow_star=(dow_s == "*"),
            raw=expr,
        )

    def matches(self, when: datetime) -> bool:
        w = when.replace(second=0, microsecond=0)
        if w.minute not in self.minute:
            return False
        if w.hour not in self.hour:
            return False
        if w.month not in self.month:
            return False
        # Vixie-style DOM/DOW combining.
        dom_ok = w.day in self.day_of_month
        dow_ok = w.weekday() in self.day_of_week
        if self.dom_star and self.dow_star:
            return True
        if self.dom_star:
            return dow_ok
        if self.dow_star:
            return dom_ok
        return dom_ok or dow_ok


def _parse_field(
    text: str, lo: int, hi: int, label: str
) -> frozenset[int]:
    if text == "*":
        return frozenset(range(lo, hi + 1))
    values: set[int] = set()
    for chunk in text.split(","):
        chunk = chunk.strip()
        if not chunk:
            raise CronError(f"empty entry in {label}: {text!r}")
        if "/" in chunk:
            base, step_s = chunk.split("/", 1)
            try:
                step = int(step_s)
            except ValueError as exc:
                raise CronError(
                    f"bad step in {label}: {chunk!r}"
                ) from exc
            if step <= 0:
                raise CronError(f"step must be > 0 in {label}: {chunk!r}")
            if base == "*":
                start, end = lo, hi
            elif "-" in base:
                start, end = _parse_range(base, lo, hi, label)
            else:
                try:
                    start = int(base)
                except ValueError as exc:
                    raise CronError(
                        f"bad value in {label}: {chunk!r}"
                    ) from exc
                end = hi
            values.update(range(start, end + 1, step))
        elif "-" in chunk:
            start, end = _parse_range(chunk, lo, hi, label)
            values.update(range(start, end + 1))
        else:
            try:
                values.add(int(chunk))
            except ValueError as exc:
                raise CronError(
                    f"bad value in {label}: {chunk!r}"
                ) from exc
    for v in values:
        if v < lo or v > hi:
            raise CronError(
                f"{label} value {v} out of range [{lo}, {hi}]"
            )
    return frozenset(values)


def _parse_range(text: str, lo: int, hi: int, label: str) -> tuple[int, int]:
    start_s, end_s = text.split("-", 1)
    try:
        start, end = int(start_s), int(end_s)
    except ValueError as exc:
        raise CronError(f"bad range in {label}: {text!r}") from exc
    if start > end:
        raise CronError(f"reversed range in {label}: {text!r}")
    return start, end


def next_after(expr: CronExpr, after: datetime) -> datetime:
    """First :class:`CronExpr` match strictly after ``after``.

    Naive one-minute-at-a-time scan.  Bounded at 366 days so a
    permanently-unsatisfiable expression (e.g. ``30 * 31 2 *`` — Feb 31)
    raises rather than looping forever.
    """
    if after.tzinfo is None:
        after = after.replace(tzinfo=timezone.utc)
    candidate = (after + timedelta(minutes=1)).replace(second=0, microsecond=0)
    for _ in range(366 * 24 * 60):
        if expr.matches(candidate):
            return candidate
        candidate += timedelta(minutes=1)
    raise CronError(
        f"no match within 366 days for cron {expr.raw!r}"
    )
