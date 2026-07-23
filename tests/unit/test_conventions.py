"""Structured-log conventions + linter (M6 logging polish)."""

from __future__ import annotations

from pathlib import Path

import pytest

from nexus.observability.conventions import (
    LintFinding,
    SHARED_FIELDS,
    is_valid_event_name,
    lint_log_events,
)


class TestValidEventName:
    @pytest.mark.parametrize(
        "name",
        [
            "db.connected",
            "router.decision",
            "cache.exact.store_failed",
            "scheduler.job_enqueued",
            "personas.created",
            "a.b.c.d.e",  # arbitrary depth
        ],
    )
    def test_valid(self, name: str) -> None:
        assert is_valid_event_name(name)

    @pytest.mark.parametrize(
        "name",
        [
            "dbConnected",     # camelCase
            "connected",       # missing subsystem prefix
            "db_connected",    # underscore separator instead of dot
            "NexusStarted",    # PascalCase
            "x",               # single token, no dot
            "",                # empty
            ".foo",            # leading dot
            "foo.",            # trailing dot
            "a..b",            # empty middle segment
            "1abc.xyz",        # leading digit in segment
            "db.C",            # uppercase in second segment
        ],
    )
    def test_invalid(self, name: str) -> None:
        assert not is_valid_event_name(name)


class TestSharedFields:
    def test_has_the_key_names(self) -> None:
        expected = {
            "trace_id", "backend", "model", "task_type",
            "tokens_in", "tokens_out", "cost_usd", "latency_ms",
            "id", "name", "status", "error",
        }
        assert expected.issubset(SHARED_FIELDS)


class TestLinter:
    def test_walks_source_tree_and_finds_nothing_broken(self) -> None:
        """The Nexus source tree must always pass its own linter."""
        source_root = Path(__file__).resolve().parent.parent.parent / "src" / "nexus"
        findings = list(lint_log_events(source_root))
        assert findings == [], (
            "log-event naming violations present:\n"
            + "\n".join(f"  {f.file}:{f.line}  {f.event!r}  ({f.reason})" for f in findings)
        )

    def test_finds_violations_in_bad_source(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.py"
        bad.write_text(
            'import structlog\n'
            '_log = structlog.get_logger()\n'
            '_log.info("badName")  # missing dot + camelCase\n'
            '_log.warning("db_connected")  # underscore separator\n'
            '_log.info("db.connected")  # good — should be skipped\n',
            encoding="utf-8",
        )
        findings = list(lint_log_events(tmp_path))
        events = {f.event for f in findings}
        assert "badName" in events
        assert "db_connected" in events
        assert "db.connected" not in events

    def test_finding_carries_file_and_line(self, tmp_path: Path) -> None:
        bad = tmp_path / "one_bad.py"
        bad.write_text('_log.info("bogus")\n', encoding="utf-8")
        findings = list(lint_log_events(tmp_path))
        assert len(findings) == 1
        finding: LintFinding = findings[0]
        assert finding.event == "bogus"
        assert finding.line == 1
        assert finding.file.endswith("one_bad.py")
