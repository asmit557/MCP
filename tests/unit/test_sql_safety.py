"""SQL safety layer (M3 SQL agent)."""

from __future__ import annotations

import pytest

from nexus.agents.sql.safety import SQLSafetyError, ensure_read_only


class TestAccepts:
    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT * FROM foo",
            "select id, name from users where id=1",
            "WITH x AS (SELECT 1) SELECT * FROM x",
            "-- comment\nSELECT 1",
            "SELECT * FROM foo;",  # single trailing semi
            "SELECT 'DELETE FROM y' AS msg",  # keyword inside string
        ],
    )
    def test_valid_statements_pass(self, sql: str) -> None:
        # Should not raise; returns cleaned SQL.
        result = ensure_read_only(sql)
        assert result

    def test_returns_stripped_form(self) -> None:
        got = ensure_read_only("  SELECT 1;  ")
        assert got == "SELECT 1"


class TestRejects:
    @pytest.mark.parametrize(
        "sql,snippet",
        [
            ("DELETE FROM users", "delete"),
            ("DROP TABLE foo", "drop"),
            ("INSERT INTO foo VALUES (1)", "insert"),
            ("UPDATE foo SET x=1", "update"),
            ("PRAGMA table_list", "pragma"),
            ("ATTACH DATABASE 'x.db' AS y", "attach"),
            ("SELECT 1; DELETE FROM users", "multiple statements"),
            ("", "empty"),
            ("-- only a comment", "only comments"),
            ("SELECT foo; SELECT bar", "multiple statements"),
        ],
    )
    def test_dangerous_or_malformed_raises(self, sql: str, snippet: str) -> None:
        with pytest.raises(SQLSafetyError) as excinfo:
            ensure_read_only(sql)
        assert snippet in str(excinfo.value).lower()

    def test_stacked_write_after_select_rejected(self) -> None:
        with pytest.raises(SQLSafetyError):
            ensure_read_only("SELECT 1; DROP TABLE foo")
