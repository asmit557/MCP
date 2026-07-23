"""Docs generator param table + config walker (M6 docs)."""

from __future__ import annotations

from pathlib import Path

from nexus.docs import (
    _fmt_default,
    _param_type,
    _render_param_table,
    collect_config_docs,
    collect_event_catalog,
)


class TestParamType:
    def test_scalar_type(self) -> None:
        assert _param_type({"type": "string"}) == "string"

    def test_array_type(self) -> None:
        assert _param_type({"type": "array", "items": {"type": "string"}}) == "array[string]"

    def test_any_of(self) -> None:
        assert "string" in _param_type({"anyOf": [{"type": "string"}, {"type": "null"}]})

    def test_ref(self) -> None:
        assert _param_type({"$ref": "#/defs/Something"}) == "Something"

    def test_missing_type_falls_back(self) -> None:
        assert _param_type({}) == "any"


class TestFmtDefault:
    def test_string(self) -> None:
        assert _fmt_default("hi") == "`'hi'`"

    def test_bool(self) -> None:
        assert _fmt_default(True) == "`true`"
        assert _fmt_default(False) == "`false`"

    def test_int(self) -> None:
        assert _fmt_default(42) == "`42`"


class TestRenderParamTable:
    def test_empty_schema(self) -> None:
        assert "No parameters" in _render_param_table({"properties": {}})

    def test_populated_schema(self) -> None:
        schema = {
            "properties": {
                "name": {"type": "string", "description": "The name."},
                "count": {"type": "integer", "default": 5},
            },
            "required": ["name"],
        }
        table = _render_param_table(schema)
        assert "`name`" in table
        assert "`count`" in table
        assert "| yes |" in table  # required=yes for name


class TestConfigWalker:
    def test_collects_expected_fields(self) -> None:
        fields = collect_config_docs()
        paths = {f.path for f in fields}
        for expected in (
            "server.data_dir",
            "backends.openai.enabled",
            "router.mode",
            "cache.exact.enabled",
        ):
            assert expected in paths, f"missing config field {expected!r}"

    def test_every_field_has_type_and_default(self) -> None:
        fields = collect_config_docs()
        assert len(fields) > 100
        for f in fields:
            assert f.type_hint  # never empty
            assert f.default    # never empty (uses "(required)" placeholder)


class TestEventCatalog:
    def test_scans_source_and_finds_known_events(self) -> None:
        root = Path(__file__).resolve().parent.parent.parent / "src" / "nexus"
        events = collect_event_catalog(root)
        names = {e.name for e in events}
        assert "db.migrated" in names
        assert "firewall.rule_added" in names
        assert "personas.created" in names

    def test_db_migrated_occurs_at_least_ten_times(self) -> None:
        root = Path(__file__).resolve().parent.parent.parent / "src" / "nexus"
        events = collect_event_catalog(root)
        db_migrated = next(e for e in events if e.name == "db.migrated")
        # v1→v2, ..., v12→v13 = 12 log lines; give slack for future migrations.
        assert db_migrated.occurrences >= 10
