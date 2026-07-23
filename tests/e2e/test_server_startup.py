"""E2E: full NexusApp startup + health endpoints + tool inventory."""

from __future__ import annotations

from typing import Any

import pytest


class TestStartup:
    async def test_startup_and_shutdown_clean(self, nexus_app: Any) -> None:
        # ``nexus_app`` fixture handles both — reaching here means startup
        # completed and shutdown will fire after the test.
        assert nexus_app._started is True
        assert nexus_app.traces_db is not None
        assert nexus_app.registry is not None
        assert nexus_app.pipeline is not None

    async def test_all_m3_m5_subsystems_wired(self, nexus_app: Any) -> None:
        # Every subsystem attribute should be populated after startup.
        for name in (
            "memory", "sessions", "compressor",       # M3
            "rag", "sql", "sandbox",                  # M3
            "delegate", "scheduler",                  # M3
            "research", "vision", "transcription",    # M4
            "ocr", "imagegen", "kg",                  # M4
            "personas",                               # M5
            "firewall",                               # M5
        ):
            assert getattr(nexus_app, name) is not None, f"{name} not wired"

    async def test_persona_library_seeded(self, nexus_app: Any) -> None:
        listed = await nexus_app.personas.list()
        # Two built-ins always present after the M6 trim.
        assert len(listed) >= 2


class TestToolInventory:
    def test_expected_tool_count(self, nexus_app_uninitialized: Any) -> None:
        tools = nexus_app_uninitialized.mcp._tool_manager._tools
        # Floor after the M6 trim.  Bump when new tools land.
        assert len(tools) >= 80

    def test_every_tool_has_a_docstring(self, nexus_app_uninitialized: Any) -> None:
        tools = nexus_app_uninitialized.mcp._tool_manager._tools
        undocumented = [
            name for name, obj in tools.items()
            if not (getattr(obj, "description", None) or "").strip()
        ]
        assert not undocumented, (
            f"tools without docstring: {undocumented[:10]}"
        )

    @pytest.mark.parametrize(
        "expected_tool",
        [
            "ping", "nexus_status", "list_backends",
            "route_task", "cache_stats",
            "rag_query", "sql_ask", "sandbox_execute",
            "memory_search", "session_send",
            "firewall_add_rule", "persona_create",
            "kg_add_triple",
        ],
    )
    def test_key_tools_present(
        self, nexus_app_uninitialized: Any, expected_tool: str
    ) -> None:
        tools = nexus_app_uninitialized.mcp._tool_manager._tools
        assert expected_tool in tools


class TestHealthEndpoints:
    def test_healthz_ok(self, nexus_app_uninitialized: Any) -> None:
        # We test against an uninitialized app to prove ``/healthz`` doesn't
        # require startup — that's the whole point of a liveness probe.
        from nexus.dashboard.app import create_dashboard_app
        from starlette.testclient import TestClient

        dash = create_dashboard_app(nexus_app_uninitialized)
        client = TestClient(dash)
        r = client.get("/healthz")
        assert r.status_code == 200
        assert r.json() == {"status": "ok"}

    def test_readyz_503_before_startup(self, nexus_app_uninitialized: Any) -> None:
        from nexus.dashboard.app import create_dashboard_app
        from starlette.testclient import TestClient

        dash = create_dashboard_app(nexus_app_uninitialized)
        client = TestClient(dash)
        r = client.get("/readyz")
        assert r.status_code == 503
        payload = r.json()
        assert payload["ready"] is False
        # started=False + traces_db=None + registry=None + pipeline=None
        assert not any(payload["checks"].values())

    async def test_readyz_200_after_startup(self, nexus_app: Any) -> None:
        from nexus.dashboard.app import create_dashboard_app
        from starlette.testclient import TestClient

        dash = create_dashboard_app(nexus_app)
        client = TestClient(dash)
        r = client.get("/readyz")
        assert r.status_code == 200
        assert r.json()["ready"] is True

    async def test_metrics_exposition_shape(self, nexus_app: Any) -> None:
        from nexus.dashboard.app import create_dashboard_app
        from starlette.testclient import TestClient

        dash = create_dashboard_app(nexus_app)
        client = TestClient(dash)
        r = client.get("/metrics")
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/plain")
        body = r.text
        # Every declared metric must have HELP + TYPE headers.
        for metric in (
            "nexus_info", "nexus_ready", "nexus_traces_total",
            "nexus_tokens_in_total", "nexus_cost_usd_total",
            "nexus_personas_total", "nexus_firewall_rules",
        ):
            assert f"# HELP {metric} " in body
            assert f"# TYPE {metric} " in body
        # nexus_ready should be 1 after startup.
        assert any(
            line.strip() in ("nexus_ready 1", "nexus_ready 1.0")
            for line in body.splitlines()
        )
