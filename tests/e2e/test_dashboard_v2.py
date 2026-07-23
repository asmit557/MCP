"""Dashboard v2 — /subsystems overview + 4 detail pages."""

from __future__ import annotations

from typing import Any

import pytest


@pytest.fixture
def client(nexus_app: Any):
    """A TestClient over the built dashboard app."""
    from nexus.dashboard.app import create_dashboard_app
    from starlette.testclient import TestClient

    dash = create_dashboard_app(nexus_app)
    return TestClient(dash)


class TestSubsystemsIndex:
    def test_renders(self, client: Any) -> None:
        r = client.get("/subsystems")
        assert r.status_code == 200
        assert "Subsystems" in r.text

    def test_lists_every_subsystem_by_name(self, client: Any) -> None:
        r = client.get("/subsystems")
        body = r.text
        # Every card name should appear at least once.
        for name in (
            "Memory", "Sessions", "RAG", "SQL agent", "Sandbox",
            "Delegate", "Scheduler", "Web research",
            "Vision", "Transcription", "OCR", "Image gen",
            "Knowledge graph",
            "Personas", "Firewall",
        ):
            assert name in body, f"{name!r} missing from subsystems page"

    def test_categorised_headings(self, client: Any) -> None:
        r = client.get("/subsystems")
        # Category section headers.
        for cat in ("M3", "M4", "M5"):
            assert f">{cat}<" in r.text or f"<h2>{cat}</h2>" in r.text

    def test_shows_wire_count(self, client: Any) -> None:
        r = client.get("/subsystems")
        # 15 core + 7 personal (Workspaces, Inbox, Chat recall, Vault,
        # Reminders, Cost ledger, MCP bridges).
        assert "of 22 subsystems wired" in r.text

    def test_links_to_ops_endpoints(self, client: Any) -> None:
        r = client.get("/subsystems")
        for path in ("/healthz", "/readyz", "/metrics"):
            assert path in r.text


class TestRAGDetail:
    def test_renders_empty_state(self, client: Any) -> None:
        r = client.get("/subsystems/rag")
        assert r.status_code == 200
        assert "RAG" in r.text
        # No collections yet → empty-state hint present.
        assert "No RAG collections yet" in r.text

    async def test_shows_created_collection(
        self, nexus_app: Any, client: Any
    ) -> None:
        await nexus_app.rag.create_collection("papers")
        r = client.get("/subsystems/rag")
        assert r.status_code == 200
        assert "papers" in r.text


class TestFirewallDetail:
    def test_renders_empty_state(self, client: Any) -> None:
        r = client.get("/subsystems/firewall")
        assert r.status_code == 200
        assert "Firewall" in r.text
        assert "No firewall rules yet" in r.text

    async def test_shows_added_rule_and_event(
        self, nexus_app: Any, client: Any
    ) -> None:
        await nexus_app.firewall.add_rule(
            name="test-block",
            kind="domain",
            action="deny",
            pattern="*.example.com",
            priority=10,
        )
        # Trip the rule so there's an event to render.
        await nexus_app.firewall.check_url("https://sub.example.com/x")
        r = client.get("/subsystems/firewall")
        assert r.status_code == 200
        assert "test-block" in r.text
        assert "sub.example.com" in r.text


class TestPersonasDetail:
    def test_lists_seeded_personas(self, client: Any) -> None:
        r = client.get("/subsystems/personas")
        assert r.status_code == 200
        # Two seeded built-ins after the M6 trim.
        for name in ("code-reviewer", "socratic-teacher"):
            assert name in r.text


class TestKGDetail:
    def test_renders_empty_stats(self, client: Any) -> None:
        r = client.get("/subsystems/kg")
        assert r.status_code == 200
        assert "Knowledge graph" in r.text
        assert "No entities yet" in r.text

    async def test_shows_added_entity(
        self, nexus_app: Any, client: Any
    ) -> None:
        await nexus_app.kg.add_entity(
            name="Alice",
            kind="person",
            description="A test entity.",
        )
        r = client.get("/subsystems/kg")
        assert r.status_code == 200
        assert "Alice" in r.text
        # "kinds" histogram shows person=1
        assert "person" in r.text


class TestNavBar:
    def test_subsystems_link_present_in_base(self, client: Any) -> None:
        r = client.get("/")
        assert r.status_code == 200
        # Nav updated to include /subsystems.
        assert '/subsystems' in r.text
