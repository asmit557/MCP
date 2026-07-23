"""FirewallService — rules, evaluation, rate limits (M5)."""

from __future__ import annotations

from typing import Any

import pytest

from nexus.firewall import CheckKind, FirewallError, FirewallService, RuleAction, RuleKind


@pytest.fixture
async def service(traces_db: Any) -> FirewallService:
    return FirewallService(traces_db)


class TestRuleCRUD:
    async def test_add_and_list(self, service: FirewallService) -> None:
        await service.add_rule(
            name="block-evil",
            kind="domain",
            action="deny",
            pattern="*.evil.example",
            priority=10,
        )
        rules = await service.list_rules()
        assert [r.name for r in rules] == ["block-evil"]

    async def test_duplicate_name_rejected(self, service: FirewallService) -> None:
        await service.add_rule(
            name="dup", kind="domain", action="deny", pattern="a.b"
        )
        with pytest.raises(FirewallError, match="already exists"):
            await service.add_rule(
                name="dup", kind="domain", action="deny", pattern="c.d"
            )

    async def test_invalid_regex_rejected(self, service: FirewallService) -> None:
        with pytest.raises(FirewallError, match="regex"):
            await service.add_rule(
                name="bad-re", kind="content", action="deny", pattern="((("
            )

    async def test_rate_limit_requires_window_and_max_count(
        self, service: FirewallService
    ) -> None:
        with pytest.raises(FirewallError, match="window_s"):
            await service.add_rule(
                name="bad-rate", kind="rate_limit", action="deny", pattern="x"
            )

    async def test_toggle_enable_disable(self, service: FirewallService) -> None:
        await service.add_rule(
            name="tg", kind="domain", action="deny", pattern="a.example"
        )
        await service.set_enabled("tg", False)
        rules = await service.list_rules(enabled_only=True)
        assert not rules

    async def test_delete_idempotent(self, service: FirewallService) -> None:
        await service.add_rule(
            name="rm", kind="domain", action="deny", pattern="a.example"
        )
        assert await service.delete_rule("rm") is True
        assert await service.delete_rule("rm") is False


class TestCheckURL:
    async def test_deny_wins_when_it_matches(self, service: FirewallService) -> None:
        await service.add_rule(
            name="block", kind="domain", action="deny",
            pattern="*.evil.example", priority=10,
        )
        d = await service.check_url("https://sub.evil.example/x")
        assert d.allowed is False
        assert d.matched_rule == "block"

    async def test_default_allow_with_no_matching_rule(
        self, service: FirewallService
    ) -> None:
        d = await service.check_url("https://neutral.example/y")
        assert d.allowed is True
        assert d.matched_rule is None

    async def test_earlier_priority_wins(self, service: FirewallService) -> None:
        # Lower priority evaluates first — the allow rule at priority 10
        # should beat the deny rule at priority 50.
        await service.add_rule(
            name="allow", kind="domain", action="allow",
            pattern="good.example", priority=10,
        )
        await service.add_rule(
            name="deny", kind="domain", action="deny",
            pattern="good.example", priority=50,
        )
        d = await service.check_url("https://good.example/x")
        assert d.allowed is True
        assert d.matched_rule == "allow"


class TestCheckBackend:
    async def test_deny_backend(self, service: FirewallService) -> None:
        await service.add_rule(
            name="no-openai", kind="backend", action="deny", pattern="openai"
        )
        d = await service.check_backend("openai", model="gpt-4o")
        assert d.allowed is False
        assert d.matched_rule == "no-openai"


class TestCheckContent:
    async def test_regex_block(self, service: FirewallService) -> None:
        await service.add_rule(
            name="internal-marker", kind="content", action="deny",
            pattern=r"INTERNAL_ONLY",
        )
        d = await service.check_content("This is INTERNAL_ONLY, do not share.")
        assert d.allowed is False


class TestRateLimit:
    async def test_trips_after_threshold(self, service: FirewallService) -> None:
        await service.add_rule(
            name="rate-openai", kind="rate_limit", action="deny",
            pattern="openai", window_s=60, max_count=2,
        )
        d1 = await service.check_backend("openai")
        d2 = await service.check_backend("openai")
        d3 = await service.check_backend("openai")
        assert d1.allowed and d2.allowed
        assert d3.allowed is False
        assert d3.matched_rule == "rate-openai"


class TestLogAction:
    async def test_log_only_does_not_change_verdict(
        self, service: FirewallService
    ) -> None:
        await service.add_rule(
            name="audit", kind="domain", action="log",
            pattern="*.example.net", priority=5,
        )
        d = await service.check_url("https://audit.example.net/x")
        # No deny rule — default allow after log audit.
        assert d.allowed is True
        events = await service.list_events(action="logged")
        assert events and events[0].matched_rule == "audit"


class TestStats:
    async def test_stats_reflect_rules_and_events(
        self, service: FirewallService
    ) -> None:
        await service.add_rule(
            name="s1", kind="domain", action="deny", pattern="a.example"
        )
        await service.check_url("https://a.example/x")
        stats = await service.stats()
        assert stats["rules_total"] == 1
        assert stats["rules_enabled"] == 1
        assert stats["events_by_action"].get("blocked", 0) >= 1
