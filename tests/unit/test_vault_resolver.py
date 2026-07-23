"""Unit tests for the ``{{vault.NAME}}`` template resolver."""

from __future__ import annotations

import pytest

from nexus.vault import VaultError
from nexus.vault.resolver import (
    has_placeholder,
    resolve_any,
    resolve_text,
)


async def _lookup(mapping: dict[str, str]):
    async def _f(name: str) -> str | None:
        return mapping.get(name)
    return _f


class TestHasPlaceholder:
    def test_detects_placeholder(self) -> None:
        assert has_placeholder("Bearer {{vault.OPENAI_API_KEY}}") is True

    def test_no_placeholder(self) -> None:
        assert has_placeholder("plain text") is False

    def test_non_string_returns_false(self) -> None:
        assert has_placeholder(None) is False  # type: ignore[arg-type]
        assert has_placeholder(123) is False  # type: ignore[arg-type]


class TestResolveText:
    async def test_substitutes_known_secret(self) -> None:
        lookup = await _lookup({"OPENAI_API_KEY": "sk-real-key-value"})
        out = await resolve_text("Bearer {{vault.OPENAI_API_KEY}}", lookup)
        assert out == "Bearer sk-real-key-value"

    async def test_multiple_placeholders(self) -> None:
        lookup = await _lookup(
            {"USER": "alice", "TOKEN": "xyz"}
        )
        out = await resolve_text(
            "user={{vault.USER}} token={{vault.TOKEN}}", lookup
        )
        assert out == "user=alice token=xyz"

    async def test_same_name_twice(self) -> None:
        lookup = await _lookup({"K": "v"})
        out = await resolve_text("{{vault.K}}-{{vault.K}}", lookup)
        assert out == "v-v"

    async def test_no_placeholder_returns_input(self) -> None:
        lookup = await _lookup({})
        assert (await resolve_text("plain text", lookup)) == "plain text"

    async def test_unknown_name_raises(self) -> None:
        lookup = await _lookup({"OTHER": "x"})
        with pytest.raises(VaultError, match="MISSING"):
            await resolve_text("Bearer {{vault.MISSING}}", lookup)

    async def test_empty_string_short_circuits(self) -> None:
        lookup = await _lookup({})
        assert (await resolve_text("", lookup)) == ""

    async def test_whitespace_around_name(self) -> None:
        # Some templating dialects allow spaces around the identifier.
        lookup = await _lookup({"NAME": "val"})
        out = await resolve_text("{{ vault.NAME }}", lookup)
        assert out == "val"


class TestResolveAny:
    async def test_dict_recursion(self) -> None:
        lookup = await _lookup({"K": "v"})
        payload = {
            "headers": {"Authorization": "Bearer {{vault.K}}"},
            "count": 1,
            "list": ["{{vault.K}}", "plain"],
        }
        out = await resolve_any(payload, lookup)
        assert out["headers"]["Authorization"] == "Bearer v"
        assert out["count"] == 1
        assert out["list"] == ["v", "plain"]

    async def test_leaves_none_and_numbers(self) -> None:
        lookup = await _lookup({})
        assert await resolve_any(None, lookup) is None
        assert await resolve_any(42, lookup) == 42
        assert await resolve_any(True, lookup) is True
