"""Secret-redaction processor (M6 logging polish)."""

from __future__ import annotations

import pytest

from nexus.observability.redaction import (
    REDACTED,
    redact_processor,
    redact_value,
    secret_key_substrings,
)


class TestKeyBasedRedaction:
    @pytest.mark.parametrize(
        "key",
        [
            "api_key", "apikey", "password", "secret", "authorization",
            "access_token", "bearer_token", "private_key", "client_secret",
            "REFRESH_TOKEN",  # case-insensitive match
        ],
    )
    def test_secret_key_masked(self, key: str) -> None:
        result = redact_processor(None, "info", {key: "value"})
        assert result[key] == REDACTED

    @pytest.mark.parametrize(
        "key",
        [
            "tokens_in", "tokens_out", "max_tokens", "tokens_processed",
            "token_count", "token_id", "key", "keys", "token_kind",
        ],
    )
    def test_allowlist_preserved(self, key: str) -> None:
        result = redact_processor(None, "info", {key: 42})
        assert result[key] == 42

    def test_neutral_keys_untouched(self) -> None:
        result = redact_processor(None, "info", {"model": "gpt-4o", "backend": "openai"})
        assert result["model"] == "gpt-4o"
        assert result["backend"] == "openai"


class TestValueBasedRedaction:
    @pytest.mark.parametrize(
        "text",
        [
            "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.body.sig",
            "Auth is Bearer abcdefghij1234567890abcdef",
            "OpenAI key: sk-abcdef1234567890abcdefgh",
            "Anthropic key: sk-ant-abcdefghijklmnopqrstuvwxyz",
            "AWS access: AKIAIOSFODNN7EXAMPLE",
            "sha1 sig: aabbccddeeff11223344556677889900aabbccdd",
        ],
    )
    def test_secret_shape_masked_in_value(self, text: str) -> None:
        assert REDACTED in redact_value(text)

    def test_bearer_prefix_preserved(self) -> None:
        redacted = redact_value("please use Bearer eyJhbGciOiJIUzI1NiJ9.body.sig")
        assert "Bearer" in redacted
        assert REDACTED in redacted

    def test_plain_text_untouched(self) -> None:
        text = "the model is gpt-4o and cost is 0.001"
        assert redact_value(text) == text


class TestNestedRedaction:
    def test_nested_dict(self) -> None:
        payload = {"user": {"api_key": "sk-abc"}, "tokens_in": 10}
        result = redact_processor(None, "info", payload)
        assert result["user"]["api_key"] == REDACTED
        assert result["tokens_in"] == 10

    def test_list_of_dicts(self) -> None:
        payload = {"headers": [{"Authorization": "Bearer abc123def456ghi789"}]}
        result = redact_processor(None, "info", payload)
        assert REDACTED in result["headers"][0]["Authorization"]

    def test_idempotent(self) -> None:
        once = redact_processor(None, "info", {"api_key": "sk-abc"})
        twice = redact_processor(None, "info", once)
        assert once == twice


class TestFailOpen:
    def test_exception_returns_unmodified(self) -> None:
        class Bad:
            def __contains__(self, item: object) -> bool:
                raise RuntimeError("boom")

        # Handing the processor an object it can't safely walk should not
        # raise — the record must come back intact.
        result = redact_processor(None, "info", {"weird": Bad()})
        assert "weird" in result


class TestExports:
    def test_secret_substrings_iterable(self) -> None:
        subs = list(secret_key_substrings())
        assert "api_key" in subs
        assert "authorization" in subs
