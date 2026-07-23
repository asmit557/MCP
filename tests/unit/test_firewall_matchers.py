"""Firewall matchers — hostname parsing + domain glob (M5 firewall)."""

from __future__ import annotations

import pytest

from nexus.firewall.service import _domain_matches, _hostname, _scope_matches


class TestHostname:
    @pytest.mark.parametrize(
        "url,expected",
        [
            ("https://foo.example.com/path?x=1", "foo.example.com"),
            ("http://EXAMPLE.COM", "example.com"),
            ("https://user:pass@host.example.com/", "host.example.com"),
            # Python's urlparse strips the brackets around IPv6 hosts.
            ("https://[::1]:8080/", "::1"),
        ],
    )
    def test_extracts_lowercase_host(self, url: str, expected: str) -> None:
        assert _hostname(url) == expected

    @pytest.mark.parametrize("bad", ["not a url", "", "://foo"])
    def test_bad_input_returns_empty(self, bad: str) -> None:
        assert _hostname(bad) == ""


class TestDomainMatches:
    def test_exact_match(self) -> None:
        assert _domain_matches("example.com", "example.com")
        assert not _domain_matches("evil.example.com", "example.com")

    def test_wildcard_suffix_covers_root_and_subdomains(self) -> None:
        assert _domain_matches("example.com", "*.example.com")
        assert _domain_matches("sub.example.com", "*.example.com")
        assert _domain_matches("a.b.example.com", "*.example.com")

    def test_wildcard_suffix_does_not_leak(self) -> None:
        assert not _domain_matches("otherexample.com", "*.example.com")
        assert not _domain_matches("example.co", "*.example.com")

    def test_fnmatch_glob(self) -> None:
        assert _domain_matches("test.example.org", "test.*")
        assert _domain_matches("api-v2.example.com", "api-*.example.com")

    def test_empty_host_or_pattern(self) -> None:
        assert not _domain_matches("", "example.com")
        assert not _domain_matches("example.com", "")


class TestScopeMatches:
    def test_star_matches_anything(self) -> None:
        assert _scope_matches("*", "openai")
        assert _scope_matches("*", "web-fetch")

    def test_exact_match(self) -> None:
        assert _scope_matches("openai", "openai")
        assert not _scope_matches("openai", "groq")

    def test_case_insensitive(self) -> None:
        assert _scope_matches("OPENAI", "openai")
