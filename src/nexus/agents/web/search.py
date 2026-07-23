"""Search backends for the web research agent.

Three implementations ship:

* :class:`DuckDuckGoBackend` — scrapes the ``html.duckduckgo.com`` HTML
  results page.  No API key required.  Rate-limited by DDG; suitable
  for occasional queries, not high-volume production use.
* :class:`ConfigurableSearchBackend` — returns a caller-supplied list of
  :class:`SearchResult`.  Used in tests and by users who want to feed a
  known URL list into the research pipeline.
* :class:`NoopBackend` — returns nothing.  Used when the agent should
  skip search (offline, air-gapped, or a synthesis-only mode).

The :class:`SearchBackend` protocol is intentionally tiny so a Brave /
Serp / Kagi backend can drop in with minimal glue.
"""

from __future__ import annotations

import asyncio
import re
import urllib.parse
from dataclasses import dataclass
from typing import Protocol


class SearchError(Exception):
    """Raised on backend-level search failures."""


@dataclass(frozen=True, slots=True)
class SearchResult:
    """One search hit."""

    url: str
    title: str
    snippet: str = ""
    rank: int = 0
    """0-based position in the search response."""


class SearchBackend(Protocol):
    """The interface :class:`ResearchAgent` requires."""

    name: str

    async def search(self, query: str, *, k: int = 5) -> list[SearchResult]: ...


# ---------------------------------------------------------------------------
# DuckDuckGo (HTML scrape, no API key)
# ---------------------------------------------------------------------------


_DDG_ENDPOINT = "https://html.duckduckgo.com/html/"
_DDG_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; NexusMCP/0.1; +https://github.com/"
        "asmitv/nexus-mcp)"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

# Loose HTML-anchor extractor for the DDG results list.  DDG's HTML
# endpoint is stable-ish but does move markup around; this regex targets
# the ``<a class="result__a">`` links which have been stable for years.
# We fall back to a broader ``href=`` sweep when the class is missing.
_RESULT_ANCHOR = re.compile(
    r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
    re.DOTALL | re.IGNORECASE,
)
_RESULT_SNIPPET = re.compile(
    r'<a[^>]+class="result__snippet"[^>]*>(.*?)</a>',
    re.DOTALL | re.IGNORECASE,
)
_TAG_RE = re.compile(r"<[^>]+>")


class DuckDuckGoBackend:
    """Scrapes DuckDuckGo's HTML endpoint (no API key, ratelimited)."""

    name = "duckduckgo"

    def __init__(self, *, timeout_s: float = 8.0) -> None:
        self._timeout = timeout_s

    async def search(self, query: str, *, k: int = 5) -> list[SearchResult]:
        if not query.strip():
            return []
        params = urllib.parse.urlencode({"q": query, "kl": "us-en"})
        # Blocking HTTP GET pushed onto a worker thread — keeps the event
        # loop responsive.
        try:
            html = await asyncio.to_thread(self._fetch, f"{_DDG_ENDPOINT}?{params}")
        except Exception as exc:  # noqa: BLE001
            raise SearchError(f"DDG search failed: {exc}") from exc
        return list(_parse_ddg(html, limit=k))

    def _fetch(self, url: str) -> str:
        import urllib.request as _u

        req = _u.Request(url, headers=_DDG_HEADERS)
        with _u.urlopen(req, timeout=self._timeout) as resp:
            body = resp.read(1_000_000)  # 1 MB cap
        # DDG serves UTF-8 by default; be defensive about the charset.
        charset = resp.headers.get_content_charset() or "utf-8"
        return body.decode(charset, errors="replace")


def _parse_ddg(html: str, *, limit: int) -> list[SearchResult]:
    """Extract ``result__a`` anchors from a DDG HTML response.

    DDG wraps outbound URLs in a redirect (``/l/?uddg=...&rut=...``).
    We unwrap the ``uddg`` param to the real URL.  Falls through
    gracefully if the wrapping changes.
    """
    anchors = _RESULT_ANCHOR.findall(html)
    snippets = _RESULT_SNIPPET.findall(html)
    out: list[SearchResult] = []
    for i, (href, title_html) in enumerate(anchors[:limit]):
        url = _unwrap_ddg_href(href)
        title = _TAG_RE.sub("", title_html).strip()
        snippet_html = snippets[i] if i < len(snippets) else ""
        snippet = _TAG_RE.sub("", snippet_html).strip()
        if not url or not title:
            continue
        out.append(SearchResult(url=url, title=title, snippet=snippet, rank=i))
    return out


def _unwrap_ddg_href(href: str) -> str:
    """DDG wraps external URLs in ``/l/?uddg=<encoded>&rut=…``."""
    if href.startswith("//"):
        href = "https:" + href
    if "/l/?uddg=" in href or href.startswith("/l/?uddg="):
        parsed = urllib.parse.urlparse(
            href if href.startswith("http") else f"https://duckduckgo.com{href}"
        )
        params = urllib.parse.parse_qs(parsed.query)
        target = params.get("uddg", [""])[0]
        if target:
            return urllib.parse.unquote(target)
    return href


# ---------------------------------------------------------------------------
# No-op + configurable (tests, offline)
# ---------------------------------------------------------------------------


class NoopBackend:
    """Returns no results — used to disable search entirely."""

    name = "noop"

    async def search(self, query: str, *, k: int = 5) -> list[SearchResult]:
        return []


class ConfigurableSearchBackend:
    """Returns a caller-supplied result list; ideal for unit tests.

    ``results`` is either a flat list of :class:`SearchResult` (returned
    for every query) or a callable ``(query) -> list[SearchResult]`` if
    the caller wants per-query behaviour.
    """

    name = "configurable"

    def __init__(
        self,
        results: list[SearchResult] | "callable[[str], list[SearchResult]]",
    ) -> None:
        self._results = results

    async def search(self, query: str, *, k: int = 5) -> list[SearchResult]:
        if callable(self._results):
            data = self._results(query)  # type: ignore[misc]
        else:
            data = list(self._results)
        return list(data)[:k]
