"""HTTP page fetcher.

Purposefully minimal: stdlib ``urllib`` GET with a wall-clock timeout, a
size cap, and a UA string.  No cookies, no redirects to non-HTTP
schemes, no JavaScript rendering — this is a research helper, not a
browser.

Robots.txt is *not* consulted by default.  Users who need it can set
``respect_robots=True``; the fetcher then GETs ``<host>/robots.txt``
once per host, caches the disallow list, and skips fetches that would
violate it.
"""

from __future__ import annotations

import asyncio
import urllib.parse
import urllib.request
from dataclasses import dataclass


class FetchError(Exception):
    """Raised when the fetch itself fails — timeout, non-2xx, size cap."""


@dataclass(frozen=True, slots=True)
class FetchedPage:
    url: str
    final_url: str
    status: int
    content_type: str
    html: str
    truncated: bool


_DEFAULT_UA = (
    "Mozilla/5.0 (compatible; NexusMCP/0.1; +https://github.com/asmitv/nexus-mcp)"
)


class PageFetcher:
    """Fetches pages with per-host robots caching and a shared UA."""

    def __init__(
        self,
        *,
        timeout_s: float = 10.0,
        max_bytes: int = 2 * 1024 * 1024,
        user_agent: str = _DEFAULT_UA,
        respect_robots: bool = False,
    ) -> None:
        self._timeout = timeout_s
        self._max_bytes = max_bytes
        self._ua = user_agent
        self._respect_robots = respect_robots
        self._robots_cache: dict[str, list[str]] = {}

    async def fetch(self, url: str) -> FetchedPage:
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme not in ("http", "https"):
            raise FetchError(f"unsupported scheme in {url!r}")

        if self._respect_robots and self._blocked_by_robots(parsed):
            raise FetchError(f"blocked by robots.txt: {url}")

        return await asyncio.to_thread(self._do_fetch, url)

    def _do_fetch(self, url: str) -> FetchedPage:
        headers = {
            "User-Agent": self._ua,
            "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.5",
            "Accept-Language": "en-US,en;q=0.9",
        }
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                content_type = resp.headers.get_content_type() or ""
                # Reject non-HTML early to save bandwidth + CPU.
                if content_type and "text" not in content_type and "xml" not in content_type:
                    raise FetchError(
                        f"non-text content-type {content_type!r} at {url}"
                    )
                truncated = False
                body = resp.read(self._max_bytes + 1)
                if len(body) > self._max_bytes:
                    body = body[: self._max_bytes]
                    truncated = True
                charset = resp.headers.get_content_charset() or "utf-8"
                html = body.decode(charset, errors="replace")
                return FetchedPage(
                    url=url,
                    final_url=resp.geturl(),
                    status=int(resp.status),
                    content_type=content_type,
                    html=html,
                    truncated=truncated,
                )
        except FetchError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise FetchError(f"fetch failed for {url}: {exc}") from exc

    # ------------------------------------------------------------------
    # robots.txt (opt-in)
    # ------------------------------------------------------------------

    def _blocked_by_robots(self, parsed: urllib.parse.ParseResult) -> bool:
        host = f"{parsed.scheme}://{parsed.netloc}"
        disallows = self._robots_cache.get(host)
        if disallows is None:
            disallows = self._load_robots(host)
            self._robots_cache[host] = disallows
        path = parsed.path or "/"
        return any(path.startswith(d) for d in disallows if d)

    def _load_robots(self, host: str) -> list[str]:
        try:
            req = urllib.request.Request(
                f"{host}/robots.txt", headers={"User-Agent": self._ua}
            )
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                text = resp.read(200_000).decode("utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            return []
        return _parse_robots(text, agent=self._ua)


def _parse_robots(text: str, *, agent: str) -> list[str]:
    """Return the ``Disallow`` paths that apply to ``agent``.

    Very small subset of the robots.txt grammar — enough to honour the
    ``*`` block and any exact match on our UA.  Not standards-compliant.
    """
    ua_lower = agent.lower()
    active = False
    disallows: list[str] = []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, _, value = line.partition(":")
        key = key.strip().lower()
        value = value.strip()
        if key == "user-agent":
            active = value == "*" or value.lower() in ua_lower
        elif key == "disallow" and active:
            if value:
                disallows.append(value)
    return disallows
