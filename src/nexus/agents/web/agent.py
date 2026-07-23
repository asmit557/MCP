"""Web research orchestrator.

Given a question, the agent:

1. Asks the LLM to expand the question into up to ``max_queries`` search
   queries (JSON list; falls back to the raw question on parse error).
2. Runs each query through the configured :class:`SearchBackend`,
   dedupes URLs, keeps the top ``max_sources``.
3. Fetches each URL (concurrently, bounded by :func:`asyncio.gather`),
   extracts main text via :func:`clean_html_to_text`.
4. Feeds ``[title, url, extracted]`` blocks into a synthesis prompt that
   forces ``[N]`` citation tags matching the ordering of sources.

Partial failure is fine: a broken URL is skipped with a note; a search
error on one query doesn't fail the whole call.  A completely empty
source set raises :class:`ResearchError` before spending tokens on a
synthesis that has nothing to cite.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from decimal import Decimal
from typing import TYPE_CHECKING, Any

import structlog

from nexus.agents.web.extract import clean_html_to_text, extract_title
from nexus.agents.web.fetch import FetchError, FetchedPage, PageFetcher
from nexus.agents.web.search import (
    NoopBackend,
    SearchBackend,
    SearchError,
    SearchResult,
)

if TYPE_CHECKING:
    from nexus.router.pipeline import RouterPipeline

_log = structlog.get_logger(__name__)


class ResearchError(Exception):
    """Raised on pipeline-level failures — no sources, LLM refused, etc."""


@dataclass(frozen=True, slots=True)
class Source:
    """One fetched + extracted source cited in the final answer."""

    url: str
    title: str
    snippet: str
    text: str
    """The extracted plain-text body sent to the LLM (may be truncated)."""
    rank: int
    fetched: bool
    error: str | None = None


@dataclass(frozen=True, slots=True)
class ResearchResult:
    question: str
    queries: list[str]
    sources: list[Source]
    answer: str
    tokens_in: int
    tokens_out: int
    cost_usd: Decimal
    latency_ms: int


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_QUERY_PROMPT = (
    "You will generate concise web search queries to research a "
    "question.  Output ONLY a JSON array of strings (no prose, no "
    "fences).  Prefer 2-4 diverse queries that would surface "
    "authoritative sources.\n\n"
    "Question: {question}\n\n"
    "Queries:"
)

_SYNTHESIS_PROMPT = (
    "You are answering the user's question using ONLY the provided web "
    "sources.  Cite sources by their number in square brackets, e.g. "
    "[1] or [1][3].  If the sources don't cover it, say so.  "
    "Do not invent facts.  Be concise.\n\n"
    "Question: {question}\n\n"
    "Sources:\n{sources}\n\n"
    "Answer:"
)


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_JSON_ARRAY_RE = re.compile(r"\[.*?\]", re.DOTALL)


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


class ResearchAgent:
    """LLM-driven multi-step web research."""

    def __init__(
        self,
        pipeline: "RouterPipeline",
        *,
        search_backend: SearchBackend | None = None,
        fetcher: PageFetcher | None = None,
        max_queries: int = 3,
        max_sources: int = 5,
        max_source_chars: int = 4000,
        fetch_concurrency: int = 4,
        firewall: Any | None = None,
    ) -> None:
        self._pipeline = pipeline
        self._search = search_backend or NoopBackend()
        self._fetcher = fetcher or PageFetcher()
        self._max_queries = max_queries
        self._max_sources = max_sources
        self._max_source_chars = max_source_chars
        self._fetch_concurrency = max(1, fetch_concurrency)
        # Optional :class:`FirewallService` — when set, every outbound
        # URL passes through ``check_url`` before ``PageFetcher.fetch``.
        # Denied URLs surface as failed ``Source`` entries so the rest
        # of the research still proceeds.
        self._firewall = firewall

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def research(
        self,
        question: str,
        *,
        max_sources: int | None = None,
        include_snippets_only: bool = False,
    ) -> ResearchResult:
        """End-to-end research.

        Set ``include_snippets_only=True`` to skip page fetching and let
        synthesis run over search snippets alone — cheap + fast when
        precision doesn't matter.
        """
        if not question.strip():
            raise ResearchError("empty question")

        start = time.time()
        max_sources = max_sources or self._max_sources

        # ---- 1. Generate queries ----
        queries, query_usage = await self._generate_queries(question)
        if not queries:
            queries = [question]
        _log.info("research.queries", question=question[:120], queries=queries)

        # ---- 2. Search ----
        seen: set[str] = set()
        search_hits: list[SearchResult] = []
        for q in queries:
            try:
                results = await self._search.search(q, k=max_sources)
            except SearchError as exc:
                _log.warning("research.search_failed", query=q, error=str(exc)[:200])
                continue
            for r in results:
                if r.url in seen:
                    continue
                seen.add(r.url)
                search_hits.append(r)
                if len(search_hits) >= max_sources:
                    break
            if len(search_hits) >= max_sources:
                break

        if not search_hits:
            raise ResearchError(
                f"no search results for question {question!r}"
            )

        # ---- 3. Fetch + extract (unless snippets-only) ----
        if include_snippets_only:
            sources = [_snippet_only(r) for r in search_hits]
        else:
            sources = await self._fetch_all(search_hits)

        usable = [s for s in sources if s.text or s.snippet]
        if not usable:
            raise ResearchError(
                "all sources failed to fetch and no snippets were available"
            )

        # ---- 4. Synthesise ----
        sources_blob = _render_sources(sources, max_chars=self._max_source_chars)
        response = await self._pipeline.run(
            prompt=_SYNTHESIS_PROMPT.format(
                question=question, sources=sources_blob
            ),
            temperature=0.2,
        )
        answer = (response.content or "").strip()

        latency = int((time.time() - start) * 1000)
        total_in = query_usage["in"] + response.usage.tokens_in
        total_out = query_usage["out"] + response.usage.tokens_out
        total_cost = query_usage["cost"] + response.cost_usd

        _log.info(
            "research.done",
            question=question[:120],
            queries=len(queries),
            sources=len(sources),
            usable=len(usable),
            latency_ms=latency,
        )
        return ResearchResult(
            question=question,
            queries=queries,
            sources=sources,
            answer=answer,
            tokens_in=total_in,
            tokens_out=total_out,
            cost_usd=total_cost,
            latency_ms=latency,
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    async def _generate_queries(
        self, question: str
    ) -> tuple[list[str], dict[str, Any]]:
        """Ask the LLM for search queries; fall back to the raw question."""
        response = await self._pipeline.run(
            prompt=_QUERY_PROMPT.format(question=question),
            temperature=0.2,
        )
        usage = {
            "in": response.usage.tokens_in,
            "out": response.usage.tokens_out,
            "cost": response.cost_usd,
        }
        queries = _parse_query_list(response.content or "")
        return queries[: self._max_queries], usage

    async def _fetch_all(self, hits: list[SearchResult]) -> list[Source]:
        sem = asyncio.Semaphore(self._fetch_concurrency)

        async def fetch_one(hit: SearchResult) -> Source:
            async with sem:
                if self._firewall is not None:
                    try:
                        decision = await self._firewall.check_url(hit.url)
                    except Exception as exc:  # noqa: BLE001
                        _log.warning(
                            "research.firewall_check_failed",
                            url=hit.url,
                            error=str(exc)[:200],
                        )
                    else:
                        if not decision.allowed:
                            return Source(
                                url=hit.url,
                                title=hit.title,
                                snippet=hit.snippet,
                                text="",
                                rank=hit.rank,
                                fetched=False,
                                error=f"firewall: {decision.reason}",
                            )
                try:
                    page: FetchedPage = await self._fetcher.fetch(hit.url)
                except FetchError as exc:
                    return Source(
                        url=hit.url,
                        title=hit.title,
                        snippet=hit.snippet,
                        text="",
                        rank=hit.rank,
                        fetched=False,
                        error=str(exc)[:200],
                    )
                title = extract_title(page.html) or hit.title
                text = clean_html_to_text(
                    page.html, max_chars=self._max_source_chars
                )
                return Source(
                    url=page.final_url,
                    title=title,
                    snippet=hit.snippet,
                    text=text,
                    rank=hit.rank,
                    fetched=True,
                )

        return list(await asyncio.gather(*(fetch_one(h) for h in hits)))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _snippet_only(hit: SearchResult) -> Source:
    return Source(
        url=hit.url,
        title=hit.title,
        snippet=hit.snippet,
        text=hit.snippet,
        rank=hit.rank,
        fetched=False,
    )


def _render_sources(sources: list[Source], *, max_chars: int) -> str:
    """Number sources 1..N and render as ``[i] title\\nurl\\nbody``."""
    blocks: list[str] = []
    for i, s in enumerate(sources, start=1):
        body = s.text or s.snippet or "(no content extracted)"
        if len(body) > max_chars:
            body = body[:max_chars].rstrip() + "…"
        blocks.append(f"[{i}] {s.title}\n{s.url}\n{body}")
    return "\n\n".join(blocks)


def _parse_query_list(text: str) -> list[str]:
    """Extract a list of strings from an LLM query response."""
    if not text.strip():
        return []
    candidate = text.strip()
    fence = _JSON_FENCE_RE.search(text)
    if fence:
        candidate = fence.group(1).strip()
    if not candidate.startswith("["):
        m = _JSON_ARRAY_RE.search(candidate)
        if m:
            candidate = m.group(0)
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError:
        # Fall back: split by newlines / semicolons and take non-empty
        # lines.  Prevents a malformed JSON reply from wasting the run.
        lines = [
            re.sub(r"^\s*(?:\d+[.)]\s*|[-*]\s*)", "", ln).strip('"\' ')
            for ln in re.split(r"[\n;]+", text)
            if ln.strip()
        ]
        return [ln for ln in lines if ln and not ln.startswith("[")][:5]
    if isinstance(data, list):
        return [str(x).strip() for x in data if str(x).strip()]
    return []
