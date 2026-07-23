"""Web research agent (F34).

Pipeline::

    question
       │
       ▼
    ┌───────────────────────┐
    │ LLM: generate queries │
    └───────────┬───────────┘
                ▼
       search (top-K URLs)
                ▼
       fetch + extract per URL
                ▼
    ┌───────────────────────┐
    │ LLM: synthesise answer│
    │       with [1][2]…    │
    └───────────────────────┘

Public surface:

* :class:`ResearchAgent` — the top-level orchestrator.
* :class:`SearchBackend` protocol + implementations
  (:class:`DuckDuckGoBackend`, :class:`NoopBackend`, and a
  :class:`ConfigurableSearchBackend` for tests).
* :class:`PageFetcher` — HTTP GET with wall-clock timeout, size cap,
  and a user-agent header — nothing exotic.
* :class:`ResearchResult`, :class:`SearchResult`, :class:`FetchedPage`,
  :class:`Source`.
* :class:`ResearchError` — raised on pipeline failures.

Every LLM call goes through the shared :class:`RouterPipeline` so
guardrails, cost, and cache apply.
"""

from __future__ import annotations

from nexus.agents.web.agent import (
    ResearchAgent,
    ResearchError,
    ResearchResult,
    Source,
)
from nexus.agents.web.extract import clean_html_to_text, extract_title
from nexus.agents.web.fetch import FetchError, FetchedPage, PageFetcher
from nexus.agents.web.search import (
    ConfigurableSearchBackend,
    DuckDuckGoBackend,
    NoopBackend,
    SearchBackend,
    SearchError,
    SearchResult,
)

__all__ = [
    "clean_html_to_text",
    "extract_title",
    "ConfigurableSearchBackend",
    "DuckDuckGoBackend",
    "FetchedPage",
    "FetchError",
    "NoopBackend",
    "PageFetcher",
    "ResearchAgent",
    "ResearchError",
    "ResearchResult",
    "SearchBackend",
    "SearchError",
    "SearchResult",
    "Source",
]
