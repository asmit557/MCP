"""Integration tests for :class:`InboxService`.

Tests exercise the real RAG service and DB.  URL fetching is stubbed
(``SimpleNamespace`` masquerading as ``FetchedPage``) so the tests don't
need network.  OCR is stubbed similarly for the image save path.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from nexus.inbox import INBOX_COLLECTION, InboxError, InboxService
from nexus.rag.service import RAGService


class _StubFetcher:
    """Stand-in for ``PageFetcher`` — returns whatever HTML the test set up."""

    def __init__(self, html: str, *, status: int = 200) -> None:
        self.html = html
        self.status = status
        self.calls: list[str] = []

    async def fetch(self, url: str) -> SimpleNamespace:
        self.calls.append(url)
        return SimpleNamespace(
            url=url,
            status=self.status,
            content_type="text/html",
            html=self.html,
            truncated=False,
        )


class _StubOCR:
    """Stand-in for ``OCRService.extract_text``."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.calls: list[str] = []

    async def extract_text(self, image: Any) -> SimpleNamespace:
        self.calls.append(str(image))
        return SimpleNamespace(
            text=self.text,
            engine="stub",
            source=str(image),
            latency_ms=1,
        )


@pytest.fixture
async def rag(traces_db: Any) -> RAGService:
    return RAGService(
        traces_db, embeddings=None, pipeline=None,
        vectorstore_backend="memory",
    )


@pytest.fixture
async def inbox(traces_db: Any, rag: RAGService) -> InboxService:
    svc = InboxService(traces_db, rag)
    await svc.startup()
    return svc


class TestSaveText:
    async def test_saves_and_indexes(self, inbox: InboxService) -> None:
        r = await inbox.save_text(
            "The mitochondria is the powerhouse of the cell.",
            title="Bio note",
        )
        assert r.kind == "text"
        assert r.duplicate is False
        assert r.chunks_added >= 1

    async def test_empty_content_rejected(self, inbox: InboxService) -> None:
        with pytest.raises(InboxError, match="empty"):
            await inbox.save_text("   ")

    async def test_dedup_on_same_content(self, inbox: InboxService) -> None:
        first = await inbox.save_text("Same body of text.")
        second = await inbox.save_text("Same body of text.", title="Different title")
        assert first.duplicate is False
        assert second.duplicate is True
        assert second.item_id == first.item_id


class TestSaveUrl:
    async def test_extracts_and_indexes(
        self, traces_db: Any, rag: RAGService
    ) -> None:
        html = (
            "<html><head><title>Nexus Docs</title></head>"
            "<body><script>bad()</script>"
            "<h1>Getting started</h1>"
            "<p>Nexus routes across every LLM you have.</p>"
            "</body></html>"
        )
        fetcher = _StubFetcher(html)
        svc = InboxService(traces_db, rag, page_fetcher=fetcher)
        await svc.startup()

        r = await svc.save_url("https://example.com/x")
        assert r.kind == "url"
        assert r.duplicate is False
        assert r.source == "https://example.com/x"
        assert r.title == "Nexus Docs"

        # Search should find the extracted body.
        hits = await svc.search("routes across every LLM", k=3)
        assert any("routes across" in h["text"].lower() for h in hits["hits"])

    async def test_no_fetcher_rejects(self, inbox: InboxService) -> None:
        with pytest.raises(InboxError, match="disabled"):
            await inbox.save_url("https://example.com/x")

    async def test_empty_url_rejected(
        self, traces_db: Any, rag: RAGService
    ) -> None:
        svc = InboxService(traces_db, rag, page_fetcher=_StubFetcher(""))
        await svc.startup()
        with pytest.raises(InboxError, match="empty"):
            await svc.save_url("")

    async def test_extraction_of_empty_page_rejected(
        self, traces_db: Any, rag: RAGService
    ) -> None:
        svc = InboxService(traces_db, rag, page_fetcher=_StubFetcher("<html></html>"))
        await svc.startup()
        with pytest.raises(InboxError, match="no extractable text"):
            await svc.save_url("https://empty.example.com")


class TestSaveFile:
    async def test_saves_text_file(
        self, inbox: InboxService, tmp_path: Path
    ) -> None:
        p = tmp_path / "notes.md"
        p.write_text("# Weekly plan\nShip inbox, then chat recall.")
        r = await inbox.save_file(str(p), title="Weekly plan")
        assert r.kind == "text"
        assert r.duplicate is False

    async def test_saves_code_file(
        self, inbox: InboxService, tmp_path: Path
    ) -> None:
        p = tmp_path / "example.py"
        p.write_text("def greet():\n    return 'hi'\n")
        r = await inbox.save_file(str(p))
        assert r.kind == "code"

    async def test_missing_file_rejected(self, inbox: InboxService) -> None:
        with pytest.raises(InboxError, match="not a file"):
            await inbox.save_file("/nope/never/exists.txt")

    async def test_image_needs_ocr(
        self, inbox: InboxService, tmp_path: Path
    ) -> None:
        p = tmp_path / "shot.png"
        p.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 128)
        with pytest.raises(InboxError, match="OCR"):
            await inbox.save_file(str(p))

    async def test_image_uses_ocr_when_available(
        self, traces_db: Any, rag: RAGService, tmp_path: Path
    ) -> None:
        p = tmp_path / "shot.png"
        p.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 128)
        ocr = _StubOCR("Screenshot says: routing works locally.")
        svc = InboxService(traces_db, rag, ocr=ocr)
        await svc.startup()
        r = await svc.save_file(str(p))
        assert r.kind == "image"
        assert r.duplicate is False
        assert ocr.calls == [str(p)]

        hits = await svc.search("routing works locally", k=3)
        assert any("routing works" in h["text"].lower() for h in hits["hits"])


class TestSearchAndList:
    async def test_search_returns_hits(self, inbox: InboxService) -> None:
        await inbox.save_text(
            "Kubernetes ships pods across nodes.", title="k8s"
        )
        await inbox.save_text(
            "Nexus routes prompts across LLMs.", title="nexus"
        )
        hits = await inbox.search("Nexus prompts", k=5)
        assert len(hits["hits"]) >= 1
        assert hits["collection"] == INBOX_COLLECTION

    async def test_empty_query_rejected(self, inbox: InboxService) -> None:
        with pytest.raises(InboxError, match="empty"):
            await inbox.search("   ")

    async def test_list_recent_orders_by_added(
        self, inbox: InboxService
    ) -> None:
        await inbox.save_text("first", title="a")
        await inbox.save_text("second", title="b")
        items = await inbox.list_recent(limit=10)
        # Newest first.
        titles = [i.title for i in items]
        assert titles.index("b") < titles.index("a")

    async def test_stats_by_kind(self, inbox: InboxService) -> None:
        await inbox.save_text("plain snippet")
        stats = await inbox.stats()
        assert stats["total"] >= 1
        assert stats["by_kind"].get("text", 0) >= 1
