"""Integration tests for inbox watchers + filter helpers.

Watchers depend on optional deps (watchdog, pyperclip) — skipped
gracefully when absent.  The filter helpers (search_kinds,
list_recent(kinds=)) are tested with the regular ``inbox`` fixture
since they don't need any watcher activity.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from nexus.inbox import InboxService
from nexus.rag.service import RAGService


class _StubOCR:
    """Deterministic OCR — returns whatever text was configured at init."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.calls: list[str] = []

    async def extract_text(self, image: Any) -> SimpleNamespace:
        self.calls.append(str(image))
        return SimpleNamespace(
            text=self.text, engine="stub", source=str(image), latency_ms=1
        )


@pytest.fixture
async def rag(traces_db: Any) -> RAGService:
    return RAGService(
        traces_db, embeddings=None, pipeline=None,
        vectorstore_backend="memory",
    )


@pytest.fixture
async def inbox(traces_db: Any, rag: RAGService) -> InboxService:
    ocr = _StubOCR("Fake OCR text from the screenshot.")
    svc = InboxService(traces_db, rag, ocr=ocr)
    await svc.startup()
    return svc


# ---------------------------------------------------------------------------
# Filter helpers (kind-based search + list)
# ---------------------------------------------------------------------------


class TestListRecentByKind:
    async def test_returns_only_matching_kind(
        self, inbox: InboxService
    ) -> None:
        await inbox.save_text("plain note", source="typed")
        await inbox.save_text(
            "clipboard-a-content", title="from clipboard", source="clipboard"
        )
        await inbox.save_text(
            "clipboard-b-content", title="another", source="clipboard"
        )
        clips = await inbox.list_recent(kinds=["clipboard"])
        # save_text sets kind="text" regardless of source — the "clipboard"
        # kind is only set by the file/OCR path.  Verify by kind counts.
        # Since save_text writes as kind="text", list_recent(kinds=["clipboard"])
        # should not include those.  This locks in the invariant.
        for item in clips:
            assert item.kind == "clipboard"

    async def test_empty_kind_filter_returns_none(
        self, inbox: InboxService
    ) -> None:
        await inbox.save_text("hello world snippet")
        items = await inbox.list_recent(kinds=["clipboard"])
        assert items == []

    async def test_no_filter_returns_everything(
        self, inbox: InboxService
    ) -> None:
        await inbox.save_text("one snippet")
        await inbox.save_text("two snippet")
        items = await inbox.list_recent()
        assert len(items) == 2


class TestSearchKinds:
    async def test_filters_hits_by_kind(
        self, inbox: InboxService, tmp_path: Path
    ) -> None:
        # Save one text item + one image item; only the image should
        # come back when we filter to the image kind.
        await inbox.save_text(
            "A python snippet about routing prompts.", title="note"
        )
        image_path = tmp_path / "shot.png"
        image_path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 128)
        await inbox.save_file(str(image_path))

        result = await inbox.search_kinds("routing", ["text"], k=5)
        # Every hit should be a text; the image content ("Fake OCR text")
        # doesn't mention "routing" and shouldn't survive the kind filter.
        for h in result["hits"]:
            assert h["kind"] == "text"


# ---------------------------------------------------------------------------
# Clipboard watcher (skipped when pyperclip not installed)
# ---------------------------------------------------------------------------


class TestClipboardWatcher:
    async def test_watcher_reports_missing_pyperclip(
        self,
        inbox: InboxService,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Force the import to fail so we exercise the fallback path.
        import builtins

        real_import = builtins.__import__

        def _no_pyperclip(name: str, *args: Any, **kw: Any) -> Any:
            if name == "pyperclip":
                raise ImportError("stubbed missing pyperclip")
            return real_import(name, *args, **kw)

        monkeypatch.setattr(builtins, "__import__", _no_pyperclip)
        from nexus.inbox.watchers import ClipboardWatcher

        w = ClipboardWatcher(inbox, poll_seconds=0.5)
        started = await w.start()
        assert started is False

    async def test_watcher_captures_new_clipboard_content(
        self,
        inbox: InboxService,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        try:
            import pyperclip  # noqa: F401
        except ImportError:
            pytest.skip("pyperclip (personal extras) not installed")
        # Swap paste() with a controllable sequence.
        import pyperclip as pc

        values = iter([
            "initial-primed-value-that-should-be-ignored",
            "NEW-CLIPBOARD-CONTENT-THAT-SHOULD-BE-INDEXED",
            "NEW-CLIPBOARD-CONTENT-THAT-SHOULD-BE-INDEXED",  # dup — skipped
            "ANOTHER-UNIQUE-CLIPBOARD-CAPTURE",
        ])

        def _paste() -> str:
            try:
                return next(values)
            except StopIteration:
                return "ANOTHER-UNIQUE-CLIPBOARD-CAPTURE"

        monkeypatch.setattr(pc, "paste", _paste)
        from nexus.inbox.watchers import ClipboardWatcher

        w = ClipboardWatcher(inbox, poll_seconds=0.5)
        assert await w.start()
        # Give it 3 polls' worth of runtime.
        await asyncio.sleep(1.6)
        await w.stop()

        clips = await inbox.list_recent(kinds=["text"])
        titles = [c.title for c in clips]
        assert any("NEW-CLIPBOARD" in (t or "") for t in titles)
        assert any("ANOTHER-UNIQUE" in (t or "") for t in titles)
