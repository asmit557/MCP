"""Integration tests for :class:`ChatLogService`.

Exercises the real RAG service against an in-memory vector store; no
external services or embedding providers are contacted.  Uses tiny
generated chat JSONs in a tmp folder so nothing on disk is touched.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from nexus.chatlog import CHATLOG_COLLECTION, ChatLogError, ChatLogService
from nexus.rag.service import RAGService


@pytest.fixture
async def rag(traces_db: Any) -> RAGService:
    return RAGService(
        traces_db, embeddings=None, pipeline=None,
        vectorstore_backend="memory",
    )


@pytest.fixture
async def service(
    traces_db: Any, rag: RAGService, tmp_path: Path
) -> ChatLogService:
    svc = ChatLogService(traces_db, rag, import_dir=str(tmp_path / "imports"))
    await svc.startup()
    return svc


def _write_claude_export(
    folder: Path, uuid: str, title: str, messages: list[tuple[str, str]]
) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / f"{uuid}.json"
    p.write_text(
        json.dumps({
            "uuid": uuid,
            "name": title,
            "created_at": "2026-07-15T09:00:00Z",
            "chat_messages": [
                {"sender": sender, "text": text} for sender, text in messages
            ],
        }),
        encoding="utf-8",
    )
    return p


class TestImportFolder:
    async def test_indexes_new_conversations(
        self, service: ChatLogService, tmp_path: Path
    ) -> None:
        imports = tmp_path / "imports"
        _write_claude_export(
            imports,
            "conv-1",
            "Migration planning",
            [
                ("human", "Should we use dual writes?"),
                ("assistant", "Yes — dual writes for a week is safest."),
            ],
        )
        _write_claude_export(
            imports,
            "conv-2",
            "Hiring debrief",
            [
                ("human", "How did the candidate do on the system design round?"),
                ("assistant", "Strong on databases, weak on cache invalidation."),
            ],
        )
        report = await service.import_folder()
        assert report.files_scanned == 2
        assert report.conversations_indexed == 2
        assert report.conversations_updated == 0

    async def test_rescan_is_no_op(
        self, service: ChatLogService, tmp_path: Path
    ) -> None:
        imports = tmp_path / "imports"
        _write_claude_export(
            imports, "same", "Same", [("human", "same body")]
        )
        first = await service.import_folder()
        second = await service.import_folder()
        assert first.conversations_indexed == 1
        assert second.conversations_indexed == 0
        assert second.conversations_skipped >= 1

    async def test_edit_triggers_update(
        self, service: ChatLogService, tmp_path: Path
    ) -> None:
        imports = tmp_path / "imports"
        _write_claude_export(
            imports, "editable", "First title",
            [("human", "original question")],
        )
        r1 = await service.import_folder()
        assert r1.conversations_indexed == 1

        # Same file, different content → content_hash changes → update.
        _write_claude_export(
            imports, "editable", "First title",
            [
                ("human", "original question"),
                ("assistant", "appended reply that changes the content hash"),
            ],
        )
        r2 = await service.import_folder()
        assert r2.conversations_updated == 1
        assert r2.conversations_indexed == 0

    async def test_missing_folder_rejected(
        self, service: ChatLogService, tmp_path: Path
    ) -> None:
        with pytest.raises(ChatLogError, match="not a directory"):
            await service.import_folder(str(tmp_path / "nope"))


class TestRecall:
    async def test_recall_finds_indexed_content(
        self, service: ChatLogService, tmp_path: Path
    ) -> None:
        imports = tmp_path / "imports"
        _write_claude_export(
            imports, "conv-1", "Migration planning",
            [
                ("human", "Should we use dual writes?"),
                ("assistant", "Yes — dual writes for a week is safest."),
            ],
        )
        _write_claude_export(
            imports, "conv-2", "Weekend movies",
            [("human", "Recommend a heist movie."),
             ("assistant", "Try Inside Man or Heat.")],
        )
        await service.import_folder()

        result = await service.recall("dual writes migration", k=5)
        assert result["collection"] == CHATLOG_COLLECTION
        assert len(result["hits"]) >= 1
        # Top hit should be the migration conversation.
        top = result["hits"][0]
        assert "dual writes" in top["text"].lower()
        assert top["conversation_id"] == "conv-1"

    async def test_empty_query_rejected(
        self, service: ChatLogService
    ) -> None:
        with pytest.raises(ChatLogError, match="empty"):
            await service.recall("   ")

    async def test_days_filter_excludes_stale(
        self, traces_db: Any, rag: RAGService, tmp_path: Path
    ) -> None:
        imports = tmp_path / "imports"
        imports.mkdir()
        # A conversation with an ancient created_at that should be filtered out
        # when ``days=1`` is passed.
        (imports / "old.json").write_text(
            json.dumps({
                "uuid": "old-1",
                "name": "Ancient chat",
                "created_at": "2000-01-01T00:00:00Z",
                "chat_messages": [
                    {"sender": "human", "text": "widget assembly"},
                    {"sender": "assistant", "text": "old widget knowledge"},
                ],
            }),
            encoding="utf-8",
        )
        svc = ChatLogService(traces_db, rag, import_dir=str(imports))
        await svc.startup()
        await svc.import_folder()

        result = await svc.recall("widget", k=5, days=1)
        # Nothing survives the 1-day cutoff.
        assert result["hits"] == []

        # Without the filter, the ancient conversation surfaces.
        result_all = await svc.recall("widget", k=5)
        assert len(result_all["hits"]) >= 1


class TestStats:
    async def test_stats_by_source(
        self, service: ChatLogService, tmp_path: Path
    ) -> None:
        imports = tmp_path / "imports"
        _write_claude_export(
            imports, "c-1", "Claude chat", [("human", "hi from claude")]
        )
        # ChatGPT-shaped export
        (imports / "gpt.json").write_text(
            json.dumps({
                "id": "gpt-1",
                "title": "ChatGPT chat",
                "mapping": {
                    "n1": {
                        "message": {
                            "author": {"role": "user"},
                            "create_time": 1751376000.0,
                            "content": {"parts": ["hi from chatgpt"]},
                        }
                    }
                },
            }),
            encoding="utf-8",
        )
        await service.import_folder()
        stats = await service.stats()
        assert stats["total_conversations"] == 2
        assert stats["by_source"].get("claude", 0) == 1
        assert stats["by_source"].get("chatgpt", 0) == 1
