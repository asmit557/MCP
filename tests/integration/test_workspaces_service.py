"""Integration tests for :class:`WorkspaceService`.

Uses the real RAG service against an in-memory vector store; no external
services or embedding providers are contacted.  Embeddings degrade to
None inside RAG when no ``EmbeddingService`` is passed, which is fine
here since we're testing indexing + retrieval, not vector quality.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from nexus.rag.service import RAGService
from nexus.workspaces import WorkspaceError, WorkspaceService


@pytest.fixture
async def rag(traces_db: Any) -> RAGService:
    """A RAG service with embeddings disabled — BM25-only retrieval."""
    return RAGService(
        traces_db, embeddings=None, pipeline=None,
        vectorstore_backend="memory",
    )


@pytest.fixture
async def service(traces_db: Any, rag: RAGService) -> WorkspaceService:
    svc = WorkspaceService(
        traces_db,
        rag,
        watch=False,  # deterministic: no background threads in unit tests
        max_file_size_kb=64,
        ignore_patterns=["__pycache__/", "node_modules/", ".git/"],
    )
    await svc.startup()
    return svc


@pytest.fixture
def project(tmp_path: Path) -> Path:
    (tmp_path / "README.md").write_text(
        "# Nexus Test Project\n"
        "This project demonstrates workspace indexing over a small tree."
    )
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text(
        "def hello():\n    return 'howdy from main'\n"
    )
    (tmp_path / "src" / "util.py").write_text(
        "def add(a, b):\n    return a + b  # simple math helper\n"
    )
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "cache.pyc").write_bytes(b"CACHE")
    return tmp_path


class TestRegister:
    async def test_indexes_tree_and_reports_counts(
        self, service: WorkspaceService, project: Path
    ) -> None:
        ws, report = await service.register("test", str(project))
        assert ws.name == "test"
        assert ws.collection_name == "workspace:test"
        assert report.files_indexed >= 3  # README + 2 python files
        assert report.errors == 0

    async def test_duplicate_name_rejected(
        self, service: WorkspaceService, project: Path
    ) -> None:
        await service.register("test", str(project))
        with pytest.raises(WorkspaceError, match="already exists"):
            await service.register("test", str(project))

    async def test_missing_root_rejected(
        self, service: WorkspaceService, tmp_path: Path
    ) -> None:
        with pytest.raises(WorkspaceError, match="not a directory"):
            await service.register("bogus", str(tmp_path / "nope"))

    async def test_empty_name_rejected(
        self, service: WorkspaceService, project: Path
    ) -> None:
        with pytest.raises(WorkspaceError):
            await service.register("   ", str(project))


class TestSearch:
    async def test_search_returns_hits(
        self, service: WorkspaceService, project: Path
    ) -> None:
        await service.register("test", str(project))
        result = await service.search("test", "howdy", k=5)
        assert result["workspace"] == "test"
        assert len(result["hits"]) >= 1
        # BM25 should find the main.py hit for "howdy".
        sources = [h["source"] for h in result["hits"]]
        assert any("main.py" in s for s in sources)

    async def test_search_missing_workspace(
        self, service: WorkspaceService
    ) -> None:
        with pytest.raises(WorkspaceError, match="not found"):
            await service.search("ghost", "anything", k=5)


class TestReadFile:
    async def test_reads_root_file(
        self, service: WorkspaceService, project: Path
    ) -> None:
        await service.register("test", str(project))
        text = await service.read_file("test", "README.md")
        assert "Nexus Test Project" in text

    async def test_reads_nested_file(
        self, service: WorkspaceService, project: Path
    ) -> None:
        await service.register("test", str(project))
        text = await service.read_file("test", "src/main.py")
        assert "howdy" in text

    async def test_rejects_parent_traversal(
        self, service: WorkspaceService, project: Path
    ) -> None:
        await service.register("test", str(project))
        with pytest.raises(WorkspaceError, match="escapes"):
            await service.read_file("test", "../outside.txt")

    async def test_rejects_absolute_path(
        self, service: WorkspaceService, project: Path
    ) -> None:
        await service.register("test", str(project))
        with pytest.raises(WorkspaceError, match="absolute"):
            await service.read_file("test", str(project / "README.md"))


class TestReindex:
    async def test_reindex_picks_up_new_file(
        self, service: WorkspaceService, project: Path
    ) -> None:
        await service.register("test", str(project))
        (project / "src" / "new.py").write_text(
            "def surprise():\n    return 'brand new file'\n"
        )
        report = await service.reindex("test")
        assert report.files_indexed >= 4  # README + 3 python files now

        result = await service.search("test", "surprise", k=5)
        sources = [h["source"] for h in result["hits"]]
        assert any("new.py" in s for s in sources)


class TestUnregister:
    async def test_removes_row_and_collection(
        self, service: WorkspaceService, project: Path, rag: Any
    ) -> None:
        await service.register("test", str(project))
        assert (await service.get("test")) is not None
        removed = await service.unregister("test")
        assert removed is True
        assert (await service.get("test")) is None
        # Collection also gone
        collections = [c.name for c in await rag.list_collections()]
        assert "workspace:test" not in collections

    async def test_unregister_missing_returns_false(
        self, service: WorkspaceService
    ) -> None:
        assert (await service.unregister("nope")) is False


class TestListRestart:
    async def test_list_survives_service_restart(
        self, traces_db: Any, rag: Any, project: Path
    ) -> None:
        svc1 = WorkspaceService(traces_db, rag, watch=False)
        await svc1.startup()
        await svc1.register("persistent", str(project))
        await svc1.shutdown()

        svc2 = WorkspaceService(traces_db, rag, watch=False)
        await svc2.startup()
        listed = await svc2.list()
        assert any(w.name == "persistent" for w in listed)
