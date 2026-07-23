"""Unit tests for the workspaces walker."""

from __future__ import annotations

from pathlib import Path

import pytest

from nexus.workspaces.indexer import walk_workspace


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    """A small tree with representative files + dirs to prune."""
    (tmp_path / "a.py").write_text("print('hi')")
    (tmp_path / "README.md").write_text("# root")
    (tmp_path / "empty.txt").write_text("")
    (tmp_path / "huge.txt").write_text("x" * 900_000)  # > 512 KB default
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.md").write_text("# sub")

    # Pruned directories
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "x.pyc").write_bytes(b"CACHE")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "lib.js").write_text("// vendored")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").write_text("ref: refs/heads/main")

    # Binary file at root
    (tmp_path / "binary.bin").write_bytes(b"\x00\x01\x02" * 100)
    return tmp_path


class TestWalkWorkspace:
    def test_returns_only_text_files(self, tree: Path) -> None:
        files = {
            f.relative_path
            for f in walk_workspace(
                tree,
                ignore_patterns=["__pycache__/", "node_modules/", ".git/"],
                max_file_size_kb=512,
            )
        }
        assert "a.py" in files
        assert "README.md" in files
        assert "sub/b.md" in files

    def test_prunes_ignored_dirs(self, tree: Path) -> None:
        files = {
            f.relative_path
            for f in walk_workspace(
                tree,
                ignore_patterns=["__pycache__/", "node_modules/", ".git/"],
                max_file_size_kb=512,
            )
        }
        assert not any("__pycache__" in p for p in files)
        assert not any("node_modules" in p for p in files)
        assert not any(p.startswith(".git") for p in files)

    def test_skips_binary_by_nullbyte(self, tree: Path) -> None:
        files = {
            f.relative_path
            for f in walk_workspace(
                tree,
                ignore_patterns=["__pycache__/", "node_modules/", ".git/"],
                max_file_size_kb=512,
            )
        }
        assert "binary.bin" not in files

    def test_skips_empty(self, tree: Path) -> None:
        files = {
            f.relative_path
            for f in walk_workspace(
                tree, ignore_patterns=[], max_file_size_kb=512
            )
        }
        assert "empty.txt" not in files

    def test_size_limit_kb(self, tree: Path) -> None:
        # 512 KB default should skip the ~900 KB file.
        files = {
            f.relative_path
            for f in walk_workspace(
                tree, ignore_patterns=[], max_file_size_kb=512
            )
        }
        assert "huge.txt" not in files

    def test_uses_posix_separators(self, tree: Path) -> None:
        rels = {
            f.relative_path
            for f in walk_workspace(
                tree,
                ignore_patterns=["__pycache__/", "node_modules/", ".git/"],
                max_file_size_kb=512,
            )
        }
        # No Windows backslashes even on Windows.
        assert not any("\\" in p for p in rels)

    def test_glob_basename_pattern(self, tree: Path) -> None:
        (tree / "poetry.lock").write_text("locked")
        files = {
            f.relative_path
            for f in walk_workspace(
                tree,
                ignore_patterns=["*.lock", "__pycache__/", "node_modules/", ".git/"],
                max_file_size_kb=512,
            )
        }
        assert "poetry.lock" not in files

    def test_nonexistent_root_yields_nothing(self, tmp_path: Path) -> None:
        missing = tmp_path / "does" / "not" / "exist"
        assert list(walk_workspace(missing, ignore_patterns=[], max_file_size_kb=512)) == []
