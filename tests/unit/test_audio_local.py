"""Unit tests for the local Whisper engine.

Full transcription needs the ``faster-whisper`` extras + actual model
downloads (heavy).  We test the dispatch + error paths with a stubbed
``WhisperModel``, and skip the real transcription when the extra isn't
installed.
"""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from nexus.multimodal.audio_local import LocalWhisperEngine, _MODEL_ALIASES
from nexus.multimodal.images import MultimodalError


class TestAliases:
    def test_default_aliases_present(self) -> None:
        # Locks in a few well-known names so callers can rely on them.
        for key in ("tiny", "base", "small", "large-v3", "distil-large-v3"):
            assert key in _MODEL_ALIASES

    def test_large_alias_points_to_v3(self) -> None:
        assert _MODEL_ALIASES["large"] == "large-v3"


class TestErrorPaths:
    async def test_empty_bytes_rejected(self) -> None:
        eng = LocalWhisperEngine()
        with pytest.raises(MultimodalError, match="empty"):
            await eng.transcribe(b"")

    async def test_missing_extra_raises_clear_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Prevent the import from succeeding no matter what's installed
        # locally so we exercise the extras-hint path.
        import builtins

        real_import = builtins.__import__

        def _no_faster_whisper(name: str, *args: Any, **kw: Any) -> Any:
            if name == "faster_whisper" or name.startswith("faster_whisper."):
                raise ImportError("stubbed missing faster-whisper")
            return real_import(name, *args, **kw)

        monkeypatch.setattr(builtins, "__import__", _no_faster_whisper)
        eng = LocalWhisperEngine()
        with pytest.raises(MultimodalError, match=r"\[personal\] extras"):
            await eng.transcribe(b"\x00\x01\x02", model="base")


class TestDispatchWithStubbedModel:
    """Exercise transcribe() with a fake ``WhisperModel`` — no real audio."""

    async def test_stubbed_transcribe_returns_result(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class _Segment:
            def __init__(self, text: str) -> None:
                self.text = text

        class _Info:
            duration = 1.23
            language = "en"

        class _StubModel:
            def __init__(self, *args: Any, **kw: Any) -> None:
                pass

            def transcribe(self, buf: Any, **kw: Any) -> tuple[Any, Any]:
                # ``segments`` is a generator — mirror the real API.
                return (
                    (_Segment(" hello"), _Segment(" from"), _Segment(" whisper")),
                    _Info(),
                )

        module = ModuleType("faster_whisper")
        module.WhisperModel = _StubModel  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "faster_whisper", module)

        eng = LocalWhisperEngine()
        result = await eng.transcribe(b"any-bytes-work-here", model="base")
        assert result.text == "hello from whisper"
        assert result.model_used == "faster-whisper/base"
        assert result.language == "en"
        assert result.duration_s == pytest.approx(1.23)

    async def test_model_cache_reuses_load(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        load_count = 0

        class _StubModel:
            def __init__(self, name: str, **kw: Any) -> None:
                nonlocal load_count
                load_count += 1
                self.name = name

            def transcribe(self, buf: Any, **kw: Any) -> tuple[Any, Any]:
                return (
                    iter(()),
                    SimpleNamespace(duration=0.1, language=None),
                )

        module = ModuleType("faster_whisper")
        module.WhisperModel = _StubModel  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "faster_whisper", module)

        eng = LocalWhisperEngine()
        await eng.transcribe(b"x", model="base")
        await eng.transcribe(b"y", model="base")
        await eng.transcribe(b"z", model="base")
        assert load_count == 1  # cached after the first call

    async def test_alias_maps_to_underlying_name(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        loaded_with: list[str] = []

        class _StubModel:
            def __init__(self, name: str, **kw: Any) -> None:
                loaded_with.append(name)

            def transcribe(self, buf: Any, **kw: Any) -> tuple[Any, Any]:
                return (
                    iter(()),
                    SimpleNamespace(duration=0.1, language=None),
                )

        module = ModuleType("faster_whisper")
        module.WhisperModel = _StubModel  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "faster_whisper", module)

        eng = LocalWhisperEngine()
        # "large" is aliased to "large-v3".
        await eng.transcribe(b"x", model="large")
        assert loaded_with == ["large-v3"]
