"""Shared pytest fixtures.

Every fixture assumes ``asyncio_mode = "auto"`` (see ``pyproject.toml``)
so async fixtures don't need explicit decoration.  Fixture scope:

* ``function`` (default) — fresh temp dir, DB, or NexusApp per test.
  Slow but isolated; the safe choice.
* ``session`` — reserved for genuinely expensive-and-shareable state.
  Nothing here uses it yet; add carefully to avoid cross-test pollution.
"""

from __future__ import annotations

import os
import sys
import tempfile
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncIterator, Iterator

# Guarantee our source tree wins over any pip-installed nexus so tests
# reflect local changes without an editable install.
_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import pytest


# ---------------------------------------------------------------------------
# Environment isolation
# ---------------------------------------------------------------------------


@pytest.fixture
def temp_data_dir(monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Isolated data dir + noisy env silenced for the duration of one test."""
    tmp = Path(tempfile.mkdtemp(prefix="nexus-test-"))
    monkeypatch.setenv("NEXUS_SERVER__DATA_DIR", str(tmp))
    monkeypatch.setenv("NEXUS_OBSERVABILITY__DASHBOARD__ENABLED", "false")
    monkeypatch.setenv("NEXUS_OBSERVABILITY__LOG_LEVEL", "ERROR")
    yield tmp


@pytest.fixture
async def traces_db(temp_data_dir: Path) -> AsyncIterator[Any]:
    """A fresh :class:`TracesDB` on ``temp_data_dir``, migrated to current schema."""
    from nexus.observability.traces_db import TracesDB

    db = TracesDB(temp_data_dir / "test.db")
    await db.connect()
    try:
        yield db
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# Server fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def nexus_app_uninitialized(temp_data_dir: Path) -> Any:
    """A :class:`NexusApp` instance whose ``__init__`` has run but not ``startup``.

    Tools are already registered on ``app.mcp`` because ``__init__`` calls
    ``_register_tools()``.  Useful for tests that inspect the tool inventory
    without paying startup cost.
    """
    from nexus.config import load_config
    from nexus.server import NexusApp

    cfg = load_config(reload=True)
    return NexusApp(cfg)


@pytest.fixture
async def nexus_app(temp_data_dir: Path) -> AsyncIterator[Any]:
    """A fully started :class:`NexusApp`.  Torn down after the test."""
    from nexus.config import load_config
    from nexus.server import NexusApp

    cfg = load_config(reload=True)
    app = NexusApp(cfg)
    await app.startup()
    try:
        yield app
    finally:
        await app.shutdown()


# ---------------------------------------------------------------------------
# Mocks
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_pipeline() -> Any:
    """A stand-in for :class:`RouterPipeline` with a deterministic ``run``.

    The returned object exposes ``.run(prompt, **kw)`` and ``.calls`` (a
    list of every prompt seen), so tests can inject it into services that
    take a pipeline dependency.
    """

    class MockPipeline:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []
            self.canned_response: str = "MOCK RESPONSE"

        async def run(self, prompt: str = "", **kw: Any) -> SimpleNamespace:
            self.calls.append({"prompt": prompt, **kw})
            return SimpleNamespace(
                content=self.canned_response,
                usage=SimpleNamespace(tokens_in=10, tokens_out=5),
                cost_usd=Decimal("0.0001"),
                model_used=(kw.get("hints") or {}).get("model", "mock/test"),
                finish_reason="stop",
                latency_ms=1,
            )

        async def run_messages(self, messages: list, **kw: Any) -> SimpleNamespace:
            joined = "\n".join(
                (m.content if hasattr(m, "content") else str(m)) for m in messages
            )
            return await self.run(prompt=joined, **kw)

    return MockPipeline()
