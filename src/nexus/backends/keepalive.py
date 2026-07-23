"""Model pinning — keep specific local models resident.

Ollama unloads a model from VRAM after :attr:`BackendConfig.keep_alive_minutes`
of idleness.  For most workflows this is fine: the ``keep_alive`` field on
each request keeps the model warm during active use.  The gap this module
fills is *between* bursts of activity — the "cold hop" a user hits when they
come back after 15 minutes of not talking to Nexus and pay a several-second
model-load latency before the first token.

Usage::

    keepalive = KeepaliveManager(registry, interval_seconds=300)
    await keepalive.start()

    # Pin at runtime via a tool:
    keepalive.pin("ollama/llama3.1:8b")
    keepalive.unpin("ollama/qwen2.5-coder:7b")

The manager sends a one-token generation to each pinned model every
``interval_seconds`` — that's enough to reset Ollama's idle timer without
generating measurable load.  Non-Ollama backends are silently skipped (cloud
providers have no equivalent concept).

State is in-memory: pinned models don't persist across restarts.  Persistence
lands with the ``pin_model`` MCP tool in a later batch.
"""

from __future__ import annotations

import asyncio

import structlog

from nexus.backends.base import (
    BaseBackend,
    GenerationRequest,
    Message,
)
from nexus.backends.ollama import OllamaBackend
from nexus.backends.registry import BackendRegistry

_log = structlog.get_logger(__name__)


class KeepaliveManager:
    """Periodic heartbeat sender for pinned local models."""

    def __init__(
        self,
        registry: BackendRegistry,
        *,
        interval_seconds: int = 300,
    ) -> None:
        self._registry = registry
        self._interval = max(30, interval_seconds)
        self._pinned: set[str] = set()
        self._task: asyncio.Task[None] | None = None
        # Lock protects _pinned during heartbeat iterations so pin/unpin from
        # concurrent tool calls doesn't mutate a set we're iterating.
        self._lock = asyncio.Lock()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """Start the background heartbeat task.  Idempotent."""
        if self._task is not None and not self._task.done():
            return
        self._task = asyncio.create_task(self._loop(), name="nexus.keepalive.loop")

    async def stop(self) -> None:
        """Cancel the heartbeat task."""
        if self._task is None:
            return
        self._task.cancel()
        try:
            await self._task
        except (asyncio.CancelledError, Exception):  # noqa: BLE001
            pass
        self._task = None

    # ------------------------------------------------------------------
    # Public pin/unpin API
    # ------------------------------------------------------------------

    async def pin(self, qualified_model: str) -> bool:
        """Add ``qualified_model`` to the pinned set.

        Returns ``True`` if this was a new pin, ``False`` if it was already
        pinned.  Silently ignores non-local backends (cloud has no such
        concept) — the return value is still ``True`` in that case so
        callers can log unambiguously.
        """
        if not _is_local(qualified_model):
            _log.info("keepalive.ignoring_non_local_pin", model=qualified_model)
            return True
        async with self._lock:
            newly_pinned = qualified_model not in self._pinned
            self._pinned.add(qualified_model)
        if newly_pinned:
            _log.info("keepalive.pinned", model=qualified_model, count=len(self._pinned))
        return newly_pinned

    async def unpin(self, qualified_model: str) -> bool:
        """Remove ``qualified_model`` from the pinned set.

        Returns ``True`` if a pin was removed, ``False`` if it wasn't
        pinned.  We don't actively evict the model from VRAM here — that's
        :meth:`OllamaBackend.unload_model`, exposed via a separate tool.
        """
        async with self._lock:
            was_pinned = qualified_model in self._pinned
            self._pinned.discard(qualified_model)
        if was_pinned:
            _log.info("keepalive.unpinned", model=qualified_model, count=len(self._pinned))
        return was_pinned

    def pinned(self) -> list[str]:
        """Snapshot of currently pinned models."""
        return sorted(self._pinned)

    # ------------------------------------------------------------------
    # Heartbeat loop
    # ------------------------------------------------------------------

    async def _loop(self) -> None:
        while True:
            try:
                await asyncio.sleep(self._interval)
            except asyncio.CancelledError:
                raise
            try:
                await self._heartbeat_all()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                _log.warning("keepalive.loop_error", error=str(exc))

    async def _heartbeat_all(self) -> None:
        async with self._lock:
            pinned_snapshot = list(self._pinned)
        if not pinned_snapshot:
            return
        # Fan out heartbeats concurrently — even large pin sets finish in
        # ~one Ollama round-trip's worth of time.
        results = await asyncio.gather(
            *(self._heartbeat_one(m) for m in pinned_snapshot),
            return_exceptions=True,
        )
        for model, result in zip(pinned_snapshot, results, strict=True):
            if isinstance(result, BaseException):
                _log.debug("keepalive.heartbeat_failed", model=model, error=str(result))

    async def _heartbeat_one(self, qualified_model: str) -> None:
        backend = self._registry.get_for_model(qualified_model)
        if backend is None:
            return
        req = GenerationRequest(
            model=qualified_model,
            messages=[Message(role="user", content=".")],
            temperature=0.0,
            max_tokens=1,
            # ``metadata`` is a hint for downstream — the trace's tags will
            # include "keepalive" via the wrapping scope (added when we
            # integrate this with server startup).
            metadata={"nexus.internal.keepalive": True},
        )
        await _generate_quietly(backend, req)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


_LOCAL_PROVIDERS: set[str] = {"ollama", "lmstudio", "llamacpp", "vllm", "mlx"}


def _is_local(qualified_model: str) -> bool:
    provider = qualified_model.split("/", 1)[0] if "/" in qualified_model else ""
    return provider in _LOCAL_PROVIDERS


async def _generate_quietly(backend: BaseBackend, req: GenerationRequest) -> None:
    """Call ``backend.generate(req)`` and swallow any error.

    The heartbeat is best-effort; a transient failure just means the model
    might unload sooner.  Silent so we don't spam warnings when a user's
    Ollama process is legitimately stopped.
    """
    try:
        await backend.generate(req)
    except Exception as exc:  # noqa: BLE001
        _log.debug(
            "keepalive.generate_failed",
            backend=backend.name,
            model=req.model,
            error=str(exc)[:200],
        )


# The manager needs OllamaBackend imported to enforce type semantics at
# static-analysis time even if we don't reference it at runtime.
_ = OllamaBackend
