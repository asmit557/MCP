"""Backend registry — discovery, health polling, priority-ordered lookup.

The registry is the single place that knows which backends exist for this
process.  Everything upstream (router, tools, dashboard) talks to it via
lookup methods, never by instantiating adapters directly.  That way:

* Adding a provider = one line in :data:`_ADAPTER_CLASSES` plus a new adapter
  file.  No other file changes.
* Health checks happen in one background task, not scattered across
  subsystems.  The router reads cached health state instead of pinging on
  every route decision.
* Shutdown is a single ``await registry.shutdown()`` that closes every
  adapter's HTTP client + cancels the health loop.

State on the registry:

* ``_backends``      — instantiated adapters, keyed by provider slug.
* ``_health``        — most recent :class:`HealthStatus` per backend.
* ``_model_catalog`` — merged :class:`ModelInfo` list across all backends.
"""

from __future__ import annotations

import asyncio
from typing import Any

import structlog

from nexus.backends.anthropic import AnthropicBackend
from nexus.backends.base import BaseBackend, HealthStatus, ModelInfo
from nexus.backends.cohere import CohereBackend
from nexus.backends.deepseek import DeepSeekBackend
from nexus.backends.fireworks import FireworksBackend
from nexus.backends.gemini import GeminiBackend
from nexus.backends.groq import GroqBackend
from nexus.backends.llamacpp import LlamaCppBackend
from nexus.backends.lmstudio import LMStudioBackend
from nexus.backends.mistral import MistralBackend
from nexus.backends.ollama import OllamaBackend
from nexus.backends.openai import OpenAIBackend
from nexus.backends.openrouter import OpenRouterBackend
from nexus.backends.together import TogetherBackend
from nexus.backends.vllm import VLLMBackend
from nexus.observability.tracing import utcnow

_log = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Mapping from provider slug → concrete adapter class.
#
# Adding a provider means:
#   1. Write ``backends/<slug>.py`` with a subclass of BaseBackend or
#      OpenAICompatibleBackend.
#   2. Add one line here.
#   3. Add its config field in ``config/schema.py`` (already done for M1+).
#
# Nothing else in the codebase needs to change.
# ---------------------------------------------------------------------------

_ADAPTER_CLASSES: dict[str, type[BaseBackend]] = {
    # Local runtimes
    "ollama": OllamaBackend,
    "lmstudio": LMStudioBackend,
    "llamacpp": LlamaCppBackend,
    "vllm": VLLMBackend,
    # Cloud providers
    "openai": OpenAIBackend,
    "anthropic": AnthropicBackend,
    "groq": GroqBackend,
    "together": TogetherBackend,
    "fireworks": FireworksBackend,
    "deepseek": DeepSeekBackend,
    "gemini": GeminiBackend,
    "openrouter": OpenRouterBackend,
    "mistral": MistralBackend,
    "cohere": CohereBackend,
    # MLX (Apple Silicon) — deferred; no stable OpenAI-compat server upstream.
}


# ---------------------------------------------------------------------------
# The registry
# ---------------------------------------------------------------------------


class BackendRegistry:
    """Owns every backend adapter for this process.

    Lifecycle::

        registry = BackendRegistry(config)
        await registry.startup()   # instantiate adapters + first health probe + poll loop
        # ...
        await registry.shutdown()  # cancel poll + close all HTTP clients

    Not thread-safe; single event loop per process.
    """

    # How often to re-poll every backend's health, in seconds.  30 s
    # balances "user sees Ollama restart within a reasonable window" vs
    # "we're not hammering every provider needlessly".  Individual health
    # checks are ~5 s HEAD-style requests, so worst case a poll cycle
    # costs ~one adapter-limit of concurrent short requests.
    HEALTH_INTERVAL_SECONDS: int = 30

    def __init__(self, config: Any) -> None:
        # config: nexus.config.NexusConfig — typed as Any to avoid a schema
        # import that would ping-pong through this file at wire-up time.
        self._config = config
        self._backends: dict[str, BaseBackend] = {}
        self._health: dict[str, HealthStatus] = {}
        self._model_catalog: list[ModelInfo] = []
        self._catalog_updated_at = utcnow()
        self._health_task: asyncio.Task[None] | None = None
        self._health_lock = asyncio.Lock()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def startup(self) -> None:
        """Instantiate every enabled backend + kick off the health poller."""
        for slug, adapter_cls in _ADAPTER_CLASSES.items():
            cfg = getattr(self._config.backends, slug, None)
            if cfg is None:
                _log.debug("registry.no_config_field", backend=slug)
                continue
            if not cfg.enabled:
                _log.debug("registry.skipped_disabled", backend=slug)
                continue
            try:
                self._backends[slug] = adapter_cls(cfg)
                _log.info("registry.backend_registered", backend=slug, kind=adapter_cls.kind)
            except Exception as exc:  # noqa: BLE001
                _log.error(
                    "registry.backend_construct_failed",
                    backend=slug,
                    error=str(exc),
                )

        # First health probe is inline so the initial ``registry.healthy()``
        # snapshot is correct before any tool runs.
        await self._refresh_health()

        # Poll in the background thereafter.  A dedicated task means the
        # health cadence is decoupled from request traffic.
        self._health_task = asyncio.create_task(
            self._health_loop(), name="nexus.registry.health_loop"
        )

    async def shutdown(self) -> None:
        """Cancel the health loop, close every HTTP client."""
        if self._health_task is not None:
            self._health_task.cancel()
            try:
                await self._health_task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
            self._health_task = None

        # Fan out close() calls concurrently so a slow provider doesn't stall
        # the whole shutdown.
        await asyncio.gather(
            *(self._safe_close(b) for b in self._backends.values()),
            return_exceptions=True,
        )
        self._backends.clear()
        self._health.clear()
        self._model_catalog = []

    @staticmethod
    async def _safe_close(backend: BaseBackend) -> None:
        try:
            await backend.close()
        except Exception as exc:  # noqa: BLE001
            _log.warning("registry.close_failed", backend=backend.name, error=str(exc))

    # ------------------------------------------------------------------
    # Health polling
    # ------------------------------------------------------------------

    async def _health_loop(self) -> None:
        """Refresh every backend's health every :attr:`HEALTH_INTERVAL_SECONDS`.

        Sleeps first, so callers don't get a double-refresh on startup (we
        already ran one inline in :meth:`startup`).
        """
        while True:
            try:
                await asyncio.sleep(self.HEALTH_INTERVAL_SECONDS)
            except asyncio.CancelledError:
                raise
            try:
                await self._refresh_health()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                _log.warning("registry.health_loop_error", error=str(exc))

    async def _refresh_health(self) -> None:
        """Fan out health probes concurrently, store results."""
        if not self._backends:
            return
        async with self._health_lock:
            names = list(self._backends.keys())
            probes = [self._backends[n].health() for n in names]
            results = await asyncio.gather(*probes, return_exceptions=True)
            for name, result in zip(names, results, strict=True):
                if isinstance(result, BaseException):
                    self._health[name] = HealthStatus(
                        backend=name,
                        reachable=False,
                        error=str(result)[:200],
                        checked_at=utcnow(),
                    )
                else:
                    self._health[name] = result
        _log.debug(
            "registry.health_refreshed",
            reachable=sum(1 for h in self._health.values() if h.reachable),
            total=len(self._health),
        )

    # ------------------------------------------------------------------
    # Lookup
    # ------------------------------------------------------------------

    def get(self, slug: str) -> BaseBackend | None:
        """Return the backend for a provider slug, or ``None`` if disabled/missing."""
        return self._backends.get(slug)

    def get_for_model(self, qualified_model: str) -> BaseBackend | None:
        """Resolve ``"ollama/llama3.1:8b"`` → the Ollama adapter, or ``None``.

        Returns ``None`` if the qualified string is malformed *or* the
        corresponding backend is disabled — callers must handle both by
        falling back down the router's chain.
        """
        if "/" not in qualified_model:
            _log.warning("registry.model_missing_prefix", model=qualified_model)
            return None
        provider = qualified_model.split("/", 1)[0]
        return self._backends.get(provider)

    def enabled_backends(self) -> list[BaseBackend]:
        """All enabled backends, ordered by config priority (high → low)."""
        return sorted(
            self._backends.values(),
            key=lambda b: getattr(b.config, "priority", 5),
            reverse=True,
        )

    def healthy_backends(self) -> list[BaseBackend]:
        """Enabled AND currently reachable, priority-ordered."""
        return [
            b
            for b in self.enabled_backends()
            if (h := self._health.get(b.name)) is not None and h.reachable
        ]

    def health_map(self) -> dict[str, HealthStatus]:
        """Snapshot of the current per-backend health."""
        return dict(self._health)

    # ------------------------------------------------------------------
    # Model catalogue
    # ------------------------------------------------------------------

    async def refresh_model_catalog(self) -> list[ModelInfo]:
        """Ask every backend for its model list and merge.

        Failures on individual backends don't fail the whole refresh — they
        just leave that provider's slice empty.  This matters when one
        cloud provider is having a bad day; the local Ollama catalogue
        should still surface.
        """
        if not self._backends:
            self._model_catalog = []
            return []

        names = list(self._backends.keys())
        probes = [self._backends[n].list_models() for n in names]
        results = await asyncio.gather(*probes, return_exceptions=True)

        catalog: list[ModelInfo] = []
        for name, result in zip(names, results, strict=True):
            if isinstance(result, BaseException):
                _log.warning(
                    "registry.list_models_failed",
                    backend=name,
                    error=str(result)[:200],
                )
                continue
            catalog.extend(result)

        self._model_catalog = catalog
        self._catalog_updated_at = utcnow()
        _log.info(
            "registry.model_catalog_refreshed",
            total_models=len(catalog),
            backends_scanned=len(names),
        )
        return catalog

    def cached_model_catalog(self) -> list[ModelInfo]:
        """Return the last-refreshed catalogue without touching the network."""
        return list(self._model_catalog)

    def find_models(
        self,
        *,
        capability: str | None = None,
        family: str | None = None,
        max_size_gb: float | None = None,
    ) -> list[ModelInfo]:
        """Filter the cached catalogue by capability / family / size.

        Small helper the router uses to shortlist candidates before scoring.
        Doesn't refresh — callers who need fresh data call
        :meth:`refresh_model_catalog` first.
        """
        out = self._model_catalog
        if capability == "vision":
            out = [m for m in out if m.supports_vision]
        elif capability == "tools":
            out = [m for m in out if m.supports_tools]
        elif capability == "embeddings":
            out = [m for m in out if m.supports_embeddings]
        if family:
            out = [m for m in out if (m.family or "").lower() == family.lower()]
        if max_size_gb is not None:
            cutoff = int(max_size_gb * 1_073_741_824)
            out = [m for m in out if (m.size_bytes or 0) <= cutoff]
        return list(out)
