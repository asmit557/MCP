"""MCP server bootstrap.

The :class:`NexusApp` class is the application object.  It owns:

* the loaded :class:`NexusConfig`
* the :class:`TracesDB` handle
* the :class:`BackendRegistry`, :class:`RulesRouter`, :class:`CacheManager`,
  :class:`RouterPipeline`, :class:`StructuredOutputPipeline` — every runtime
  subsystem is an attribute so tools can reach into them via closure.
* the :class:`FastMCP` server instance

Tools live in ``nexus.tools`` and are registered from a single ``register_all``
call.  Each tool wraps in :func:`nexus.observability.trace` for observability;
their handlers reference ``app`` by closure to reach subsystems.

Startup / shutdown are async and separated from ``.run()`` so tests can spin
up an app in-memory (init DB + subsystems, call tools directly) without ever
touching a real MCP transport.
"""

from __future__ import annotations

import asyncio
import sys
from typing import TYPE_CHECKING

import anyio
import structlog
from mcp.server.fastmcp import FastMCP

from nexus import __version__
from nexus.backends.registry import BackendRegistry
from nexus.cache.manager import CacheManager
from nexus.cache.semantic import SemanticCache
from nexus.config import (
    NexusConfig,
    ensure_data_dirs,
    load_config,
)
from nexus.observability import (
    TracesDB,
    configure_logging,
    set_traces_db,
)
from nexus.embeddings.service import EmbeddingService
from nexus.executor.bulk import BulkExecutor
from nexus.guardrails.pipeline import GuardrailPipeline
from nexus.memory.compression import ContextCompressor
from nexus.memory.session import SessionStore
from nexus.memory.store import MemoryStore
from nexus.agents.multi import DebateOrchestrator, DelegateAgent
from nexus.agents.sandbox import CodeExecutor
from nexus.agents.sql import SQLAgent, SQLAgentError
from nexus.agents.web import DuckDuckGoBackend, PageFetcher, ResearchAgent
from nexus.kg import KGService
from nexus.multimodal import (
    ImageGenerationService,
    OCRService,
    TranscriptionService,
    VisionService,
)
from nexus.firewall import FirewallService
from nexus.personas import PersonaService
from nexus.rag.service import RAGService
from nexus.scheduler import Scheduler
from nexus.router.base import Router
from nexus.router.cascade import CascadePipeline
from nexus.router.estimator import CognitiveLoadEstimator
from nexus.router.pipeline import RouterPipeline
from nexus.router.privacy_budget import PrivacyBudget, build_from_config as _build_privacy_budget
from nexus.router.rules import RulesRouter
from nexus.structured.pipeline import StructuredOutputPipeline
from nexus.bridges import BridgeManager
from nexus.chatlog import ChatLogService
from nexus.costs import CostLedger
from nexus.inbox import InboxService
from nexus.notifications import NotificationService
from nexus.vault import SecretVault
from nexus.workspaces import WorkspaceService

if TYPE_CHECKING:
    import uvicorn

_log = structlog.get_logger(__name__)


class NexusApp:
    """The Nexus MCP server, bundled with the subsystems it owns.

    Typical use::

        cfg = load_config()
        app = NexusApp(cfg)
        app.run()

    For tests::

        app = NexusApp(cfg)
        await app.startup()
        result = await app.pipeline.run("...")
        await app.shutdown()
    """

    def __init__(self, config: NexusConfig | None = None) -> None:
        self.config: NexusConfig = config or load_config()
        # Name shown in Claude's tool UI ("nexus (Local server)").
        self.mcp: FastMCP = FastMCP("nexus")

        # Subsystems — populated during startup().  Typed as Optional so
        # ``mypy`` catches any attempt to use them before init.
        self.traces_db: TracesDB | None = None
        self.registry: BackendRegistry | None = None
        self.rules_router: RulesRouter | None = None
        self.router: Router | None = None
        self.embeddings: EmbeddingService | None = None
        self.estimator: CognitiveLoadEstimator | None = None
        self.cache: CacheManager | None = None
        self.pipeline: RouterPipeline | None = None
        self.structured: StructuredOutputPipeline | None = None
        self.cascade: CascadePipeline | None = None
        self.executor: BulkExecutor | None = None
        self.guardrails: GuardrailPipeline | None = None
        self.privacy_budget: PrivacyBudget | None = None
        self.memory: MemoryStore | None = None
        self.sessions: SessionStore | None = None
        self.compressor: ContextCompressor | None = None
        self.rag: RAGService | None = None
        self.sql: SQLAgent | None = None
        self.sandbox: CodeExecutor | None = None
        self.delegate: DelegateAgent | None = None
        self.scheduler: Scheduler | None = None
        self.research: ResearchAgent | None = None
        self.vision: VisionService | None = None
        self.transcription: TranscriptionService | None = None
        self.ocr: OCRService | None = None
        self.imagegen: ImageGenerationService | None = None
        self.kg: KGService | None = None
        self.personas: PersonaService | None = None
        self.firewall: FirewallService | None = None

        # Personal-productivity subsystems (opt-in via config).
        self.workspaces: WorkspaceService | None = None
        self.inbox: InboxService | None = None
        self.chatlog: ChatLogService | None = None
        self.vault: SecretVault | None = None
        self.notifications: NotificationService | None = None
        self.costs: CostLedger | None = None
        self.bridges: BridgeManager | None = None

        # Dashboard state — a background uvicorn Server + its task handle.
        # Populated by startup() only if config.observability.dashboard.enabled.
        self._dashboard_server: uvicorn.Server | None = None  # type: ignore[name-defined]
        self._dashboard_task: asyncio.Task[None] | None = None

        self._started: bool = False

        # Tools must be registered before ``run_stdio_async`` starts (Claude
        # discovers them during MCP initialisation).  Doing it in __init__
        # keeps that ordering trivially correct.  The handlers close over
        # ``self`` — the subsystem attributes get populated by startup()
        # before Claude ever fires a tool call.
        self._register_tools()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def startup(self) -> None:
        """Initialise every subsystem the server depends on.  Idempotent."""
        if self._started:
            return

        # 1. Logging — first, so subsequent steps show up in the log.
        log_file = self.config.server.data_dir / "logs" / "nexus.log"
        configure_logging(self.config.server.log_level, log_file=log_file)

        _log.info(
            "nexus.starting",
            version=__version__,
            transport=self.config.server.transport,
            profile=self.config.server.tool_profile,
            data_dir=str(self.config.server.data_dir),
        )

        # 2. Data directories.
        ensure_data_dirs(self.config)

        # 3. Observability DB.
        db_path = self.config.server.data_dir / "nexus.db"
        self.traces_db = TracesDB(db_path)
        await self.traces_db.connect()
        set_traces_db(self.traces_db)

        # 4. Backend registry — instantiates enabled adapters, kicks off
        # health polling.
        self.registry = BackendRegistry(self.config)
        await self.registry.startup()

        # 5. Router + cache + pipelines.  These are cheap — no I/O.  Order
        # matters only for dependency: router before pipeline, cache before
        # pipeline, pipeline before structured.
        # Rules router — the only routing strategy Nexus ships with.
        # Semantic + bandit variants were removed as they need traffic
        # volume that solo users don't produce.
        self.rules_router = RulesRouter(self.config, self.registry)
        self.router = self.rules_router
        cacheable_predicate = self.rules_router.is_cacheable

        # Optional: semantic cache layer.  Only fires when config asks for
        # it — we lazy-init the embedding service off the semantic-cache
        # config's own ``embedding_model`` field.
        semantic_cache: SemanticCache | None = None
        if getattr(self.config.cache.semantic, "enabled", False):
            embedding_model = self.config.cache.semantic.embedding_model
            self.embeddings = EmbeddingService(self.registry, embedding_model)
            semantic_cache = SemanticCache(
                self.traces_db,
                self.embeddings,
                similarity_threshold=self.config.cache.semantic.similarity_threshold,
                ttl_hours=self.config.cache.semantic.ttl_hours,
            )
            try:
                await semantic_cache.startup()
            except Exception as exc:  # noqa: BLE001
                _log.warning(
                    "cache.semantic_startup_failed",
                    error=str(exc)[:200],
                    hint="continuing with exact cache only",
                )
                semantic_cache = None

        # Cognitive load estimator — always instantiated, always safe.
        # Heuristic works with zero deps; semantic layer activates
        # opportunistically when an embedding service is available.
        self.estimator = CognitiveLoadEstimator(embeddings=self.embeddings)
        try:
            await self.estimator.startup()
        except Exception as exc:  # noqa: BLE001
            _log.warning(
                "estimator.startup_failed",
                error=str(exc)[:200],
                hint="running in heuristic-only mode",
            )

        self.cache = CacheManager.from_config(
            self.traces_db, self.config.cache, semantic=semantic_cache
        )

        # Guardrails — built from ``config.guardrails``.  Empty config → an
        # empty pipeline that no-ops on every call.  The routing pipeline
        # checks ``is_empty()`` and skips the check entirely, so there's no
        # measurable overhead when guardrails aren't configured.
        # Privacy budget — built from config; returns None when disabled so
        # the pipeline skips the pre-route + post-record steps entirely.
        self.privacy_budget = _build_privacy_budget(
            self.traces_db, self.config.privacy_budget
        )
        if self.privacy_budget is not None:
            _log.info(
                "privacy_budget.ready",
                max_bytes=self.privacy_budget.max_bytes,
                on_exhaust=self.privacy_budget.on_exhaust,
                alert_thresholds=self.privacy_budget.alert_thresholds,
            )

        # ---- Two-phase pipeline + guardrails wiring ----
        # Constitutional AI needs a reference to the router pipeline for its
        # critique + revise calls, and the pipeline needs the guardrail
        # pipeline attached before its first ``run``.  Chicken-and-egg
        # broken by: (1) build pipeline without guardrails, (2) build
        # guardrails with pipeline in dependencies, (3) attach guardrails
        # back onto the pipeline via ``set_guardrails``.
        self.pipeline = RouterPipeline(
            self.router,
            self.registry,
            self.cache,
            cacheable_predicate=cacheable_predicate,
            privacy_budget=self.privacy_budget,
        )
        try:
            self.guardrails = GuardrailPipeline.from_config(
                self.config.guardrails,
                dependencies={
                    "registry": self.registry,
                    "pipeline": self.pipeline,
                },
            )
            _log.info(
                "guardrails.ready",
                input_rules=self.guardrails.input_rule_names,
                output_rules=self.guardrails.output_rule_names,
            )
        except Exception as exc:  # noqa: BLE001
            _log.warning(
                "guardrails.startup_failed",
                error=str(exc)[:200],
                hint="continuing with no guardrails",
            )
            self.guardrails = GuardrailPipeline()
        self.pipeline.set_guardrails(self.guardrails)
        self.structured = StructuredOutputPipeline(self.pipeline)

        # Speculative cascade — stateless composition over pipeline.
        # ``default_verifier=None`` means the cascade uses ``tiers[0]`` as
        # its judge if a caller doesn't specify one explicitly.
        self.cascade = CascadePipeline(self.pipeline, default_verifier=None)

        # Long-term memory.  Works with or without embeddings — degraded
        # retrieval mode when the embedding backend is unavailable (relevance
        # score falls back to 0; recency + importance still rank items).
        self.memory = MemoryStore(
            self.traces_db,
            self.embeddings,
            decay_rate=self.config.memory.decay_rate,
            retrieval_weights=self.config.memory.retrieval_weights,
        )
        try:
            await self.memory.startup()
        except Exception as exc:  # noqa: BLE001
            _log.warning(
                "memory.startup_failed",
                error=str(exc)[:200],
                hint="memory disabled until next startup",
            )
            self.memory = None

        # Session store — multi-turn conversation persistence.  Depends
        # on the pipeline (built above) for message generation.
        self.sessions = SessionStore(
            self.traces_db,
            self.pipeline,
        )

        # Context compressor — single-doc compression + long-doc Q&A.
        # Uses embeddings for ``focused`` mode when available; falls back
        # to ``map_reduce`` otherwise.
        self.compressor = ContextCompressor(
            self.pipeline,
            self.embeddings,
        )

        # RAG service — hybrid BM25 + dense retrieval over user collections.
        # Persists to the shared SQLite DB (schema v4 tables).  Vector
        # index defaults to in-memory; opt into LanceDB via
        # ``config.vectorstore.backend = "lancedb"`` to scale past the
        # ~100k-vector-per-collection ceiling.
        vs_cfg = self.config.vectorstore
        vs_path: str | None = vs_cfg.path
        if vs_cfg.backend == "lancedb" and vs_path is None:
            vs_path = str(self.config.server.data_dir / "vectors")
        self.rag = RAGService(
            self.traces_db,
            self.embeddings,
            self.pipeline,
            vectorstore_backend=vs_cfg.backend,
            vectorstore_path=vs_path,
        )

        # SQL agent — NL → SQL against local SQLite / CSV / Parquet
        # sources.  Prefers DuckDB when installed, falls back to stdlib
        # sqlite3 (limited to SQLite + CSV).  Sources are registered
        # explicitly by MCP tool calls; nothing is auto-attached.
        try:
            self.sql = SQLAgent(self.pipeline)
        except SQLAgentError as exc:
            _log.warning(
                "sql.disabled",
                error=str(exc)[:200],
                hint="install duckdb for full SQL agent support",
            )
            self.sql = None

        # Sandboxed code executor — per-session workdirs under the data
        # directory, subprocess backend by default.  Docker backend is
        # opt-in and requires the ``docker`` SDK + a running daemon.
        sandbox_root = self.config.server.data_dir / "sandboxes"
        self.sandbox = CodeExecutor(root_dir=sandbox_root)

        # Delegate agent — coordinator/workers/reducer orchestration.
        # Workers are registered by MCP tool calls; the agent is
        # otherwise stateless.  Debate orchestrations are built ad-hoc
        # per call, no persistent state, so they're not stored here.
        self.delegate = DelegateAgent(self.pipeline)

        # Persistent async scheduler — one-shot + cron jobs.  Handlers
        # are registered by callers (MCP tools + subsystems); the
        # dispatch loop wakes on new inserts or the next deadline.
        self.scheduler = Scheduler(self.traces_db)
        try:
            await self.scheduler.startup()
        except Exception as exc:  # noqa: BLE001
            _log.warning(
                "scheduler.startup_failed",
                error=str(exc)[:200],
                hint="scheduler disabled until next startup",
            )
            self.scheduler = None

        # Firewall (M5).  Rule engine over ``firewall_rules`` +
        # audit log in ``firewall_events``.  Built before the research
        # agent so we can hand it in as an enforcement point.
        self.firewall = FirewallService(self.traces_db)

        # Web research agent — DuckDuckGo HTML search by default (no
        # API key needed).  Callers can swap the backend for Brave / Serp
        # at construction time; here we pick the zero-config option and
        # let advanced users override via a follow-up API call.
        # The firewall is threaded in so every outbound URL passes
        # through ``check_url`` before ``PageFetcher.fetch``.
        self.research = ResearchAgent(
            self.pipeline,
            search_backend=DuckDuckGoBackend(),
            fetcher=PageFetcher(),
            firewall=self.firewall,
        )

        # Multimodal services (F14-F17).  Each is stateless and lazy —
        # a missing backend surfaces at first call, not at startup, so
        # partial provider setups still boot.
        self.vision = VisionService(
            self.pipeline,
            self.registry,
            preferred_cloud=self.config.media.vision_cloud_model,
            preferred_local=self.config.media.vision_local_model,
        )
        self.transcription = TranscriptionService(self.registry)
        self.ocr = OCRService(vision=self.vision)
        self.imagegen = ImageGenerationService(self.registry)

        # Knowledge graph (F19-F22) — persisted to schema v6 tables.
        # LLM extraction uses the shared pipeline so guardrails + cost
        # tracking apply.  Graph traversal via recursive CTEs; no
        # dedicated graph engine required at M4 scale.
        self.kg = KGService(self.traces_db, self.pipeline)

        # Personas (M5).  Versioned prompt-persona library — seeds the
        # built-in curator/reviewer set on first startup, dedups by name
        # on subsequent boots.
        self.personas = PersonaService(self.traces_db)
        try:
            await self.personas.startup()
        except Exception as exc:  # noqa: BLE001
            _log.warning(
                "personas.startup_failed",
                error=str(exc)[:200],
                hint="personas disabled until next startup",
            )
            self.personas = None

        # Vault — encrypted secret storage.  Started FIRST among personal
        # subsystems so its values are registered for redaction before
        # anything else can accidentally log them.
        if self.config.vault.enabled:
            try:
                self.vault = SecretVault(
                    self.traces_db,
                    backend=self.config.vault.backend,
                    data_dir=str(self.config.server.data_dir),
                )
                await self.vault.startup()
                if self.config.vault.redact_from_traces:
                    from nexus.observability.redaction import (
                        register_secret_value,
                        unregister_secret_value,
                    )

                    # Prime the redaction set with anything already stored.
                    for _name, raw in (await self.vault.snapshot_values()).items():
                        register_secret_value(raw)

                    # Keep it in sync on every future set / delete.
                    def _vault_change(op: str, name: str, value: str | None) -> None:
                        if op == "set" and value:
                            register_secret_value(value)
                        elif op == "delete" and value is not None:
                            unregister_secret_value(value)

                    self.vault.on_change(_vault_change)
            except Exception as exc:  # noqa: BLE001
                _log.warning(
                    "vault.startup_failed",
                    error=str(exc)[:200],
                    hint="vault disabled until next startup",
                )
                self.vault = None

        # Workspaces — RAG-backed folder indexes (Phase 1 growth surface).
        # Opt-in via config; a broken start is non-fatal.
        if self.config.workspaces.enabled and self.rag is not None:
            try:
                self.workspaces = WorkspaceService(
                    self.traces_db,
                    self.rag,
                    watch=self.config.workspaces.watch,
                    max_file_size_kb=self.config.workspaces.max_file_size_kb,
                    ignore_patterns=self.config.workspaces.ignore_patterns,
                )
                await self.workspaces.startup()
            except Exception as exc:  # noqa: BLE001
                _log.warning(
                    "workspaces.startup_failed",
                    error=str(exc)[:200],
                    hint="workspaces disabled until next startup",
                )
                self.workspaces = None

        # Inbox — personal knowledge dump for URLs / PDFs / snippets /
        # screenshots.  Uses its own PageFetcher (independent of the
        # research agent) and the shared OCR service.  Optional
        # background watchers pull in screenshots + clipboard content
        # automatically when the config flags are set.
        if self.config.inbox.enabled and self.rag is not None:
            try:
                inbox_fetcher = PageFetcher()
                self.inbox = InboxService(
                    self.traces_db,
                    self.rag,
                    page_fetcher=inbox_fetcher,
                    ocr=self.ocr,
                    watch_screenshots=self.config.inbox.watch_screenshots,
                    screenshot_dirs=self.config.inbox.screenshot_dirs,
                    watch_clipboard=self.config.inbox.watch_clipboard,
                    clipboard_poll_seconds=self.config.inbox.clipboard_poll_seconds,
                )
                await self.inbox.startup()
            except Exception as exc:  # noqa: BLE001
                _log.warning(
                    "inbox.startup_failed",
                    error=str(exc)[:200],
                    hint="inbox disabled until next startup",
                )
                self.inbox = None

        # Chat log recall — indexes exported Claude / ChatGPT conversation
        # JSONs into a reserved RAG collection so ``recall("what did we
        # decide about X?")`` works across every past chat.
        if self.config.chatlog.enabled and self.rag is not None:
            try:
                self.chatlog = ChatLogService(
                    self.traces_db,
                    self.rag,
                    import_dir=self.config.chatlog.claude_data_path,
                )
                await self.chatlog.startup()
            except Exception as exc:  # noqa: BLE001
                _log.warning(
                    "chatlog.startup_failed",
                    error=str(exc)[:200],
                    hint="chatlog disabled until next startup",
                )
                self.chatlog = None

        # Cost ledger — unified spend rollup across Nexus-internal calls
        # and externally imported provider usage.  Uses the vault (when
        # enabled) to read admin API keys for API-based imports.
        if self.config.costs.enabled:
            try:
                self.costs = CostLedger(
                    self.traces_db,
                    vault=self.vault,
                    anthropic_env=self.config.costs.anthropic_api_key_env,
                    openai_env=self.config.costs.openai_api_key_env,
                )
                await self.costs.startup()
            except Exception as exc:  # noqa: BLE001
                _log.warning(
                    "costs.startup_failed",
                    error=str(exc)[:200],
                    hint="costs disabled until next startup",
                )
                self.costs = None

        # Bridges — spawn upstream MCP servers (calendar, mail, browser…)
        # and proxy their tools locally under ``bridge_<name>_<tool>``.
        # Started AFTER the firewall so proxied calls get filtered.
        if self.config.bridges.enabled and self.config.bridges.upstream_servers:
            try:
                self.bridges = BridgeManager(
                    self.mcp,
                    list(self.config.bridges.upstream_servers),
                    firewall=self.firewall,
                )
                await self.bridges.startup()
            except Exception as exc:  # noqa: BLE001
                _log.warning(
                    "bridges.startup_failed",
                    error=str(exc)[:200],
                    hint="bridges disabled until next startup",
                )
                self.bridges = None

        # Notifications — registers a ``notification`` handler on the
        # scheduler so ``remind("in 30 minutes", "check deploy")`` becomes
        # a persistent, restart-safe reminder.
        if self.config.notifications.enabled and self.scheduler is not None:
            try:
                self.notifications = NotificationService(
                    self.scheduler,
                    channel=self.config.notifications.channel,
                    webhook_url=self.config.notifications.webhook_url,
                )
                await self.notifications.startup()
            except Exception as exc:  # noqa: BLE001
                _log.warning(
                    "notifications.startup_failed",
                    error=str(exc)[:200],
                    hint="notifications disabled until next startup",
                )
                self.notifications = None

        # Bulk executor.  On startup we sweep any ``running`` jobs from a
        # prior process into ``paused`` state — user must explicitly resume.
        self.executor = BulkExecutor(self.traces_db, self.pipeline)
        try:
            await self.executor.recover_crashed_jobs()
        except Exception as exc:  # noqa: BLE001
            _log.warning(
                "executor.recovery_failed",
                error=str(exc)[:200],
                hint="stale jobs may show 'running' until manual pause",
            )

        # 6. Optional dashboard.  Starts as a background asyncio task so it
        # runs concurrently with the stdio MCP loop in the same event loop.
        await self._start_dashboard_if_enabled()

        self._started = True
        _log.info(
            "nexus.started",
            backends=[b.name for b in self.registry.enabled_backends()],
            healthy_backends=[b.name for b in self.registry.healthy_backends()],
            dashboard=self._dashboard_task is not None,
        )

    async def shutdown(self) -> None:
        """Cleanly close everything opened by :meth:`startup`."""
        if not self._started:
            return
        _log.info("nexus.stopping")

        # Stop dashboard first so it stops serving requests that would poke
        # subsystems we're about to tear down.
        await self._stop_dashboard()

        # Cancel in-flight bulk jobs (they'll pick up on next startup).
        if self.executor is not None:
            try:
                await self.executor.shutdown()
            except Exception as exc:  # noqa: BLE001
                _log.warning("executor.shutdown_failed", error=str(exc))

        # Stop scheduler background task so it doesn't touch the DB after
        # we close it below.  Any waiters resolve with ``CANCELLED`` /
        # ``TimeoutError``.
        if self.scheduler is not None:
            try:
                await self.scheduler.shutdown()
            except Exception as exc:  # noqa: BLE001
                _log.warning("scheduler.shutdown_failed", error=str(exc))

        # Stop filesystem watchers before the DB closes — the watcher
        # thread could otherwise fire a callback into a closed connection.
        if self.workspaces is not None:
            try:
                await self.workspaces.shutdown()
            except Exception as exc:  # noqa: BLE001
                _log.warning("workspaces.shutdown_failed", error=str(exc))
        if self.inbox is not None:
            try:
                await self.inbox.shutdown()
            except Exception as exc:  # noqa: BLE001
                _log.warning("inbox.shutdown_failed", error=str(exc))
        if self.bridges is not None:
            try:
                await self.bridges.shutdown()
            except Exception as exc:  # noqa: BLE001
                _log.warning("bridges.shutdown_failed", error=str(exc))

        # Reverse startup order.
        if self.registry is not None:
            try:
                await self.registry.shutdown()
            except Exception as exc:  # noqa: BLE001
                _log.warning("registry.close_failed", error=str(exc))
        if self.traces_db is not None:
            try:
                await self.traces_db.close()
            except Exception as exc:  # noqa: BLE001
                _log.warning("db.close_failed", error=str(exc))
        set_traces_db(None)

        # Clear references so a stale accessor at tool-registration time
        # doesn't accidentally hold onto a closed handle.
        self.pipeline = None
        self.structured = None
        self.cascade = None
        self.cache = None
        self.executor = None
        self.guardrails = None
        self.privacy_budget = None
        self.memory = None
        self.sessions = None
        self.compressor = None
        if self.sql is not None:
            try:
                self.sql.close()
            except Exception as exc:  # noqa: BLE001
                _log.warning("sql.close_failed", error=str(exc))
        if self.sandbox is not None:
            try:
                self.sandbox.close()
            except Exception as exc:  # noqa: BLE001
                _log.warning("sandbox.close_failed", error=str(exc))
        self.rag = None
        self.sql = None
        self.sandbox = None
        self.delegate = None
        self.scheduler = None
        self.research = None
        self.vision = None
        self.transcription = None
        self.ocr = None
        self.imagegen = None
        self.kg = None
        self.personas = None
        self.firewall = None
        self.workspaces = None
        self.inbox = None
        self.chatlog = None
        self.vault = None
        self.notifications = None
        self.costs = None
        self.bridges = None
        self.router = None
        self.rules_router = None
        self.estimator = None
        self.embeddings = None
        self.registry = None
        self.traces_db = None

        self._started = False
        _log.info("nexus.stopped")

    # ------------------------------------------------------------------
    # Entry points
    # ------------------------------------------------------------------

    def run(self) -> None:
        """Blocking entry point — chooses transport based on config."""
        transport = self.config.server.transport
        if transport == "stdio":
            anyio.run(self._serve_stdio)
        elif transport == "http":
            print(
                "HTTP transport is not implemented yet (Milestone 1). "
                "Use `transport: stdio` for now.",
                file=sys.stderr,
            )
            raise SystemExit(2)
        elif transport == "both":
            print(
                "`transport: both` requires M1 HTTP support. Use `stdio` for now.",
                file=sys.stderr,
            )
            raise SystemExit(2)
        else:
            raise ValueError(f"Unknown transport: {transport!r}")

    async def _serve_stdio(self) -> None:
        """Async wrapper: startup → MCP stdio loop → shutdown."""
        await self.startup()
        try:
            await self.mcp.run_stdio_async()
        finally:
            await self.shutdown()

    # ------------------------------------------------------------------
    # Tool registration
    # ------------------------------------------------------------------

    def _register_tools(self) -> None:
        """Register the tools appropriate for this config's ``tool_profile``.

        Delegates to :mod:`nexus.tools`, which fans out per category.  Filtering
        by profile happens inside the individual register() modules —
        M1 registers everything regardless of profile; profile-aware filtering
        lands with the tool inventory growth in M4.
        """
        from nexus.tools import register_all

        register_all(self.mcp, self)

    # ------------------------------------------------------------------
    # Dashboard background task
    # ------------------------------------------------------------------

    async def _start_dashboard_if_enabled(self) -> None:
        """Boot the dashboard as an asyncio task if enabled in config.

        We spawn uvicorn's async serve loop, capturing its ``Server`` handle
        so :meth:`_stop_dashboard` can signal a graceful shutdown.  A crash
        during startup logs a warning but does not fail the whole server —
        the dashboard is a non-critical convenience.

        Before invoking uvicorn we pre-flight the port with a throwaway socket
        bind.  This matters for stdio transport: MCP uses stdout for JSON-RPC,
        and a uvicorn bind failure mid-startup has been observed to cascade
        into the anyio task group that runs the MCP loop, killing the whole
        process before Claude Desktop finishes its handshake.  A clean skip is
        strictly better than a partial start.
        """
        dashboard_cfg = self.config.observability.dashboard
        if not dashboard_cfg.enabled:
            _log.debug("dashboard.disabled_by_config")
            return

        # Pre-flight the port.  If it's taken, skip the dashboard entirely
        # instead of letting uvicorn crash the event loop.
        import socket as _socket

        probe = _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM)
        try:
            probe.setsockopt(_socket.SOL_SOCKET, _socket.SO_REUSEADDR, 1)
            probe.bind(("127.0.0.1", dashboard_cfg.port))
        except OSError as exc:
            _log.warning(
                "dashboard.port_in_use",
                port=dashboard_cfg.port,
                error=str(exc),
                hint=(
                    "another Nexus (or unrelated) process is already "
                    "listening on this port; dashboard skipped for this run"
                ),
            )
            probe.close()
            return
        finally:
            probe.close()

        try:
            import uvicorn as _uvicorn  # heavy import — do it here, not top-of-file
        except Exception as exc:  # noqa: BLE001
            _log.warning("dashboard.uvicorn_missing", error=str(exc))
            return

        try:
            from nexus.dashboard import create_dashboard_app
        except Exception as exc:  # noqa: BLE001
            _log.warning("dashboard.import_failed", error=str(exc))
            return

        try:
            fastapi_app = create_dashboard_app(self)
        except Exception as exc:  # noqa: BLE001
            _log.warning("dashboard.build_failed", error=str(exc))
            return

        # Suppress uvicorn's own logging config — our structlog setup already
        # captures stdlib logging.  ``log_config=None`` keeps uvicorn from
        # replacing our handlers with its own.
        config = _uvicorn.Config(
            app=fastapi_app,
            host="127.0.0.1",  # loopback only — no accidental network exposure
            port=dashboard_cfg.port,
            log_config=None,
            access_log=False,     # noisy on every / poll
            lifespan="off",       # we manage lifecycle ourselves
        )
        self._dashboard_server = _uvicorn.Server(config)

        async def _run() -> None:
            # Belt-and-braces: even after the pre-flight, catch every
            # BaseException here so a background failure never escapes into
            # the MCP task group.
            try:
                assert self._dashboard_server is not None
                await self._dashboard_server.serve()
            except BaseException as exc:  # noqa: BLE001
                _log.warning(
                    "dashboard.crashed",
                    error=str(exc),
                    error_type=type(exc).__name__,
                )

        self._dashboard_task = asyncio.create_task(_run(), name="nexus.dashboard")
        _log.info(
            "dashboard.started",
            url=f"http://127.0.0.1:{dashboard_cfg.port}",
        )

    async def _stop_dashboard(self) -> None:
        """Signal the uvicorn server to exit and await its task."""
        if self._dashboard_server is None:
            return
        # uvicorn's canonical shutdown signal — the serve() loop checks this
        # flag each iteration and exits cleanly.
        self._dashboard_server.should_exit = True
        if self._dashboard_task is not None:
            try:
                await asyncio.wait_for(self._dashboard_task, timeout=5.0)
            except asyncio.TimeoutError:
                _log.warning("dashboard.shutdown_timeout")
                self._dashboard_task.cancel()
                try:
                    await self._dashboard_task
                except (asyncio.CancelledError, Exception):  # noqa: BLE001
                    pass
        self._dashboard_task = None
        self._dashboard_server = None
        _log.info("dashboard.stopped")
