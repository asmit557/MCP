"""Pydantic-settings schema for the entire Nexus configuration.

This is the single source of truth for what a valid ``nexus.yaml`` looks like.
Every field has a default so an empty YAML (or no YAML at all) yields a
usable configuration.  The loader combines four sources with the following
priority (highest first):

1. Constructor kwargs (``NexusConfig(server={...})``) — mostly for tests.
2. Environment variables (``NEXUS_SERVER__HTTP_PORT=9000``).
3. ``.env`` file (loaded via ``python-dotenv``).
4. YAML file (``~/.nexus/config/nexus.yaml``).

API keys are the exception: they are **only** loaded from env vars, never
from YAML.  Backends declare ``api_key_env: "OPENAI_API_KEY"`` — the name of
the env var — and read the actual secret at connection time.

Future-milestone configs (guardrails, memory, RAG, sandbox, media,
privacy budget) are modelled here as stub sections so
the YAML shape is stable and users who set them today do not get validation
errors.  Their *consumers* activate in later milestones.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from nexus.config.defaults import DEFAULT_DATA_DIR, DEFAULT_ENV_FILE


# =============================================================================
# Server
# =============================================================================

TransportMode = Literal["stdio", "http", "both"]
LogLevel = Literal["debug", "info", "warning", "error"]
ToolProfile = Literal["minimal", "standard", "full", "all"]


class ServerConfig(BaseModel):
    """MCP server behaviour + on-disk data location."""

    transport: TransportMode = "stdio"
    """How Claude reaches Nexus.  ``stdio`` is the default (works with Claude
    Desktop out of the box).  ``http`` exposes MCP over SSE for remote or
    federated deployments.  ``both`` runs the two side-by-side."""

    http_port: int = Field(8765, ge=1, le=65535)
    """Port for the HTTP MCP transport *and* the dashboard.  They share
    because Claude Desktop rarely uses HTTP transport in practice, so the
    port is available for the dashboard when it does."""

    log_level: LogLevel = "info"
    tool_profile: ToolProfile = "standard"
    """Controls which subset of the ~130 available tools is exposed.
    ``minimal`` = router/memory/query only; ``all`` = every experimental."""

    data_dir: Path = Field(default_factory=lambda: DEFAULT_DATA_DIR)
    """Root of Nexus runtime state.  ``nexus.db``, ``vectors/``, ``logs/``
    all sit under here.  ``~`` is expanded on load."""

    @field_validator("data_dir", mode="before")
    @classmethod
    def _expand_data_dir(cls, v: Any) -> Path:
        if v is None:
            return DEFAULT_DATA_DIR
        return Path(v).expanduser().resolve()


# =============================================================================
# Backends
# =============================================================================


class ModelDefaults(BaseModel):
    """Per-purpose default model overrides for one backend.

    The router looks up ``backend.default_models.general`` (or ``code``,
    ``fast``, etc.) whenever it decides "use the backend's general model"
    without a specific hint.  ``extra="allow"`` lets users add custom purpose
    keys (e.g. ``translation: aya-23:8b``) that their own task-type configs
    can reference.
    """

    general: str | None = None
    code: str | None = None
    fast: str | None = None
    strong: str | None = None
    reasoning: str | None = None
    vision: str | None = None
    embed: str | None = None

    model_config = ConfigDict(extra="allow")


class BackendConfig(BaseModel):
    """Common shape for every model provider.

    Not all fields apply to every backend.  ``base_url`` is meaningful for
    self-hosted (Ollama, LM Studio, llama.cpp, vLLM) and API-compatible cloud
    providers (Groq, OpenRouter — they inherit OpenAI's URL if omitted).
    ``api_key_env`` is meaningful for cloud only; ``keep_alive_minutes`` for
    local only.  Unused fields are silently ignored by the corresponding
    adapter.
    """

    enabled: bool = False
    base_url: str | None = None
    api_key_env: str | None = None
    priority: int = 5
    """Tie-breaker when the router has multiple viable models.  Higher wins."""

    default_models: ModelDefaults = Field(default_factory=ModelDefaults)
    keep_alive_minutes: int = 10
    """Local-backend hint (Ollama supports ``keep_alive``).  Ignored elsewhere."""

    timeout_seconds: float = 60.0
    request_headers: dict[str, str] = Field(default_factory=dict)
    """Extra headers to attach to every request — useful for HTTP-level auth,
    telemetry IDs, or provider-specific routing headers."""


class BackendsConfig(BaseModel):
    """Fixed shape: one section per supported provider.

    Adding a new provider = adding one field here + one adapter file.  This is
    the trade-off vs. an open ``dict[str, BackendConfig]``: schema stability
    and clean env-var override, at the cost of a code change per new provider
    (which is required anyway for the adapter).
    """

    # Local runtimes
    ollama: BackendConfig = Field(
        default_factory=lambda: BackendConfig(
            enabled=True,
            base_url="http://localhost:11434",
            priority=10,
            default_models=ModelDefaults(
                general="llama3.1:8b",
                code="qwen2.5-coder:7b",
                fast="llama3.2:3b",
                reasoning="deepseek-r1:14b",
                vision="llava:13b",
                embed="nomic-embed-text",
            ),
        )
    )
    lmstudio: BackendConfig = Field(
        default_factory=lambda: BackendConfig(
            base_url="http://localhost:1234/v1",
            priority=8,
        )
    )
    llamacpp: BackendConfig = Field(
        default_factory=lambda: BackendConfig(base_url="http://localhost:8080", priority=6)
    )
    vllm: BackendConfig = Field(
        default_factory=lambda: BackendConfig(base_url="http://localhost:8000", priority=6)
    )
    mlx: BackendConfig = Field(default_factory=lambda: BackendConfig(priority=6))

    # Cloud providers
    openai: BackendConfig = Field(
        default_factory=lambda: BackendConfig(api_key_env="OPENAI_API_KEY", priority=5)
    )
    anthropic: BackendConfig = Field(
        default_factory=lambda: BackendConfig(api_key_env="ANTHROPIC_API_KEY", priority=5)
    )
    groq: BackendConfig = Field(
        default_factory=lambda: BackendConfig(api_key_env="GROQ_API_KEY", priority=7)
    )
    together: BackendConfig = Field(
        default_factory=lambda: BackendConfig(api_key_env="TOGETHER_API_KEY", priority=4)
    )
    fireworks: BackendConfig = Field(
        default_factory=lambda: BackendConfig(api_key_env="FIREWORKS_API_KEY", priority=4)
    )
    deepseek: BackendConfig = Field(
        default_factory=lambda: BackendConfig(api_key_env="DEEPSEEK_API_KEY", priority=4)
    )
    gemini: BackendConfig = Field(
        default_factory=lambda: BackendConfig(api_key_env="GOOGLE_API_KEY", priority=4)
    )
    openrouter: BackendConfig = Field(
        default_factory=lambda: BackendConfig(api_key_env="OPENROUTER_API_KEY", priority=3)
    )
    mistral: BackendConfig = Field(
        default_factory=lambda: BackendConfig(api_key_env="MISTRAL_API_KEY", priority=4)
    )
    cohere: BackendConfig = Field(
        default_factory=lambda: BackendConfig(api_key_env="COHERE_API_KEY", priority=4)
    )


# =============================================================================
# Router
# =============================================================================

RouterMode = Literal["rules"]


class TaskTypeConfig(BaseModel):
    """One classification bucket the router recognises.

    ``cache=False`` on creative tasks so we don't return stale poetry.
    """

    name: str
    default_model: str
    cache: bool = True


class CascadeTierConfig(BaseModel):
    """One rung in the speculative-cascade ladder (F3, M2)."""

    model: str
    confidence_min: float = Field(0.0, ge=0.0, le=1.0)


class CascadeConfig(BaseModel):
    default_tiers: list[CascadeTierConfig] = Field(default_factory=list)


class RouterConfig(BaseModel):
    mode: RouterMode = "rules"

    fallback_chain: list[str] = Field(
        default_factory=lambda: [
            "ollama/llama3.1:8b",
            "groq/llama-3.3-70b-versatile",
            "openai/gpt-4o-mini",
        ]
    )
    """Ordered list of ``backend/model`` strings tried in sequence if the
    primary backend errors.  The chain is *global*; per-task overrides
    layer on top."""

    task_types: list[TaskTypeConfig] = Field(
        default_factory=lambda: [
            TaskTypeConfig(name="general", default_model="ollama/llama3.1:8b"),
            TaskTypeConfig(name="code", default_model="ollama/qwen2.5-coder:7b"),
            TaskTypeConfig(name="fast", default_model="ollama/llama3.2:3b"),
            TaskTypeConfig(name="reasoning", default_model="ollama/deepseek-r1:14b"),
            TaskTypeConfig(name="creative", default_model="openai/gpt-4o", cache=False),
        ]
    )

    cascade: CascadeConfig = Field(default_factory=CascadeConfig)


# =============================================================================
# Cache
# =============================================================================


class ExactCacheConfig(BaseModel):
    enabled: bool = True
    ttl_hours: int = Field(168, ge=0)
    """0 = never expire.  Default 168 = 7 days."""


class SemanticCacheConfig(BaseModel):
    """Embedding-similarity cache (F4 second layer, activated M2)."""

    enabled: bool = False
    embedding_model: str = "ollama/nomic-embed-text"
    similarity_threshold: float = Field(0.95, ge=0.0, le=1.0)
    ttl_hours: int = Field(24, ge=0)


class CacheConfig(BaseModel):
    exact: ExactCacheConfig = Field(default_factory=ExactCacheConfig)
    semantic: SemanticCacheConfig = Field(default_factory=SemanticCacheConfig)


# =============================================================================
# Observability
# =============================================================================


class DashboardConfig(BaseModel):
    enabled: bool = True
    port: int = Field(8765, ge=1, le=65535)
    auth: Literal["none", "basic", "token"] = "none"


class ObservabilityConfig(BaseModel):
    trace_retention_days: int = Field(30, ge=1)
    export_prometheus: bool = False
    dashboard: DashboardConfig = Field(default_factory=DashboardConfig)


# =============================================================================
# Future-milestone stubs (declared for schema stability; consumers land later)
# =============================================================================


class GuardrailRuleConfig(BaseModel):
    name: str
    mode: Literal["block", "warn", "mask", "log", "revise"] = "log"
    config: dict[str, Any] = Field(default_factory=dict)


class GuardrailsConfig(BaseModel):
    input: list[GuardrailRuleConfig] = Field(default_factory=list)
    output: list[GuardrailRuleConfig] = Field(default_factory=list)


class PrivacyBudgetConfig(BaseModel):
    enabled: bool = False
    max_bytes_per_month: int = Field(100_000_000, ge=0)
    on_exhaust: Literal["force_local", "warn", "block"] = "force_local"
    alert_at: list[float] = Field(default_factory=lambda: [0.5, 0.8, 0.95])


class MemoryConfig(BaseModel):
    decay_rate: float = Field(0.05, ge=0.0, le=1.0)
    retrieval_weights: dict[str, float] = Field(
        default_factory=lambda: {"relevance": 0.6, "recency": 0.2, "importance": 0.2}
    )
    auto_extract_enabled: bool = True
    auto_extract_model: str = "ollama/qwen2.5:7b"


class RagConfig(BaseModel):
    default_chunker: Literal["hierarchical", "code", "contextual", "sentence"] = "hierarchical"
    chunk_size: int = Field(512, ge=64)
    chunk_overlap: int = Field(64, ge=0)
    reranker: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    hybrid_weights: dict[str, float] = Field(
        default_factory=lambda: {"bm25": 0.4, "dense": 0.6}
    )


class VectorstoreConfig(BaseModel):
    """Vector-index backend selection.

    * ``"memory"`` — the M2 in-memory cosine index.  Fast for
      ~100k vectors; drops on restart unless a subsystem reloads it.
    * ``"lancedb"`` — persistent column-store, scales to millions.
      Requires the ``[vectors]`` extra.

    ``path`` sets the LanceDB on-disk location; ignored for memory
    backend.  Defaults to ``<data_dir>/vectors``; resolved at load time.
    """

    backend: Literal["memory", "lancedb"] = "memory"
    path: str | None = None
    """Absolute path or one relative to ``server.data_dir``.  ``None``
    → ``<data_dir>/vectors``."""


class SandboxConfig(BaseModel):
    runtime: Literal["docker", "firecracker"] = "docker"
    default_image: str = "python:3.11-slim"
    memory_limit_mb: int = Field(512, ge=64)
    cpu_limit: float = Field(1.0, ge=0.1)
    network: Literal["none", "isolated", "host"] = "none"
    timeout_seconds: int = Field(60, ge=1)


class MediaConfig(BaseModel):
    vision_local_model: str = "ollama/llava:13b"
    vision_cloud_model: str = "openai/gpt-4o"
    stt_local_model: str = "whisper.cpp/base.en"
    tts_local_voice: str = "piper/en_US-lessac-medium"


# =============================================================================
# Personal-productivity subsystems (Phase 1-4 growth surface)
#
# Every section defaults to ``enabled: False`` so an existing install
# upgrades to no-op behaviour.  Users opt in field-by-field.
# =============================================================================


class ChatLogConfig(BaseModel):
    """Cross-conversation recall — auto-indexes Claude Desktop chats into RAG."""

    enabled: bool = False
    claude_data_path: str | None = None
    """Override for the Claude Desktop data root.  ``None`` → auto-detect
    across MSIX + non-MSIX install paths (Win/mac/Linux)."""
    poll_interval_minutes: int = Field(15, ge=1)
    retention_days: int = Field(365, ge=1)


class WorkspacesConfig(BaseModel):
    """Project workspaces — folder-scoped RAG collections + file search."""

    enabled: bool = False
    watch: bool = True
    """Attach a filesystem watcher for incremental re-index on save."""
    max_file_size_kb: int = Field(512, ge=1)
    ignore_patterns: list[str] = Field(
        default_factory=lambda: [
            ".git/", "node_modules/", "__pycache__/", ".venv/",
            "dist/", "build/", "*.lock", "*.min.js", "*.min.css",
        ]
    )


class InboxConfig(BaseModel):
    """Personal knowledge inbox — save URL/text/PDF/screenshot into RAG."""

    enabled: bool = False
    watch_screenshots: bool = False
    """Auto-index new images landing in ``screenshot_dirs``."""
    screenshot_dirs: list[str] = Field(default_factory=list)
    """Directories monitored for screenshots.  Empty → auto-detect
    ``~/Downloads``, ``~/Pictures/Screenshots``."""
    watch_clipboard: bool = False
    clipboard_poll_seconds: float = Field(2.0, ge=0.5)


class VaultConfig(BaseModel):
    """Local secrets vault — encrypted storage + auto-redaction."""

    enabled: bool = False
    backend: Literal["keyring", "file"] = "keyring"
    """``keyring`` uses the OS credential store (Windows Credential Manager,
    macOS Keychain, Linux Secret Service).  ``file`` writes a Fernet-encrypted
    blob under the data dir — pick this on headless boxes without a keyring
    daemon."""
    redact_from_traces: bool = True
    """Register every stored secret's raw value as a redaction pattern so it
    never leaks into logs or traces."""


class CostsConfig(BaseModel):
    """Unified cost ledger — pulls billing from providers into one dashboard."""

    enabled: bool = False
    anthropic_api_key_env: str | None = "ANTHROPIC_ADMIN_KEY"
    """Env var carrying the Anthropic Admin API key used for usage pulls."""
    openai_api_key_env: str | None = "OPENAI_ADMIN_KEY"
    refresh_cron: str = "0 3 * * *"
    """When to auto-refresh external usage.  3 AM daily by default."""


class NotificationsConfig(BaseModel):
    """Scheduled follow-ups + OS notifications."""

    enabled: bool = False
    channel: Literal["desktop", "log", "webhook"] = "desktop"
    webhook_url: str | None = None
    """Only consulted when ``channel = "webhook"``."""


class BridgeServerConfig(BaseModel):
    """One upstream MCP server to proxy through Nexus."""

    name: str
    """Prefix applied to bridged tools — e.g. ``gcal`` → ``bridge_gcal_*``."""
    command: str
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)


class BridgesConfig(BaseModel):
    """External MCP-server bridges (browser, calendar, mail)."""

    enabled: bool = False
    upstream_servers: list[BridgeServerConfig] = Field(default_factory=list)


# =============================================================================
# Root
# =============================================================================


class NexusConfig(BaseSettings):
    """The whole configuration tree, rooted here.

    Instantiate via :func:`nexus.config.loader.load_config` — that function
    wires up all four sources (YAML, env, .env, kwargs) in the right order.
    Direct ``NexusConfig()`` construction still works for tests but skips the
    YAML step (defaults only).
    """

    version: int = 1

    server: ServerConfig = Field(default_factory=ServerConfig)
    backends: BackendsConfig = Field(default_factory=BackendsConfig)
    router: RouterConfig = Field(default_factory=RouterConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    observability: ObservabilityConfig = Field(default_factory=ObservabilityConfig)

    # Future-milestone stubs — schema-stable, no consumers in M0/M1.
    guardrails: GuardrailsConfig = Field(default_factory=GuardrailsConfig)
    privacy_budget: PrivacyBudgetConfig = Field(default_factory=PrivacyBudgetConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    rag: RagConfig = Field(default_factory=RagConfig)
    vectorstore: VectorstoreConfig = Field(default_factory=VectorstoreConfig)
    sandbox: SandboxConfig = Field(default_factory=SandboxConfig)
    media: MediaConfig = Field(default_factory=MediaConfig)

    # Personal-productivity subsystems.  All default ``enabled: False`` so
    # existing installs upgrade to identical behaviour.
    chatlog: ChatLogConfig = Field(default_factory=ChatLogConfig)
    workspaces: WorkspacesConfig = Field(default_factory=WorkspacesConfig)
    inbox: InboxConfig = Field(default_factory=InboxConfig)
    vault: VaultConfig = Field(default_factory=VaultConfig)
    costs: CostsConfig = Field(default_factory=CostsConfig)
    notifications: NotificationsConfig = Field(default_factory=NotificationsConfig)
    bridges: BridgesConfig = Field(default_factory=BridgesConfig)

    # -----------------------------------------------------------------------
    # Pydantic-settings configuration
    # -----------------------------------------------------------------------
    model_config = SettingsConfigDict(
        env_prefix="NEXUS_",
        env_nested_delimiter="__",
        env_file=str(DEFAULT_ENV_FILE),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        # Values coming from env are strings by default; parse them as JSON so
        # things like ``NEXUS_ROUTER__FALLBACK_CHAIN='["ollama/x", "groq/y"]'``
        # deserialise into a list.  Simple strings still work — pydantic only
        # tries JSON when the target field is complex.
        env_parse_none_str="null",
    )
