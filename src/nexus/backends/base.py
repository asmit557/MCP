"""Backend protocol + shared record types.

This module defines the interface every provider adapter implements, plus
the request / response / metadata records that flow through Nexus.

Design invariants
-----------------

* **Model strings are provider-qualified** in every request and response
  seen by the router or a tool — ``"ollama/llama3.1:8b"``, not
  ``"llama3.1:8b"``.  Adapters strip the prefix internally before hitting
  the wire.  Getting this wrong once causes routing bugs that are hard to
  diagnose, so the invariant is documented on each field that carries it.
* **All timestamps UTC** (via :func:`nexus.observability.utcnow`).
* **All monetary amounts** are :class:`~decimal.Decimal`.  Zero for local.
* **Every completed backend call attaches a** :class:`BackendCall` **record
  to the current trace** via :meth:`BaseBackend._record_backend_call`.  This
  is what makes cascades / ensembles / retries show up cleanly on the
  dashboard.
"""

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from datetime import datetime
from decimal import Decimal
from typing import Any, ClassVar, Literal

import httpx
import structlog
from pydantic import BaseModel, ConfigDict, Field

from nexus.observability.tracing import BackendCall, current_trace, utcnow
from nexus.utils.cost import estimate_cost
from nexus.utils.hashing import short_hash

_log = structlog.get_logger(__name__)


# =============================================================================
# Message + content
# =============================================================================

Role = Literal["system", "user", "assistant", "tool"]


class MessageContentPart(BaseModel):
    """One part of a multimodal message.

    Follows the OpenAI content-parts convention (``{"type": "text", ...}``,
    ``{"type": "image_url", "image_url": {"url": ...}}``).  Adapters know
    how to convert to their provider's shape (Anthropic uses ``source``
    instead of ``image_url``; Ollama uses base64 ``images``).
    """

    type: Literal["text", "image_url", "image_base64"] = "text"
    text: str | None = None
    image_url: str | None = None
    """HTTPS URL or ``data:`` URI."""
    image_base64: str | None = None
    """Raw base64 payload (no ``data:`` prefix).  Used by local vision models."""


class ToolCall(BaseModel):
    """A function/tool the model wants Nexus to invoke.

    Distinct from :class:`Tool` (which is the *definition*).  Adapters
    normalise arguments to a parsed ``dict``; the OpenAI wire format sends
    them as a JSON string — that string is parsed on the way in and only
    re-stringified on the way out to a provider that expects it.
    """

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    """Already-parsed arguments; use :func:`json.dumps` when serialising back."""


class Message(BaseModel):
    """One entry in a chat message list."""

    role: Role
    content: str | list[MessageContentPart] = ""
    name: str | None = None
    """For ``role="tool"``: the tool's name (some providers require it)."""
    tool_call_id: str | None = None
    """For ``role="tool"``: which tool call this response is for."""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    """For ``role="assistant"``: any tools the model wants to call."""


# =============================================================================
# Tool definitions + response format
# =============================================================================


class Tool(BaseModel):
    """Definition of a tool the model can call.

    ``parameters`` is a JSON Schema describing the tool's arguments — the
    same shape OpenAI, Anthropic, Ollama, and MCP all accept.
    """

    name: str
    description: str
    parameters: dict[str, Any] = Field(default_factory=dict)


class ResponseFormat(BaseModel):
    """Structured-output specification (F5).

    ``json_object`` — any valid JSON.
    ``json_schema`` — must match ``schema``.
    ``text`` — no constraint (the default).
    """

    type: Literal["text", "json_object", "json_schema"] = "text"
    schema_: dict[str, Any] | None = Field(default=None, alias="schema")
    """Pydantic reserves ``schema`` on models; we alias for the wire form."""

    model_config = ConfigDict(populate_by_name=True)


# =============================================================================
# Generation request + response
# =============================================================================


class GenerationRequest(BaseModel):
    """One completion request as it flows through the router.

    The ``model`` field is provider-qualified (``"ollama/llama3.1:8b"``).
    Adapters strip the prefix before making the wire call.
    """

    messages: list[Message]
    model: str
    system: str | None = None
    """When set, backends prepend a ``system`` message.  Kept separate from
    ``messages`` so the router can transform it (constitutional injection,
    session persona) without touching user-authored content."""
    temperature: float = 0.7
    max_tokens: int | None = None
    top_p: float | None = None
    stop: list[str] | None = None
    tools: list[Tool] | None = None
    response_format: ResponseFormat | None = None
    stream: bool = False
    seed: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    """Free-form dict for internal use (trace_id, task_type, user context).
    Backends must ignore keys they don't recognise."""


FinishReason = Literal[
    "stop",
    "length",
    "tool_calls",
    "content_filter",
    "error",
    "cancelled",
]


class TokenUsage(BaseModel):
    tokens_in: int = 0
    tokens_out: int = 0

    @property
    def total(self) -> int:
        return self.tokens_in + self.tokens_out


class GenerationResponse(BaseModel):
    """One completed generation.

    ``model_used`` may differ from :class:`GenerationRequest.model` if the
    router fell back (e.g. Ollama unavailable → Groq).  Consumers should
    always compare against ``model_used``, not the original request.
    """

    content: str
    tool_calls: list[ToolCall] = Field(default_factory=list)
    finish_reason: FinishReason = "stop"
    usage: TokenUsage = Field(default_factory=TokenUsage)
    model_used: str
    latency_ms: int = 0
    cost_usd: Decimal = Decimal("0")
    cached: bool = False
    trace_id: str | None = None
    raw: dict[str, Any] | None = None
    """Raw provider response — retained only for debugging / trace attach.
    Not serialised to the DB (would blow up rows); set to ``None`` before
    passing this response to any long-lived storage."""

    model_config = ConfigDict(arbitrary_types_allowed=True)


class Chunk(BaseModel):
    """One incremental piece of a streaming response.

    A ``Chunk`` with ``finish_reason != None`` marks the end of the stream.
    ``usage`` is populated only on the final chunk (providers vary — OpenAI
    needs ``stream_options.include_usage=True``, Ollama sends it inline).
    """

    content: str = ""
    tool_call_delta: dict[str, Any] | None = None
    """Partial tool call — accumulate across chunks and finalise on end."""
    finish_reason: FinishReason | None = None
    usage: TokenUsage | None = None

    model_config = ConfigDict(arbitrary_types_allowed=True)


# =============================================================================
# Embeddings
# =============================================================================


class EmbeddingRequest(BaseModel):
    inputs: list[str]
    model: str
    """Provider-qualified: ``"ollama/nomic-embed-text"``."""


class EmbeddingResponse(BaseModel):
    embeddings: list[list[float]]
    model_used: str
    latency_ms: int = 0
    tokens_in: int = 0
    cost_usd: Decimal = Decimal("0")

    model_config = ConfigDict(arbitrary_types_allowed=True)


# =============================================================================
# Model catalogue + health
# =============================================================================


class ModelInfo(BaseModel):
    """Descriptor for one available model."""

    name: str
    """Provider-qualified."""
    provider: str
    family: str | None = None
    """``"llama"``, ``"qwen"``, ``"gpt"``, ``"claude"``, …"""
    context_length: int | None = None
    supports_vision: bool = False
    supports_tools: bool = False
    supports_embeddings: bool = False
    parameters_b: float | None = None
    """Billions of parameters, if known."""
    quantization: str | None = None
    """e.g. ``"Q4_K_M"``, ``"fp16"``.  Local-only."""
    size_bytes: int | None = None


class HealthStatus(BaseModel):
    backend: str
    reachable: bool
    latency_ms: int | None = None
    error: str | None = None
    version: str | None = None
    checked_at: datetime


class PullProgress(BaseModel):
    """One progress update while pulling a model (F17, F37)."""

    status: str
    """``"downloading"``, ``"verifying"``, ``"success"``, …"""
    bytes_downloaded: int = 0
    bytes_total: int = 0
    detail: str | None = None


# =============================================================================
# Errors
# =============================================================================


class BackendError(Exception):
    """Base class for backend errors that adapters raise.

    Every subclass carries the backend + model context and an optional
    ``hint`` — a short user-facing remedy string that tools like
    :func:`nexus.utils.errors.format_error` surface to the caller.
    Adapters should populate ``hint`` whenever the fix is deterministic
    (auth: "set X env var"; bad-request: "check model name"); leave it
    ``None`` for genuinely opaque failures.
    """

    def __init__(
        self,
        message: str,
        *,
        backend: str,
        model: str | None = None,
        hint: str | None = None,
    ) -> None:
        super().__init__(message)
        self.backend = backend
        self.model = model
        self.hint = hint


class BackendUnavailableError(BackendError):
    """Backend is unreachable (network, DNS, port closed)."""


class BackendAuthError(BackendError):
    """API key rejected / missing.  Never retry."""


class BackendRateLimitError(BackendError):
    """429 from the provider.  Retry with backoff.

    Carries an optional ``retry_after`` (seconds) that
    :func:`nexus.utils.retry.retry_async` honours as the floor for the
    next sleep — a provider that says "wait 30s" gets its 30 s instead
    of the exponential-backoff default.
    """

    def __init__(
        self,
        message: str,
        *,
        backend: str,
        model: str | None = None,
        hint: str | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message, backend=backend, model=model, hint=hint)
        self.retry_after = retry_after


class BackendBadRequestError(BackendError):
    """4xx that isn't auth/rate-limit — schema, model-not-found, etc.  Don't retry."""


# =============================================================================
# BaseBackend — the ABC every adapter inherits from
# =============================================================================


class BaseBackend(ABC):
    """Common lifecycle + trace machinery for every adapter.

    Class attributes (override in subclass) describe capabilities so the
    router can filter without contacting the backend.  Instance methods do
    the actual I/O.

    Adapters MUST override :meth:`generate`.  :meth:`stream`, :meth:`embed`,
    :meth:`pull_model`, :meth:`unload_model` have default ``NotImplementedError``
    implementations so a backend that doesn't support them fails cleanly.
    """

    # --- capabilities (override per adapter) --------------------------------
    name: ClassVar[str] = "base"
    """Provider slug used everywhere — ``"ollama"``, ``"openai"``."""
    kind: ClassVar[Literal["local", "cloud"]] = "cloud"
    supports_streaming: ClassVar[bool] = True
    supports_vision: ClassVar[bool] = False
    supports_tools: ClassVar[bool] = False
    supports_embeddings: ClassVar[bool] = False
    supports_structured_output: ClassVar[bool] = False

    default_base_url: ClassVar[str | None] = None
    """Fallback endpoint for well-known providers.  ``self.config.base_url``
    wins if the user set it in YAML; otherwise this is used.  Ollama-style
    local backends leave this as ``None`` and rely on the YAML default
    (``http://localhost:11434``)."""

    def __init__(self, config: Any) -> None:
        """``config`` is a ``nexus.config.BackendConfig`` — Any-typed here to
        avoid a schema import (config imports would create a cycle since
        schema imports Path defaults which... don't depend on backends, so
        this is defensive rather than strictly required today)."""
        self.config = config
        self._client: httpx.AsyncClient | None = None

    # ------------------------------------------------------------------
    # HTTP client lifecycle — lazy, so misconfigured backends can still
    # exist as objects for the CLI's ``status`` command.
    # ------------------------------------------------------------------

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            base_url = self.config.base_url or self.default_base_url or ""
            self._client = httpx.AsyncClient(
                base_url=base_url,
                timeout=self.config.timeout_seconds,
                headers=dict(self.config.request_headers),
                # Follow redirects (OpenRouter sometimes 307s)
                follow_redirects=True,
            )
        return self._client

    async def close(self) -> None:
        if self._client is not None:
            try:
                await self._client.aclose()
            except Exception as exc:  # noqa: BLE001
                _log.warning("backend.close_failed", backend=self.name, error=str(exc))
            self._client = None

    # ------------------------------------------------------------------
    # Required overrides
    # ------------------------------------------------------------------

    @abstractmethod
    async def health(self) -> HealthStatus: ...

    @abstractmethod
    async def list_models(self) -> list[ModelInfo]: ...

    @abstractmethod
    async def generate(self, req: GenerationRequest) -> GenerationResponse: ...

    # ------------------------------------------------------------------
    # Default implementations (override to add native support)
    # ------------------------------------------------------------------

    async def stream(self, req: GenerationRequest) -> AsyncIterator[Chunk]:
        """Default: call :meth:`generate` and yield one final chunk.

        Subclasses that support real streaming should override this.  We keep
        a default so the router can call ``stream()`` on any backend without
        first checking a capability flag.
        """
        resp = await self.generate(req)
        yield Chunk(
            content=resp.content,
            finish_reason=resp.finish_reason,
            usage=resp.usage,
        )

    async def embed(self, req: EmbeddingRequest) -> EmbeddingResponse:
        raise NotImplementedError(f"{self.name} does not support embeddings")

    async def pull_model(self, name: str) -> AsyncIterator[PullProgress]:
        raise NotImplementedError(f"{self.name} does not support pulling models")
        yield  # pragma: no cover  # makes mypy see this as an async iterator

    async def unload_model(self, name: str) -> None:
        raise NotImplementedError(f"{self.name} does not support unloading models")

    # ------------------------------------------------------------------
    # Shared utilities
    # ------------------------------------------------------------------

    def _strip_prefix(self, qualified_model: str) -> str:
        """``"ollama/llama3.1:8b"`` → ``"llama3.1:8b"``.

        If no prefix is present, returns the string as-is (allows callers to
        pass bare names for direct-adapter tests).
        """
        if "/" in qualified_model:
            provider, bare = qualified_model.split("/", 1)
            if provider != self.name:
                _log.warning(
                    "backend.model_provider_mismatch",
                    backend=self.name,
                    provided=qualified_model,
                )
            return bare
        return qualified_model

    def _get_api_key(self) -> str | None:
        """Read the API key from the env var named in ``config.api_key_env``.

        Returns ``None`` if the backend doesn't use API keys.  Raises
        :class:`BackendAuthError` if a key is required but the env var is
        unset — that's a config error, not a transient failure.
        """
        env_name = getattr(self.config, "api_key_env", None)
        if not env_name:
            return None
        key = os.environ.get(env_name)
        if not key:
            raise BackendAuthError(
                f"{self.name}: env var '{env_name}' is not set", backend=self.name
            )
        return key

    # ------------------------------------------------------------------
    # Trace attachment — called after every generation attempt
    # ------------------------------------------------------------------

    def _record_backend_call(
        self,
        *,
        req: GenerationRequest,
        started_at: datetime,
        ended_at: datetime,
        tokens_in: int,
        tokens_out: int,
        cost_usd: Decimal,
        status: Literal["success", "error", "cancelled"],
        error: str | None = None,
        request_summary: dict[str, Any] | None = None,
        response_summary: dict[str, Any] | None = None,
    ) -> BackendCall:
        """Build a :class:`BackendCall` record and attach it to the current
        trace (if any).  Returns the record so callers can inspect it (tests,
        the ensemble judge, etc.)."""
        call = BackendCall(
            call_id=short_hash(started_at.isoformat(), self.name, req.model, os.urandom(4).hex()),
            backend=self.name,
            model=req.model,
            started_at=started_at,
            ended_at=ended_at,
            latency_ms=int((ended_at - started_at).total_seconds() * 1000),
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost_usd=cost_usd,
            cached=False,
            status=status,
            error=error,
            request_summary=request_summary or {},
            response_summary=response_summary or {},
        )
        tr = current_trace()
        if tr is not None:
            tr.add_backend_call(call)
        return call

    def _compute_cost(self, model: str, tokens_in: int, tokens_out: int) -> Decimal:
        """Shortcut so subclasses don't need to import from utils.cost."""
        return estimate_cost(model, tokens_in, tokens_out)


# =============================================================================
# Small helpers shared across adapters
# =============================================================================


def parse_tool_call_arguments(raw: Any) -> dict[str, Any]:
    """Providers send tool-call arguments as either a JSON string (OpenAI)
    or an already-parsed dict (Ollama).  Normalise to dict.

    Malformed strings are wrapped in ``{"_raw": ...}`` so callers can decide
    whether to retry the generation with a stricter grammar, rather than
    crashing on the ``json.loads``.
    """
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return {"_raw": raw}
        return parsed if isinstance(parsed, dict) else {"_value": parsed}
    return {"_raw": raw}


def message_to_openai_dict(msg: Message) -> dict[str, Any]:
    """Convert a Nexus :class:`Message` to the OpenAI wire shape."""
    out: dict[str, Any] = {"role": msg.role}
    # Content: string vs. multimodal parts
    if isinstance(msg.content, str):
        out["content"] = msg.content
    else:
        parts: list[dict[str, Any]] = []
        for p in msg.content:
            if p.type == "text" and p.text is not None:
                parts.append({"type": "text", "text": p.text})
            elif p.type == "image_url" and p.image_url is not None:
                parts.append({"type": "image_url", "image_url": {"url": p.image_url}})
            elif p.type == "image_base64" and p.image_base64 is not None:
                parts.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{p.image_base64}",
                        },
                    }
                )
        out["content"] = parts
    if msg.name:
        out["name"] = msg.name
    if msg.tool_call_id:
        out["tool_call_id"] = msg.tool_call_id
    if msg.tool_calls:
        out["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
            }
            for tc in msg.tool_calls
        ]
    return out


def tool_to_openai_dict(tool: Tool) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
        },
    }
