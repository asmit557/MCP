"""OpenAI-compatible base adapter.

OpenAI's ``/v1/chat/completions`` wire format is the de-facto standard for
cloud LLM APIs.  Groq, Together, Fireworks, DeepSeek, OpenRouter, Mistral,
and even LM Studio all serve requests in this shape.  Rather than duplicate
the mapping code in six adapters, we implement it once here and let
provider-specific adapters be thin subclasses that just set the URL, model
capabilities, and any provider quirks.

Adapters that inherit this class need to override:

* ``name`` (class attribute) — provider slug
* ``supports_*`` flags as appropriate
* Nothing else in the common case; possibly ``_default_headers`` if the
  provider needs weird auth (Anthropic's ``x-api-key`` header, OpenRouter's
  referrer requirement).

Wire format details supported here:

* Chat completions with tools and structured output.
* Streaming via SSE (``data: {...}\\n\\n`` frames terminated by
  ``data: [DONE]``).
* Embeddings (``/v1/embeddings``).
* Model catalogue (``/v1/models``).

Not supported (per-provider adapters add if needed):

* Legacy ``/v1/completions`` (chat only).
* File uploads / vector stores.
* Assistants API.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from decimal import Decimal
from typing import Any, ClassVar

import httpx
import structlog

from nexus.backends.base import (
    BackendAuthError,
    BackendBadRequestError,
    BackendRateLimitError,
    BackendUnavailableError,
    BaseBackend,
    Chunk,
    EmbeddingRequest,
    EmbeddingResponse,
    FinishReason,
    GenerationRequest,
    GenerationResponse,
    HealthStatus,
    Message,
    ModelInfo,
    ResponseFormat,
    TokenUsage,
    Tool,
    ToolCall,
    message_to_openai_dict,
    parse_tool_call_arguments,
    tool_to_openai_dict,
)
from nexus.observability.tracing import utcnow
from nexus.utils.retry import NonRetriableError, retry_async

_log = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Common OpenAI-compatible adapter
# ---------------------------------------------------------------------------


class OpenAICompatibleBackend(BaseBackend):
    """Base for any provider using OpenAI's chat-completions wire format."""

    kind: ClassVar = "cloud"
    supports_streaming: ClassVar = True
    supports_tools: ClassVar = True
    supports_structured_output: ClassVar = True
    supports_embeddings: ClassVar = False
    supports_vision: ClassVar = False

    # Endpoints — override if the provider mounts them elsewhere.
    endpoint_chat: ClassVar[str] = "/v1/chat/completions"
    endpoint_embeddings: ClassVar[str] = "/v1/embeddings"
    endpoint_models: ClassVar[str] = "/v1/models"

    # ------------------------------------------------------------------
    # Auth + headers
    # ------------------------------------------------------------------

    def _default_headers(self) -> dict[str, str]:
        """Return the base header set.  Subclasses (Anthropic, OpenRouter)
        override to inject provider-specific headers on top."""
        key = self._get_api_key()
        headers = {
            "Content-Type": "application/json",
        }
        if key is not None:
            headers["Authorization"] = f"Bearer {key}"
        # Merge user-supplied request headers last (they win).
        headers.update(dict(self.config.request_headers))
        return headers

    # ------------------------------------------------------------------
    # Health + catalogue
    # ------------------------------------------------------------------

    async def health(self) -> HealthStatus:
        """A cheap ``GET /v1/models`` doubles as a liveness probe.

        Rate-limit hits count as "reachable but throttled" — we return
        ``reachable=True`` because the network path works.  Auth failures
        also count as reachable but flagged in ``error``, so users get a
        clear signal on the dashboard.
        """
        started = utcnow()
        try:
            r = await self._get_client().get(
                self.endpoint_models,
                headers=self._default_headers(),
                timeout=5.0,
            )
            latency = int((utcnow() - started).total_seconds() * 1000)
            if 200 <= r.status_code < 300:
                return HealthStatus(
                    backend=self.name,
                    reachable=True,
                    latency_ms=latency,
                    checked_at=utcnow(),
                )
            return HealthStatus(
                backend=self.name,
                reachable=True,
                latency_ms=latency,
                error=f"HTTP {r.status_code}",
                checked_at=utcnow(),
            )
        except BackendAuthError as exc:
            # No key configured — mark as unreachable (Ollama has no key, so
            # only cloud backends land here).
            return HealthStatus(
                backend=self.name,
                reachable=False,
                error=str(exc),
                checked_at=utcnow(),
            )
        except (httpx.NetworkError, httpx.TimeoutException) as exc:
            return HealthStatus(
                backend=self.name,
                reachable=False,
                error=str(exc)[:200],
                checked_at=utcnow(),
            )

    async def list_models(self) -> list[ModelInfo]:
        r = await self._get_client().get(
            self.endpoint_models, headers=self._default_headers()
        )
        r.raise_for_status()
        payload = r.json()
        return [
            ModelInfo(
                name=f"{self.name}/{item.get('id')}",
                provider=self.name,
                supports_tools=self.supports_tools,
                supports_vision=self.supports_vision,
                supports_embeddings=self.supports_embeddings,
            )
            for item in payload.get("data", [])
            if item.get("id")
        ]

    # ------------------------------------------------------------------
    # Chat completions
    # ------------------------------------------------------------------

    async def generate(self, req: GenerationRequest) -> GenerationResponse:
        payload = self._build_chat_payload(req, stream=False)
        started = utcnow()

        try:
            data = await self._post_json(self.endpoint_chat, payload)
        except NonRetriableError as exc:
            ended = utcnow()
            self._record_backend_call(
                req=req,
                started_at=started,
                ended_at=ended,
                tokens_in=0,
                tokens_out=0,
                cost_usd=Decimal("0"),
                status="error",
                error=str(exc)[:500],
            )
            raise
        except httpx.HTTPError as exc:
            ended = utcnow()
            self._record_backend_call(
                req=req,
                started_at=started,
                ended_at=ended,
                tokens_in=0,
                tokens_out=0,
                cost_usd=Decimal("0"),
                status="error",
                error=str(exc)[:500],
            )
            raise BackendUnavailableError(
                f"{self.name}: {exc}", backend=self.name, model=req.model
            ) from exc

        ended = utcnow()

        # ---- Parse response ----
        content, tool_calls, finish_reason = _parse_openai_choice(data)
        usage_raw = data.get("usage") or {}
        tokens_in = int(usage_raw.get("prompt_tokens", 0) or 0)
        tokens_out = int(usage_raw.get("completion_tokens", 0) or 0)

        cost = self._compute_cost(req.model, tokens_in, tokens_out)
        latency_ms = int((ended - started).total_seconds() * 1000)

        self._record_backend_call(
            req=req,
            started_at=started,
            ended_at=ended,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost_usd=cost,
            status="success",
            request_summary={
                "model": req.model,
                "temperature": req.temperature,
                "max_tokens": req.max_tokens,
                "message_count": len(req.messages),
                "tools_count": len(req.tools or []),
                "streaming": False,
            },
            response_summary={
                "content_length": len(content),
                "tool_call_count": len(tool_calls),
                "finish_reason": finish_reason,
            },
        )

        return GenerationResponse(
            content=content,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            usage=TokenUsage(tokens_in=tokens_in, tokens_out=tokens_out),
            model_used=req.model,
            latency_ms=latency_ms,
            cost_usd=cost,
            cached=False,
            raw=data,
        )

    async def stream(self, req: GenerationRequest) -> AsyncIterator[Chunk]:
        payload = self._build_chat_payload(req, stream=True)
        payload["stream_options"] = {"include_usage": True}

        started = utcnow()
        total_content: list[str] = []
        tokens_in = 0
        tokens_out = 0
        finish_reason: FinishReason | None = None

        try:
            async with self._get_client().stream(
                "POST",
                self.endpoint_chat,
                json=payload,
                headers=self._default_headers(),
            ) as response:
                self._raise_for_status(response)
                async for line in response.aiter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    data_str = line[6:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        event = json.loads(data_str)
                    except json.JSONDecodeError:
                        _log.debug("openai_compat.stream_bad_json", sample=data_str[:200])
                        continue

                    # ---- Usage (final chunk) ----
                    if event.get("usage"):
                        u = event["usage"]
                        tokens_in = int(u.get("prompt_tokens", 0) or 0)
                        tokens_out = int(u.get("completion_tokens", 0) or 0)

                    for choice in event.get("choices") or []:
                        delta = choice.get("delta") or {}
                        piece = delta.get("content") or ""
                        if piece:
                            total_content.append(piece)
                        if choice.get("finish_reason"):
                            finish_reason = _normalise_finish(choice["finish_reason"])
                        # Emit chunk if there was content or a terminator.
                        if piece or choice.get("finish_reason"):
                            yield Chunk(content=piece, finish_reason=finish_reason)
        finally:
            ended = utcnow()
            cost = self._compute_cost(req.model, tokens_in, tokens_out)
            self._record_backend_call(
                req=req,
                started_at=started,
                ended_at=ended,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                cost_usd=cost,
                status="success" if finish_reason not in (None, "error") else "error",
                request_summary={
                    "model": req.model,
                    "message_count": len(req.messages),
                    "streaming": True,
                },
                response_summary={
                    "content_length": sum(len(p) for p in total_content),
                    "finish_reason": finish_reason,
                },
            )

    # ------------------------------------------------------------------
    # Embeddings
    # ------------------------------------------------------------------

    async def embed(self, req: EmbeddingRequest) -> EmbeddingResponse:
        if not self.supports_embeddings:
            raise NotImplementedError(f"{self.name} does not support embeddings")
        bare = self._strip_prefix(req.model)
        started = utcnow()
        data = await self._post_json(
            self.endpoint_embeddings,
            {"model": bare, "input": req.inputs},
        )
        ended = utcnow()
        embeddings = [item["embedding"] for item in data.get("data", []) if "embedding" in item]
        tokens_in = int((data.get("usage") or {}).get("prompt_tokens", 0) or 0)
        return EmbeddingResponse(
            embeddings=embeddings,
            model_used=req.model,
            latency_ms=int((ended - started).total_seconds() * 1000),
            tokens_in=tokens_in,
            cost_usd=self._compute_cost(req.model, tokens_in, 0),
        )

    # ------------------------------------------------------------------
    # HTTP helpers
    # ------------------------------------------------------------------

    async def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        """POST JSON, retry on transient failures, return parsed body."""

        async def _do() -> dict[str, Any]:
            r = await self._get_client().post(
                path, json=payload, headers=self._default_headers()
            )
            self._raise_for_status(r)
            return r.json()

        return await retry_async(
            _do,
            max_attempts=3,
            base_delay=0.5,
            retriable=(httpx.NetworkError, httpx.TimeoutException, BackendRateLimitError),
            context=f"{self.name}.{path}",
        )

    def _raise_for_status(self, response: httpx.Response) -> None:
        """Convert HTTP errors to the right Nexus exception class.

        Auth / bad-request errors become :class:`NonRetriableError` so
        :func:`retry_async` stops immediately.  Rate limits and 5xx surface
        as retriable, with a ``Retry-After`` header (if present) attached
        to the exception so ``retry_async`` can honour the provider's hint.
        Every raise attaches a short human-facing ``hint`` where the fix
        is deterministic.
        """
        if 200 <= response.status_code < 300:
            return
        # Best-effort body for the error message
        body = ""
        try:
            body = response.text[:500]
        except Exception:  # noqa: BLE001
            pass
        if response.status_code in (401, 403):
            from nexus.utils.errors import format_error  # noqa: F401  (kept for docstring reference)

            api_key_env = getattr(self.config, "api_key_env", None)
            hint = (
                f"set ${api_key_env} in ~/.nexus/.env or export it"
                if api_key_env
                else "check credentials for this backend"
            )
            raise NonRetriableError(
                f"{self.name}: auth failed ({response.status_code}): {body}\n"
                f"  hint: {hint}"
            )
        if response.status_code in (400, 404, 422):
            hint = None
            if response.status_code == 404:
                hint = (
                    "check the model name — call `list_all_models` to see "
                    "what this backend actually serves"
                )
            elif response.status_code in (400, 422):
                hint = (
                    "request shape rejected — check message roles, tool "
                    "schemas, or response_format"
                )
            raise BackendBadRequestError(
                f"{self.name}: HTTP {response.status_code}: {body}",
                backend=self.name,
                hint=hint,
            )
        if response.status_code == 429:
            from nexus.utils.errors import parse_retry_after

            retry_after = parse_retry_after(response.headers.get("Retry-After"))
            raise BackendRateLimitError(
                f"{self.name}: rate limited: {body}",
                backend=self.name,
                hint=(
                    "provider is throttling — lower request rate or enable "
                    "cascade routing to a cheaper backend"
                ),
                retry_after=retry_after,
            )
        # 5xx and others: retriable
        raise httpx.HTTPStatusError(
            f"{self.name}: HTTP {response.status_code}: {body}",
            request=response.request,
            response=response,
        )

    # ------------------------------------------------------------------
    # Payload assembly
    # ------------------------------------------------------------------

    def _build_chat_payload(self, req: GenerationRequest, *, stream: bool) -> dict[str, Any]:
        bare = self._strip_prefix(req.model)
        payload: dict[str, Any] = {
            "model": bare,
            "messages": self._build_messages(req.messages, req.system),
            "stream": stream,
        }
        if req.temperature is not None:
            payload["temperature"] = req.temperature
        if req.max_tokens is not None:
            payload["max_tokens"] = req.max_tokens
        if req.top_p is not None:
            payload["top_p"] = req.top_p
        if req.stop:
            payload["stop"] = req.stop
        if req.seed is not None:
            payload["seed"] = req.seed
        if req.tools:
            payload["tools"] = [tool_to_openai_dict(t) for t in req.tools]
        if req.response_format is not None:
            payload["response_format"] = self._response_format_payload(req.response_format)
        return payload

    @staticmethod
    def _build_messages(messages: list[Message], system: str | None) -> list[dict[str, Any]]:
        wire = [message_to_openai_dict(m) for m in messages]
        if system:
            wire.insert(0, {"role": "system", "content": system})
        return wire

    @staticmethod
    def _response_format_payload(rf: ResponseFormat) -> dict[str, Any]:
        if rf.type == "text":
            return {"type": "text"}
        if rf.type == "json_object":
            return {"type": "json_object"}
        # json_schema
        return {
            "type": "json_schema",
            "json_schema": {
                "name": "response",
                "schema": rf.schema_ or {"type": "object"},
                "strict": True,
            },
        }


# ---------------------------------------------------------------------------
# Response parsing helpers
# ---------------------------------------------------------------------------


def _parse_openai_choice(
    data: dict[str, Any],
) -> tuple[str, list[ToolCall], FinishReason]:
    """Extract content + tool calls + finish reason from an OpenAI response."""
    choices = data.get("choices") or []
    if not choices:
        return "", [], "error"
    choice = choices[0]
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    tool_calls_raw = msg.get("tool_calls") or []
    tool_calls: list[ToolCall] = []
    for tc in tool_calls_raw:
        fn = tc.get("function") or {}
        tool_calls.append(
            ToolCall(
                id=tc.get("id") or "",
                name=fn.get("name") or "",
                arguments=parse_tool_call_arguments(fn.get("arguments", {})),
            )
        )
    finish_reason = _normalise_finish(choice.get("finish_reason"))
    if tool_calls and finish_reason == "stop":
        finish_reason = "tool_calls"
    return content, tool_calls, finish_reason


def _normalise_finish(raw: Any) -> FinishReason:
    """Coerce any provider's finish-reason string into our canonical set."""
    if raw in ("stop", "length", "tool_calls", "content_filter", "error", "cancelled"):
        return raw  # type: ignore[return-value]
    # OpenAI legacy sometimes returns "function_call"; Groq returns "eos_token".
    if raw == "function_call":
        return "tool_calls"
    if raw in ("eos_token", "end_turn"):
        return "stop"
    return "stop"


# Keep :class:`Tool` importable for adapters even though we don't use it
# directly in this file (they may need to construct one for schema tests).
_ = Tool  # noqa: F841
