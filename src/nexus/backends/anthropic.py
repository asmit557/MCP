"""Anthropic adapter — native ``/v1/messages`` API.

Anthropic uses a different wire format from OpenAI:

* Auth via ``x-api-key`` header (not ``Authorization: Bearer``).
* ``anthropic-version`` header required on every request.
* System prompt lives at the top level, not as a ``role: system`` message.
* Tool calls come back as ``content`` blocks with ``type: tool_use``, not
  a separate ``tool_calls`` field.
* Assistant messages can contain multiple content blocks (text + tool_use);
  the OpenAI-style single-string content is a projection.
* ``max_tokens`` is required (OpenAI treats it as optional).
* Streaming uses SSE with typed events (``message_start``, ``content_block_delta``,
  ``message_stop``) rather than raw deltas.

Rather than shoehorn all this into :class:`OpenAICompatibleBackend`, we
subclass :class:`BaseBackend` directly and translate at the boundary.

Native features we support: chat completions, streaming, tools,
vision (images embedded as ``{type: image, source: {...}}`` content
blocks — but Nexus's higher layers currently pass strings only).

Not supported yet: embeddings (Anthropic doesn't offer them),
message batches, prompt caching, computer-use tool.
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
    FinishReason,
    GenerationRequest,
    GenerationResponse,
    HealthStatus,
    Message,
    ModelInfo,
    TokenUsage,
    ToolCall,
    parse_tool_call_arguments,
)
from nexus.observability.tracing import utcnow
from nexus.utils.retry import NonRetriableError, retry_async

_log = structlog.get_logger(__name__)


_ANTHROPIC_VERSION = "2023-06-01"


class AnthropicBackend(BaseBackend):
    """Adapter for api.anthropic.com."""

    name: ClassVar[str] = "anthropic"
    kind: ClassVar = "cloud"
    supports_streaming: ClassVar = True
    supports_tools: ClassVar = True
    supports_structured_output: ClassVar = True
    """Anthropic doesn't expose a JSON-schema flag, but tool-use forces
    the model to emit a valid JSON payload — same effect for our
    :class:`StructuredOutputPipeline`."""
    supports_embeddings: ClassVar = False
    supports_vision: ClassVar = True

    default_base_url: ClassVar[str] = "https://api.anthropic.com"

    endpoint_messages: ClassVar[str] = "/v1/messages"
    endpoint_models: ClassVar[str] = "/v1/models"

    # ------------------------------------------------------------------
    # Auth + headers
    # ------------------------------------------------------------------

    def _default_headers(self) -> dict[str, str]:
        key = self._get_api_key()
        headers = {
            "Content-Type": "application/json",
            "anthropic-version": _ANTHROPIC_VERSION,
        }
        if key is not None:
            headers["x-api-key"] = key
        headers.update(dict(self.config.request_headers))
        return headers

    # ------------------------------------------------------------------
    # Health + catalogue
    # ------------------------------------------------------------------

    async def health(self) -> HealthStatus:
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
        out: list[ModelInfo] = []
        for item in payload.get("data", []):
            model_id = item.get("id")
            if not model_id:
                continue
            out.append(
                ModelInfo(
                    name=f"{self.name}/{model_id}",
                    provider=self.name,
                    family="claude",
                    supports_tools=True,
                    supports_vision=True,
                    supports_embeddings=False,
                )
            )
        return out

    # ------------------------------------------------------------------
    # Chat completions
    # ------------------------------------------------------------------

    async def generate(self, req: GenerationRequest) -> GenerationResponse:
        payload = self._build_message_payload(req, stream=False)
        started = utcnow()

        try:
            data = await self._post_json(self.endpoint_messages, payload)
        except NonRetriableError as exc:
            self._record_error(req, started, exc)
            raise
        except httpx.HTTPError as exc:
            self._record_error(req, started, exc)
            raise BackendUnavailableError(
                f"{self.name}: {exc}", backend=self.name, model=req.model
            ) from exc

        ended = utcnow()
        content, tool_calls, finish_reason = _parse_message_response(data)
        usage_raw = data.get("usage") or {}
        tokens_in = int(usage_raw.get("input_tokens", 0) or 0)
        tokens_out = int(usage_raw.get("output_tokens", 0) or 0)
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
        payload = self._build_message_payload(req, stream=True)
        started = utcnow()
        total_content: list[str] = []
        tokens_in = 0
        tokens_out = 0
        finish_reason: FinishReason | None = None

        try:
            async with self._get_client().stream(
                "POST",
                self.endpoint_messages,
                json=payload,
                headers=self._default_headers(),
            ) as response:
                self._raise_for_status(response)
                async for line in response.aiter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    data_str = line[6:].strip()
                    if not data_str:
                        continue
                    try:
                        event = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    event_type = event.get("type")

                    # message_start carries input usage.
                    if event_type == "message_start":
                        usage = (event.get("message") or {}).get("usage") or {}
                        tokens_in = int(usage.get("input_tokens", 0) or 0)
                    # content_block_delta carries the actual text pieces.
                    elif event_type == "content_block_delta":
                        delta = event.get("delta") or {}
                        if delta.get("type") == "text_delta":
                            piece = delta.get("text") or ""
                            if piece:
                                total_content.append(piece)
                                yield Chunk(content=piece, finish_reason=None)
                    # message_delta finalises usage + stop_reason.
                    elif event_type == "message_delta":
                        delta = event.get("delta") or {}
                        stop_reason = delta.get("stop_reason")
                        if stop_reason:
                            finish_reason = _normalise_stop_reason(stop_reason)
                        usage = event.get("usage") or {}
                        if usage:
                            tokens_out = int(usage.get("output_tokens", 0) or 0)
                    elif event_type == "message_stop":
                        yield Chunk(content="", finish_reason=finish_reason or "stop")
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
    # HTTP helpers
    # ------------------------------------------------------------------

    async def _post_json(
        self, path: str, payload: dict[str, Any]
    ) -> dict[str, Any]:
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
            retriable=(
                httpx.NetworkError,
                httpx.TimeoutException,
                BackendRateLimitError,
            ),
            context=f"{self.name}.{path}",
        )

    def _raise_for_status(self, response: httpx.Response) -> None:
        if 200 <= response.status_code < 300:
            return
        body = ""
        try:
            body = response.text[:500]
        except Exception:  # noqa: BLE001
            pass
        if response.status_code in (401, 403):
            raise NonRetriableError(
                f"{self.name}: auth failed ({response.status_code}): {body}\n"
                "  hint: set $ANTHROPIC_API_KEY in ~/.nexus/.env or export it"
            )
        if response.status_code in (400, 404, 422):
            hint = (
                "check the model name (Anthropic requires a full "
                "``claude-3-*`` model id)"
                if response.status_code == 404
                else "request shape rejected — check message roles / tool schemas"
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
                hint="Anthropic is throttling — respect the retry-after or "
                     "route to a cheaper backend",
                retry_after=retry_after,
            )
        raise httpx.HTTPStatusError(
            f"{self.name}: HTTP {response.status_code}: {body}",
            request=response.request,
            response=response,
        )

    def _record_error(
        self, req: GenerationRequest, started_at: Any, exc: Exception
    ) -> None:
        self._record_backend_call(
            req=req,
            started_at=started_at,
            ended_at=utcnow(),
            tokens_in=0,
            tokens_out=0,
            cost_usd=Decimal("0"),
            status="error",
            error=str(exc)[:500],
        )

    # ------------------------------------------------------------------
    # Payload assembly
    # ------------------------------------------------------------------

    def _build_message_payload(
        self, req: GenerationRequest, *, stream: bool
    ) -> dict[str, Any]:
        bare = self._strip_prefix(req.model)
        # Anthropic requires max_tokens.  Default to 4096 (well under any
        # model's cap) so callers who omit it still succeed.
        max_tokens = req.max_tokens if req.max_tokens is not None else 4096

        payload: dict[str, Any] = {
            "model": bare,
            "max_tokens": max_tokens,
            "messages": _messages_to_anthropic(req.messages),
            "stream": stream,
        }
        if req.system:
            payload["system"] = req.system
        if req.temperature is not None:
            payload["temperature"] = req.temperature
        if req.top_p is not None:
            payload["top_p"] = req.top_p
        if req.stop:
            payload["stop_sequences"] = req.stop
        if req.tools:
            payload["tools"] = [_tool_to_anthropic(t) for t in req.tools]
        # No native seed / response_format on Anthropic; ignored silently.
        return payload


# ---------------------------------------------------------------------------
# Wire-format translators
# ---------------------------------------------------------------------------


def _messages_to_anthropic(messages: list[Message]) -> list[dict[str, Any]]:
    """Convert Nexus messages to Anthropic's message format.

    Anthropic rejects ``role: system`` messages at the top level — the
    system prompt goes in a separate field.  We drop any system messages
    silently; callers should set ``req.system`` instead.

    Multimodal ``list[MessageContentPart]`` content is translated into
    Anthropic content blocks: ``text`` parts stay text; ``image_url``
    becomes ``{type: image, source: {type: url, url: ...}}``;
    ``image_base64`` becomes ``{type: image, source: {type: base64,
    media_type: image/*, data: ...}}``.

    Tool calls (assistant → tool) become ``content: [{type: tool_use, ...}]``
    blocks.  Tool results (tool → assistant) become ``role: user`` with
    ``content: [{type: tool_result, ...}]`` — Anthropic doesn't have a
    dedicated tool role.
    """
    out: list[dict[str, Any]] = []
    for msg in messages:
        if msg.role == "system":
            continue
        if msg.role == "tool":
            # Tool results are attached to a user turn.
            tool_content: Any
            if isinstance(msg.content, str):
                tool_content = msg.content or ""
            else:
                tool_content = _content_parts_to_anthropic(msg.content)
            out.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": getattr(msg, "tool_call_id", None) or "",
                            "content": tool_content,
                        }
                    ],
                }
            )
            continue
        if msg.role == "assistant" and msg.tool_calls:
            blocks: list[dict[str, Any]] = []
            text = _extract_text(msg.content)
            if text:
                blocks.append({"type": "text", "text": text})
            for tc in msg.tool_calls:
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": tc.id or "",
                        "name": tc.name,
                        "input": tc.arguments or {},
                    }
                )
            out.append({"role": "assistant", "content": blocks})
            continue
        # Regular user / assistant turn.
        if isinstance(msg.content, str):
            out.append({"role": msg.role, "content": msg.content or ""})
        else:
            out.append(
                {
                    "role": msg.role,
                    "content": _content_parts_to_anthropic(msg.content),
                }
            )
    return out


def _content_parts_to_anthropic(parts: list[Any]) -> list[dict[str, Any]]:
    """Convert :class:`MessageContentPart` list to Anthropic content blocks."""
    out: list[dict[str, Any]] = []
    for p in parts:
        if p.type == "text" and p.text is not None:
            out.append({"type": "text", "text": p.text})
        elif p.type == "image_url" and p.image_url is not None:
            url = p.image_url
            if url.startswith("data:"):
                # Anthropic accepts base64 blocks; peel the data URI.
                header, _, payload = url.partition(",")
                mime = "image/png"
                if header.startswith("data:") and ";" in header:
                    mime_part = header[5:].split(";", 1)[0].strip()
                    if mime_part:
                        mime = mime_part
                out.append(
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": mime,
                            "data": payload,
                        },
                    }
                )
            else:
                out.append(
                    {
                        "type": "image",
                        "source": {"type": "url", "url": url},
                    }
                )
        elif p.type == "image_base64" and p.image_base64 is not None:
            out.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": p.image_base64,
                    },
                }
            )
    return out


def _extract_text(content: str | list[Any]) -> str:
    """Concatenate text parts from a mixed content list, ignoring images."""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for p in content:
        if p.type == "text" and p.text is not None:
            parts.append(p.text)
    return "".join(parts)


def _tool_to_anthropic(tool: Any) -> dict[str, Any]:
    """Anthropic tool spec: ``{name, description, input_schema}``.

    OpenAI style is ``{type: function, function: {name, description, parameters}}``
    — Anthropic flattens it.
    """
    return {
        "name": tool.name,
        "description": tool.description or "",
        "input_schema": tool.parameters or {"type": "object", "properties": {}},
    }


def _parse_message_response(
    data: dict[str, Any],
) -> tuple[str, list[ToolCall], FinishReason]:
    """Extract content + tool calls + finish reason from a /v1/messages reply."""
    blocks = data.get("content") or []
    text_parts: list[str] = []
    tool_calls: list[ToolCall] = []
    for block in blocks:
        btype = block.get("type")
        if btype == "text":
            text_parts.append(block.get("text") or "")
        elif btype == "tool_use":
            tool_calls.append(
                ToolCall(
                    id=block.get("id") or "",
                    name=block.get("name") or "",
                    arguments=parse_tool_call_arguments(block.get("input") or {}),
                )
            )
    stop_reason = data.get("stop_reason")
    finish_reason = _normalise_stop_reason(stop_reason)
    if tool_calls and finish_reason == "stop":
        finish_reason = "tool_calls"
    return "".join(text_parts), tool_calls, finish_reason


def _normalise_stop_reason(raw: Any) -> FinishReason:
    """Anthropic's stop_reason → Nexus canonical set."""
    if raw == "end_turn":
        return "stop"
    if raw == "max_tokens":
        return "length"
    if raw == "tool_use":
        return "tool_calls"
    if raw == "stop_sequence":
        return "stop"
    if raw in ("stop", "length", "tool_calls", "content_filter", "error"):
        return raw  # type: ignore[return-value]
    return "stop"
