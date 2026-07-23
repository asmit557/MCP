"""Ollama adapter — native ``/api/*`` protocol.

Ollama does expose an OpenAI-compatible ``/v1/chat/completions`` endpoint,
but we use its **native** ``/api/chat`` (and friends) because:

* ``keep_alive`` — tell Ollama to hold a model in VRAM for N minutes after
  the last request.  Cuts cold-start latency on repeated calls.
* Streaming without SSE overhead — one JSON object per line, cleaner to
  parse than ``data: {...}\\n``.
* Model management — ``/api/pull`` streams download progress; ``/api/tags``
  lists installed models with size/parameter/quantisation metadata that
  ``/v1/models`` doesn't expose.
* ``/api/embeddings`` — natively supports batches of texts.

Wire reference: <https://github.com/ollama/ollama/blob/main/docs/api.md>
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from decimal import Decimal
from typing import Any, ClassVar

import httpx
import structlog

from nexus.backends.base import (
    BackendBadRequestError,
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
    MessageContentPart,
    ModelInfo,
    PullProgress,
    ResponseFormat,
    TokenUsage,
    Tool,
    ToolCall,
    parse_tool_call_arguments,
)
from nexus.observability.tracing import utcnow
from nexus.utils.retry import NonRetriableError, retry_async

_log = structlog.get_logger(__name__)


class OllamaBackend(BaseBackend):
    """Adapter for a local Ollama daemon.

    ``base_url`` is typically ``http://localhost:11434``.  All capability
    flags default to ``True`` because Ollama's inventory of hosted models
    covers text, code, vision (LLaVA, Qwen-VL), embeddings, and tools
    (Qwen 2.5, Llama 3.3).  Whether a *specific* model supports a specific
    capability is a per-model concern — the router asks
    :meth:`list_models` and filters.
    """

    name: ClassVar[str] = "ollama"
    kind: ClassVar = "local"
    supports_streaming: ClassVar = True
    supports_tools: ClassVar = True
    supports_structured_output: ClassVar = True
    supports_embeddings: ClassVar = True
    supports_vision: ClassVar = True

    # Ollama expects ``keep_alive`` as a Go-duration string ("10m", "1h").
    # We derive it from ``config.keep_alive_minutes``.

    # ------------------------------------------------------------------
    # Health + catalogue
    # ------------------------------------------------------------------

    async def health(self) -> HealthStatus:
        """Ollama exposes ``GET /api/version`` — a couple-hundred-byte
        response with the daemon's version.  Ideal cheap ping."""
        started = utcnow()
        try:
            r = await self._get_client().get("/api/version", timeout=5.0)
            r.raise_for_status()
            data = r.json()
            latency = int((utcnow() - started).total_seconds() * 1000)
            return HealthStatus(
                backend=self.name,
                reachable=True,
                latency_ms=latency,
                version=data.get("version"),
                checked_at=utcnow(),
            )
        except (httpx.NetworkError, httpx.TimeoutException, httpx.HTTPStatusError) as exc:
            return HealthStatus(
                backend=self.name,
                reachable=False,
                error=str(exc)[:200],
                checked_at=utcnow(),
            )

    async def list_models(self) -> list[ModelInfo]:
        """``GET /api/tags`` returns installed models with size / family /
        parameter / quantisation metadata."""
        try:
            r = await self._get_client().get("/api/tags")
            r.raise_for_status()
        except (httpx.NetworkError, httpx.TimeoutException):
            return []
        data = r.json()
        out: list[ModelInfo] = []
        for m in data.get("models", []) or []:
            details = m.get("details") or {}
            out.append(
                ModelInfo(
                    name=f"{self.name}/{m.get('name')}",
                    provider=self.name,
                    family=details.get("family"),
                    parameters_b=_parse_parameter_size(details.get("parameter_size")),
                    quantization=details.get("quantization_level"),
                    size_bytes=m.get("size"),
                    supports_tools=self._model_supports_tools(m.get("name", "")),
                    supports_vision=self._model_supports_vision(m.get("name", "")),
                    supports_embeddings=self._model_is_embedding(m.get("name", "")),
                )
            )
        return out

    # ------------------------------------------------------------------
    # Chat completion
    # ------------------------------------------------------------------

    async def generate(self, req: GenerationRequest) -> GenerationResponse:
        payload = self._build_chat_payload(req, stream=False)
        started = utcnow()

        try:
            data = await self._post_json("/api/chat", payload)
        except NonRetriableError:
            self._record_error(req, started, "auth or bad request")
            raise
        except httpx.HTTPError as exc:
            self._record_error(req, started, str(exc))
            raise BackendUnavailableError(
                f"{self.name}: {exc}", backend=self.name, model=req.model
            ) from exc

        ended = utcnow()

        msg = data.get("message") or {}
        content = msg.get("content") or ""
        tool_calls_raw = msg.get("tool_calls") or []
        tool_calls: list[ToolCall] = [
            ToolCall(
                id=str(tc.get("id") or _synthesise_tool_call_id(i)),
                name=(tc.get("function") or {}).get("name") or tc.get("name") or "",
                arguments=parse_tool_call_arguments(
                    (tc.get("function") or {}).get("arguments") or tc.get("arguments") or {}
                ),
            )
            for i, tc in enumerate(tool_calls_raw)
        ]

        tokens_in = int(data.get("prompt_eval_count") or 0)
        tokens_out = int(data.get("eval_count") or 0)
        # Ollama returns 0 cost — it's local.  Kept via helper for symmetry.
        cost = self._compute_cost(req.model, tokens_in, tokens_out)

        finish_reason: FinishReason = "tool_calls" if tool_calls else "stop"
        if data.get("done_reason") == "length":
            finish_reason = "length"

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
                "keep_alive_minutes": self.config.keep_alive_minutes,
            },
            response_summary={
                "content_length": len(content),
                "tool_call_count": len(tool_calls),
                "finish_reason": finish_reason,
                "total_duration_ns": data.get("total_duration"),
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
        started = utcnow()
        content_pieces: list[str] = []
        tokens_in = 0
        tokens_out = 0
        finish_reason: FinishReason | None = None

        try:
            async with self._get_client().stream(
                "POST", "/api/chat", json=payload
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        _log.debug("ollama.stream_bad_json", sample=line[:200])
                        continue

                    msg = event.get("message") or {}
                    piece = msg.get("content") or ""
                    if piece:
                        content_pieces.append(piece)

                    done = bool(event.get("done"))
                    if done:
                        tokens_in = int(event.get("prompt_eval_count") or 0)
                        tokens_out = int(event.get("eval_count") or 0)
                        finish_reason = (
                            "length"
                            if event.get("done_reason") == "length"
                            else "stop"
                        )
                    if piece or done:
                        yield Chunk(
                            content=piece,
                            finish_reason=finish_reason if done else None,
                            usage=(
                                TokenUsage(tokens_in=tokens_in, tokens_out=tokens_out)
                                if done
                                else None
                            ),
                        )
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
                status="success" if finish_reason is not None else "error",
                request_summary={
                    "model": req.model,
                    "message_count": len(req.messages),
                    "streaming": True,
                    "keep_alive_minutes": self.config.keep_alive_minutes,
                },
                response_summary={
                    "content_length": sum(len(p) for p in content_pieces),
                    "finish_reason": finish_reason,
                },
            )

    # ------------------------------------------------------------------
    # Embeddings
    # ------------------------------------------------------------------

    async def embed(self, req: EmbeddingRequest) -> EmbeddingResponse:
        bare = self._strip_prefix(req.model)
        started = utcnow()
        # Ollama supports either single-string or batch: modern API accepts
        # ``input`` (list); older builds needed ``prompt`` (string).  We
        # always send the modern shape and fall back on 400.
        try:
            data = await self._post_json(
                "/api/embed",
                {"model": bare, "input": req.inputs},
            )
        except BackendBadRequestError:
            # Legacy fallback — one call per input.
            data = {"embeddings": []}
            for text in req.inputs:
                legacy = await self._post_json(
                    "/api/embeddings",
                    {"model": bare, "prompt": text},
                )
                data["embeddings"].append(legacy.get("embedding") or [])

        ended = utcnow()
        embeddings = data.get("embeddings") or []
        return EmbeddingResponse(
            embeddings=embeddings,
            model_used=req.model,
            latency_ms=int((ended - started).total_seconds() * 1000),
            tokens_in=0,
            cost_usd=Decimal("0"),
        )

    # ------------------------------------------------------------------
    # Model management
    # ------------------------------------------------------------------

    async def pull_model(self, name: str) -> AsyncIterator[PullProgress]:
        """Stream download progress as Ollama pulls a model.

        Response is newline-delimited JSON: ``{"status": ..., "completed": N,
        "total": M, ...}``.  We surface each event as a
        :class:`PullProgress`.
        """
        bare = name.split("/", 1)[-1] if name.startswith(f"{self.name}/") else name
        async with self._get_client().stream(
            "POST", "/api/pull", json={"name": bare, "stream": True}
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                yield PullProgress(
                    status=event.get("status") or "progress",
                    bytes_downloaded=int(event.get("completed") or 0),
                    bytes_total=int(event.get("total") or 0),
                    detail=event.get("digest"),
                )

    async def unload_model(self, name: str) -> None:
        """Force-unload a model by setting ``keep_alive=0`` in an empty chat.

        Ollama has no direct "unload" endpoint; this is the documented
        idiom.  We send a one-token empty generation and discard the result.
        """
        bare = self._strip_prefix(name)
        payload = {"model": bare, "messages": [], "keep_alive": 0}
        try:
            await self._post_json("/api/chat", payload)
        except Exception as exc:  # noqa: BLE001
            _log.warning("ollama.unload_failed", model=bare, error=str(exc))

    # ------------------------------------------------------------------
    # Payload assembly
    # ------------------------------------------------------------------

    def _build_chat_payload(self, req: GenerationRequest, *, stream: bool) -> dict[str, Any]:
        bare = self._strip_prefix(req.model)
        payload: dict[str, Any] = {
            "model": bare,
            "messages": [_message_to_ollama(m) for m in req.messages],
            "stream": stream,
            "keep_alive": f"{self.config.keep_alive_minutes}m",
        }
        if req.system:
            payload["messages"].insert(0, {"role": "system", "content": req.system})

        options: dict[str, Any] = {}
        if req.temperature is not None:
            options["temperature"] = req.temperature
        if req.max_tokens is not None:
            options["num_predict"] = req.max_tokens
        if req.top_p is not None:
            options["top_p"] = req.top_p
        if req.stop:
            options["stop"] = req.stop
        if req.seed is not None:
            options["seed"] = req.seed
        if options:
            payload["options"] = options

        if req.tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in req.tools
            ]

        if req.response_format is not None:
            payload["format"] = _format_payload(req.response_format)

        return payload

    # ------------------------------------------------------------------
    # HTTP helpers
    # ------------------------------------------------------------------

    async def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        async def _do() -> dict[str, Any]:
            r = await self._get_client().post(path, json=payload)
            if r.status_code == 404:
                # 404 on /api/embed means old Ollama build; caller retries
                # against /api/embeddings.
                raise BackendBadRequestError(
                    f"{self.name}: HTTP 404 for {path}", backend=self.name
                )
            if r.status_code in (400, 422):
                raise BackendBadRequestError(
                    f"{self.name}: HTTP {r.status_code}: {r.text[:500]}",
                    backend=self.name,
                )
            r.raise_for_status()
            return r.json()

        return await retry_async(
            _do,
            max_attempts=3,
            base_delay=0.5,
            retriable=(httpx.NetworkError, httpx.TimeoutException, httpx.HTTPStatusError),
            context=f"{self.name}.{path}",
        )

    # ------------------------------------------------------------------
    # Failure helpers
    # ------------------------------------------------------------------

    def _record_error(self, req: GenerationRequest, started_at: Any, detail: str) -> None:
        self._record_backend_call(
            req=req,
            started_at=started_at,
            ended_at=utcnow(),
            tokens_in=0,
            tokens_out=0,
            cost_usd=Decimal("0"),
            status="error",
            error=detail[:500],
        )

    # ------------------------------------------------------------------
    # Capability heuristics — Ollama's /api/tags doesn't say which models
    # support tools, vision, or are embedding-only, so we sniff on name.
    # These are best-effort; the router treats them as hints, not truth.
    # ------------------------------------------------------------------

    @staticmethod
    def _model_supports_tools(name: str) -> bool:
        n = name.lower()
        return any(
            fam in n
            for fam in ("qwen2.5", "qwen3", "llama3.1", "llama3.3", "hermes", "mistral-nemo")
        )

    @staticmethod
    def _model_supports_vision(name: str) -> bool:
        n = name.lower()
        return any(
            fam in n
            for fam in ("llava", "bakllava", "moondream", "llama3.2-vision", "qwen2-vl", "qwen2.5-vl")
        )

    @staticmethod
    def _model_is_embedding(name: str) -> bool:
        n = name.lower()
        return any(
            fam in n
            for fam in ("embed", "nomic-embed", "mxbai-embed", "snowflake-arctic-embed")
        )


# =============================================================================
# Wire helpers
# =============================================================================


def _message_to_ollama(m: Message) -> dict[str, Any]:
    """Ollama accepts OpenAI-shaped messages but with ``images`` for vision
    (base64 list) instead of content parts."""
    out: dict[str, Any] = {"role": m.role}

    if isinstance(m.content, str):
        out["content"] = m.content
    else:
        text_parts: list[str] = []
        image_b64s: list[str] = []
        for p in m.content:
            if p.type == "text" and p.text:
                text_parts.append(p.text)
            elif p.type == "image_base64" and p.image_base64:
                image_b64s.append(p.image_base64)
            elif p.type == "image_url" and p.image_url:
                # Ollama can't fetch URLs itself; caller must inline as base64
                # for local vision models.  We record a placeholder so tests
                # notice.
                text_parts.append(f"[image_url:{p.image_url}]")
        out["content"] = "\n".join(text_parts)
        if image_b64s:
            out["images"] = image_b64s

    if m.tool_call_id:
        out["tool_call_id"] = m.tool_call_id
    if m.tool_calls:
        out["tool_calls"] = [
            {
                "function": {
                    "name": tc.name,
                    "arguments": tc.arguments,
                }
            }
            for tc in m.tool_calls
        ]
    return out


def _format_payload(rf: ResponseFormat) -> Any:
    """Ollama's ``format`` field: ``"json"`` for any JSON, or the JSON schema
    dict for schema-constrained decoding."""
    if rf.type == "text":
        return None
    if rf.type == "json_object":
        return "json"
    return rf.schema_ or {"type": "object"}


def _parse_parameter_size(raw: Any) -> float | None:
    """``"7B"`` → ``7.0``.  ``"7.5B"`` → ``7.5``.  Anything unparseable → None."""
    if not raw or not isinstance(raw, str):
        return None
    s = raw.strip().rstrip("Bb").replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


def _synthesise_tool_call_id(idx: int) -> str:
    """Ollama doesn't always attach IDs to tool calls; we generate ones so
    downstream tool-response messages can still reference them."""
    return f"call_{idx:04d}"


# Keep :class:`MessageContentPart` importable in case a test constructs one
# by name; without this line the linter thinks it's unused.
_ = MessageContentPart, Tool
