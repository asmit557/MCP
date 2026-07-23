"""Backends — one adapter per model provider, all speaking a common protocol.

The public surface is the abstract type layer (:class:`Backend`,
:class:`GenerationRequest`, :class:`GenerationResponse`, message + tool
records).  Concrete adapters live in submodules; the registry composes them.

M1 concrete adapters: :class:`OllamaBackend`, :class:`OpenAIBackend`,
:class:`GroqBackend`.  Later milestones extend with LM Studio, llama.cpp,
vLLM, MLX, Anthropic, Together, Fireworks, DeepSeek, Gemini, OpenRouter,
Mistral, Cohere — one adapter each.
"""

from __future__ import annotations

from nexus.backends.base import (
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
    Role,
    TokenUsage,
    Tool,
    ToolCall,
)
from nexus.backends.ollama import OllamaBackend
from nexus.backends.openai_compat import OpenAICompatibleBackend

__all__ = [
    # Base
    "BaseBackend",
    # Records
    "Chunk",
    "EmbeddingRequest",
    "EmbeddingResponse",
    "FinishReason",
    "GenerationRequest",
    "GenerationResponse",
    "HealthStatus",
    "Message",
    "MessageContentPart",
    "ModelInfo",
    "PullProgress",
    "ResponseFormat",
    "Role",
    "TokenUsage",
    "Tool",
    "ToolCall",
    # Concrete adapters exposed at package level
    "OllamaBackend",
    "OpenAICompatibleBackend",
]
