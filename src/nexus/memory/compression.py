"""Context compression + infinite context via map-reduce (F26, F27).

Two capabilities:

* :meth:`ContextCompressor.compress` — shrink a single document to fit a
  target token budget.  Summarisation via the router pipeline.
* :meth:`ContextCompressor.process_long` — answer a *question* about an
  arbitrarily long document.  Either:

  - ``focused`` (embeddings available): embed the doc's chunks + the
    question, retrieve top-k relevant chunks, answer from those.  Fast,
    precise, cheap.
  - ``map_reduce`` (no embeddings needed): parallel per-chunk question-guided
    extraction, then a reduce step answers over the concatenated extracts.
    Thorough, tolerates any input size, more expensive.
  - ``auto`` (default): focused when embeddings configured, else map_reduce.

Chunking
--------

Boundary-aware: attempt to break at paragraph (``\\n\\n``) → line (``\\n``) →
sentence (``. ``) → space.  Falls back to hard-slice only if none apply
within the chunk window.  Overlap is enforced so a fact split across chunk
boundaries lands intact in one of them.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

import structlog

from nexus.embeddings.service import (
    EmbeddingError,
    EmbeddingService,
    EmbeddingUnavailableError,
)
from nexus.router.base import RouteConstraints
from nexus.router.pipeline import RouterPipeline
from nexus.utils.async_helpers import gather_with_concurrency
from nexus.utils.tokens import count_tokens
from nexus.vectorstore.utils import batch_cosine_similarity

_log = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CompressionResult:
    """What :meth:`ContextCompressor.compress` returns."""

    original_chars: int
    compressed_chars: int
    compressed_text: str
    original_tokens: int
    compressed_tokens: int
    mode_used: str
    """``"passthrough"`` when the input already fit, else ``"summarize"``."""
    cost_usd: Decimal
    latency_ms: int
    ratio: float
    """``compressed / original`` at the char level.  Lower is more compressed."""


@dataclass(frozen=True, slots=True)
class LongContextResult:
    """What :meth:`ContextCompressor.process_long` returns."""

    answer: str
    chunks_total: int
    chunks_used: int
    mode_used: str
    tokens_in: int
    tokens_out: int
    cost_usd: Decimal
    latency_ms: int
    citations: list[str]
    """Excerpts from the source chunks used to formulate the answer.
    In ``focused`` mode these are the retrieved chunks (truncated for
    display); in ``map_reduce`` they're the per-chunk extract summaries."""


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

_SUMMARIZE_PROMPT = (
    "Summarise the following text.  Preserve key facts, entities, "
    "decisions, and explicit context.  Third-person, factual tone.  "
    "Aim for roughly {target_words} words.\n\n"
    "Text:\n{text}\n\n"
    "Summary:"
)

_MAP_EXTRACT_PROMPT = (
    "Extract information from the following text that is directly relevant "
    "to the question.  Be concise; list only facts, not commentary.\n"
    "If nothing in this excerpt bears on the question, reply with the "
    "single word 'IRRELEVANT'.\n\n"
    "Question: {question}\n\n"
    "Text:\n{chunk}\n\n"
    "Relevant facts:"
)

_ANSWER_FROM_CONTEXT_PROMPT = (
    "Answer the question using ONLY the provided context.  If the answer "
    "isn't in the context, say 'not enough information in the provided context'.  "
    "Be concise.\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}\n\n"
    "Answer:"
)


# ---------------------------------------------------------------------------
# Compressor
# ---------------------------------------------------------------------------


class ContextCompressor:
    """Compression + long-document Q&A via the router pipeline."""

    def __init__(
        self,
        pipeline: RouterPipeline,
        embeddings: EmbeddingService | None = None,
        *,
        default_model: str | None = None,
        concurrency: int = 4,
    ) -> None:
        """
        Args:
            pipeline:      RouterPipeline for all generation.
            embeddings:    Optional embedding service.  Enables ``focused``
                           mode in :meth:`process_long`.  ``None`` → falls
                           back to ``map_reduce``.
            default_model: Qualified model to prefer for compression.
                           Typically a small local model (compression is
                           high-volume, low-quality-sensitive work).  ``None``
                           lets the router decide.
            concurrency:   Bound on parallel map calls in map_reduce mode.
                           4 is safe for local backends; raise for cloud
                           batching if you can absorb the rate.
        """
        self._pipeline = pipeline
        self._embeddings = embeddings
        self._default_model = default_model
        self._concurrency = max(1, int(concurrency))

    # ------------------------------------------------------------------
    # F26: single-document compression
    # ------------------------------------------------------------------

    async def compress(
        self,
        text: str,
        *,
        target_tokens: int = 500,
        model: str | None = None,
    ) -> CompressionResult:
        """Summarise ``text`` to fit within ``target_tokens``.

        Returns a passthrough result (no model call) when the input already
        fits.  Otherwise fires one summarisation call.
        """
        start = time.time()
        original_chars = len(text)
        original_tokens = count_tokens(text)

        # Fast path: no compression needed.
        if original_tokens <= target_tokens:
            return CompressionResult(
                original_chars=original_chars,
                compressed_chars=original_chars,
                compressed_text=text,
                original_tokens=original_tokens,
                compressed_tokens=original_tokens,
                mode_used="passthrough",
                cost_usd=Decimal("0"),
                latency_ms=0,
                ratio=1.0,
            )

        # Rough token → word conversion (LLM output tokens ≈ 0.75 × words).
        target_words = max(50, int(target_tokens * 0.75))
        # Cap input at ~20k chars to protect the pipeline from monster prompts.
        # Callers with truly huge input should use :meth:`process_long` instead.
        truncated_input = text[:20000]
        prompt = _SUMMARIZE_PROMPT.format(
            target_words=target_words,
            text=truncated_input,
        )
        constraints = _pinned(model or self._default_model)

        response = await self._pipeline.run(
            prompt=prompt,
            temperature=0.2,
            max_tokens=target_tokens + 100,  # small headroom
            constraints=constraints,
        )

        compressed_text = response.content.strip()
        return CompressionResult(
            original_chars=original_chars,
            compressed_chars=len(compressed_text),
            compressed_text=compressed_text,
            original_tokens=original_tokens,
            compressed_tokens=count_tokens(compressed_text),
            mode_used="summarize",
            cost_usd=response.cost_usd,
            latency_ms=int((time.time() - start) * 1000),
            ratio=len(compressed_text) / max(original_chars, 1),
        )

    # ------------------------------------------------------------------
    # F27: infinite context via map-reduce or focused retrieval
    # ------------------------------------------------------------------

    async def process_long(
        self,
        text: str,
        question: str,
        *,
        mode: Literal["focused", "map_reduce", "auto"] = "auto",
        chunk_size: int = 2000,
        chunk_overlap: int = 200,
        top_k: int = 5,
        model: str | None = None,
    ) -> LongContextResult:
        """Answer ``question`` about ``text`` regardless of length."""
        start = time.time()
        resolved_mode = mode
        if resolved_mode == "auto":
            resolved_mode = "focused" if self._embeddings is not None else "map_reduce"

        chunks = _chunk_text(text, chunk_size, chunk_overlap)

        if resolved_mode == "focused":
            if self._embeddings is None:
                _log.debug("compression.focused_without_embeddings_fallback")
                return await self._process_map_reduce(
                    question, chunks, model, start
                )
            try:
                return await self._process_focused(
                    question, chunks, top_k, model, start
                )
            except (EmbeddingError, EmbeddingUnavailableError) as exc:
                _log.info(
                    "compression.embed_failed_falling_back",
                    error=str(exc)[:200],
                )
                return await self._process_map_reduce(
                    question, chunks, model, start
                )
        return await self._process_map_reduce(question, chunks, model, start)

    # ==================================================================
    # Internals
    # ==================================================================

    async def _process_focused(
        self,
        question: str,
        chunks: list[str],
        top_k: int,
        model: str | None,
        start: float,
    ) -> LongContextResult:
        assert self._embeddings is not None
        # Batch-embed everything.  Embed the question separately to reuse
        # its vector against the chunk vectors.
        chunk_vectors = await self._embeddings.embed(chunks)
        query_vector = await self._embeddings.embed_one(question)

        # Score + pick top-k.
        scores = batch_cosine_similarity(query_vector, chunk_vectors)
        # Preserve original ordering after picking indices so the final
        # context reads chronologically — models handle "narrative order"
        # better than "similarity order".
        indexed = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        top_indices = sorted(i for i, _ in indexed[: max(1, top_k)])
        top_chunks = [chunks[i] for i in top_indices]

        context = "\n\n---\n\n".join(top_chunks)
        prompt = _ANSWER_FROM_CONTEXT_PROMPT.format(
            context=context, question=question
        )
        constraints = _pinned(model or self._default_model)
        response = await self._pipeline.run(
            prompt=prompt,
            temperature=0.3,
            constraints=constraints,
        )

        return LongContextResult(
            answer=response.content.strip(),
            chunks_total=len(chunks),
            chunks_used=len(top_chunks),
            mode_used="focused",
            tokens_in=response.usage.tokens_in,
            tokens_out=response.usage.tokens_out,
            cost_usd=response.cost_usd,
            latency_ms=int((time.time() - start) * 1000),
            citations=[_snippet(c) for c in top_chunks],
        )

    async def _process_map_reduce(
        self,
        question: str,
        chunks: list[str],
        model: str | None,
        start: float,
    ) -> LongContextResult:
        constraints = _pinned(model or self._default_model)

        async def _map_one(chunk: str) -> tuple[str, int, int, Decimal]:
            r = await self._pipeline.run(
                prompt=_MAP_EXTRACT_PROMPT.format(question=question, chunk=chunk),
                temperature=0.1,
                max_tokens=300,
                constraints=constraints,
            )
            return (
                r.content.strip(),
                r.usage.tokens_in,
                r.usage.tokens_out,
                r.cost_usd,
            )

        map_results = await gather_with_concurrency(
            self._concurrency,
            [_map_one(c) for c in chunks],
            return_exceptions=True,
        )

        total_cost = Decimal("0")
        total_tokens_in = 0
        total_tokens_out = 0
        extracts: list[str] = []
        for item in map_results:
            if isinstance(item, BaseException):
                _log.debug("compression.map_chunk_failed", error=str(item)[:200])
                continue
            content, tin, tout, cost = item
            # Skip the "IRRELEVANT" sentinel — no signal for the reducer.
            if content.strip().upper() != "IRRELEVANT":
                extracts.append(content)
            total_cost += cost
            total_tokens_in += tin
            total_tokens_out += tout

        if not extracts:
            # Every chunk voted IRRELEVANT (or failed).  Return an honest
            # "not enough information" without wasting a reduce call.
            return LongContextResult(
                answer="not enough information in the provided context",
                chunks_total=len(chunks),
                chunks_used=0,
                mode_used="map_reduce",
                tokens_in=total_tokens_in,
                tokens_out=total_tokens_out,
                cost_usd=total_cost,
                latency_ms=int((time.time() - start) * 1000),
                citations=[],
            )

        # Reduce: answer the question from the assembled extracts.
        combined = "\n\n".join(f"- {e}" for e in extracts)
        response = await self._pipeline.run(
            prompt=_ANSWER_FROM_CONTEXT_PROMPT.format(
                context=combined, question=question
            ),
            temperature=0.3,
            constraints=constraints,
        )
        total_cost += response.cost_usd
        total_tokens_in += response.usage.tokens_in
        total_tokens_out += response.usage.tokens_out

        return LongContextResult(
            answer=response.content.strip(),
            chunks_total=len(chunks),
            chunks_used=len(extracts),
            mode_used="map_reduce",
            tokens_in=total_tokens_in,
            tokens_out=total_tokens_out,
            cost_usd=total_cost,
            latency_ms=int((time.time() - start) * 1000),
            citations=[_snippet(e) for e in extracts[:5]],
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split ``text`` into overlapping chunks, preferring boundary breaks.

    Break preference (best → worst): paragraph, line, sentence, space.
    Falls back to hard slice if none of those appear in the last half of
    the chunk window.

    Overlap ensures a fact split across a chunk boundary lands intact in
    at least one chunk — useful for retrieval tasks.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    total_len = len(text)

    while start < total_len:
        end = min(start + chunk_size, total_len)
        if end < total_len:
            # Try each separator from best to worst; take the LAST occurrence
            # within [start + half_window, end] so we consume as much as
            # possible per chunk.
            search_from = start + chunk_size // 2
            for sep in ("\n\n", "\n", ". ", " "):
                pos = text.rfind(sep, search_from, end)
                if pos != -1:
                    end = pos + len(sep)
                    break

        chunks.append(text[start:end])
        if end >= total_len:
            break
        # Move forward by (chunk_size - overlap), but never backward and never
        # zero (that'd be an infinite loop on pathological input).
        next_start = end - max(0, overlap)
        start = max(next_start, start + 1)

    return chunks


def _snippet(text: str, limit: int = 150) -> str:
    """Truncate a citation for display."""
    stripped = " ".join(text.strip().split())
    if len(stripped) <= limit:
        return stripped
    return stripped[:limit] + "…"


def _pinned(model: str | None) -> RouteConstraints | None:
    """Build a :class:`RouteConstraints` preferring ``model`` (or ``None``)."""
    if not model:
        return None
    return RouteConstraints(prefer_models=[model])
