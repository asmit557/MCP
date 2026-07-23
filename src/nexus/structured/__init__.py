"""Structured output — guarantee schema-valid JSON from any model.

The public surface is :class:`StructuredOutputPipeline` with two entry points:

* :meth:`~StructuredOutputPipeline.generate_json` — schema in, dict out.
* :meth:`~StructuredOutputPipeline.generate_pydantic` — Pydantic model in,
  instance out.

Under the hood we combine three tiers of enforcement:

1. **Native provider APIs** — set ``response_format`` on the request; the
   adapter uses OpenAI's ``json_schema`` / Ollama's ``format`` field to
   constrain decoding at inference time.  Fastest and most reliable.
2. **JSON extraction + repair** — messy model outputs (code fences, prose
   before the JSON, unbalanced braces) go through :mod:`json_repair` for
   deterministic string-level fix-ups before ``json.loads``.
3. **Repair loop** — on parse or schema-validation failure, we re-prompt
   the model with the bad output + the specific error, up to a configurable
   number of attempts.
"""

from __future__ import annotations

from nexus.structured.json_repair import (
    ExtractedJSON,
    extract_json,
    parse_and_repair,
)
from nexus.structured.pipeline import (
    StructuredOutputError,
    StructuredOutputPipeline,
)

__all__ = [
    "ExtractedJSON",
    "StructuredOutputError",
    "StructuredOutputPipeline",
    "extract_json",
    "parse_and_repair",
]
