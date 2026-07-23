"""StructuredOutputPipeline — schema-valid JSON from any model.

Composed of three layers, applied in order per attempt:

1. **Ask nicely** — the request goes out with ``response_format`` set, so
   provider-native structured output modes (OpenAI ``json_schema``, Ollama
   ``format``) constrain decoding.  We also prepend the schema to the system
   prompt so models without native support still know what shape we want.
2. **Extract + repair** — the raw output flows through :func:`extract_json`,
   which strips code fences, comments, and trailing commas.
3. **Validate** — the parsed value is checked against the JSON schema (or
   the Pydantic model's schema).  If valid, we return.

If any step fails, we re-prompt the model with the *specific error* — this
is what lets local models like Llama 3.1 get back on track after a first
half-cooked attempt.  Bounded by ``max_repair_attempts``.

The pipeline uses the shared :class:`RouterPipeline` under the hood, so it
gets the fallback chain, cache, and trace attachment "for free".  A
successful structured-output response is cache-eligible just like any other.
"""

from __future__ import annotations

import json
from typing import Any

import jsonschema
import structlog
from pydantic import BaseModel, ValidationError

from nexus.backends.base import GenerationResponse, ResponseFormat
from nexus.router.base import RouteConstraints
from nexus.router.pipeline import RouterPipeline
from nexus.structured.json_repair import extract_json

_log = structlog.get_logger(__name__)


class StructuredOutputError(Exception):
    """Raised when every attempt (including repair) failed.

    Includes ``.attempts`` for callers that want to log or surface how many
    tries were made, and ``.last_output`` with the final raw string so users
    can inspect what the model produced.
    """

    def __init__(
        self,
        message: str,
        *,
        attempts: int,
        last_output: str | None = None,
        last_error: str | None = None,
    ) -> None:
        super().__init__(message)
        self.attempts = attempts
        self.last_output = last_output
        self.last_error = last_error


class StructuredOutputPipeline:
    """Orchestrator: prompt → structured output, with repair retries."""

    def __init__(
        self,
        router_pipeline: RouterPipeline,
        *,
        max_repair_attempts: int = 2,
    ) -> None:
        self._pipeline = router_pipeline
        self._max_repair_attempts = max_repair_attempts

    # ------------------------------------------------------------------
    # Public API — JSON schema
    # ------------------------------------------------------------------

    async def generate_json(
        self,
        prompt: str,
        schema: dict[str, Any],
        *,
        system: str | None = None,
        task_type: str | None = None,
        temperature: float = 0.0,
        constraints: RouteConstraints | None = None,
    ) -> tuple[dict[str, Any] | list[Any], GenerationResponse]:
        """Generate a JSON value validating against ``schema``.

        Returns ``(parsed_value, generation_response)``.  ``parsed_value`` is
        whatever the schema describes — usually a dict, but a top-level
        array schema returns a list.
        """
        prepared_system = _prepend_schema_to_system(system, schema)
        response_format = ResponseFormat(type="json_schema", schema_=schema)

        last_output: str | None = None
        last_error: str | None = None

        for attempt in range(self._max_repair_attempts + 1):
            if attempt == 0:
                current_prompt = prompt
                current_temperature = temperature
                # Native structured-output on first attempt.
                current_format: ResponseFormat | None = response_format
            else:
                # Repair pass: reprompt with the error + previous output.
                current_prompt = _build_repair_prompt(
                    original_prompt=prompt,
                    bad_output=last_output or "",
                    error=last_error or "unknown error",
                    schema=schema,
                )
                # Deterministic on repair — reduces variance in the retry.
                current_temperature = 0.0
                # Ask for JSON in general; the schema is already in the prompt.
                current_format = ResponseFormat(type="json_object")

            response = await self._pipeline.run(
                prompt=current_prompt,
                system=prepared_system,
                task_type=task_type,
                temperature=current_temperature,
                response_format=current_format,
                constraints=constraints,
            )

            extraction = extract_json(response.content)
            if extraction.error is not None:
                last_output = response.content
                last_error = extraction.error
                _log.info(
                    "structured.parse_failed",
                    attempt=attempt,
                    error=last_error[:200],
                )
                continue

            valid, validation_error = _validate_against_schema(extraction.value, schema)
            if not valid:
                last_output = response.content
                last_error = f"schema validation: {validation_error}"
                _log.info(
                    "structured.validation_failed",
                    attempt=attempt,
                    error=last_error[:200],
                )
                continue

            if attempt > 0:
                _log.info("structured.repair_succeeded", attempt=attempt)
            return extraction.value, response

        raise StructuredOutputError(
            f"Failed to produce valid JSON after {self._max_repair_attempts + 1} attempts. "
            f"Last error: {last_error}",
            attempts=self._max_repair_attempts + 1,
            last_output=last_output,
            last_error=last_error,
        )

    # ------------------------------------------------------------------
    # Public API — Pydantic model
    # ------------------------------------------------------------------

    async def generate_pydantic(
        self,
        prompt: str,
        model_class: type[BaseModel],
        *,
        system: str | None = None,
        task_type: str | None = None,
        temperature: float = 0.0,
        constraints: RouteConstraints | None = None,
    ) -> tuple[BaseModel, GenerationResponse]:
        """Generate an instance of ``model_class``.

        Runs :meth:`generate_json` against the model's JSON schema, then
        validates + instantiates via ``model_class.model_validate``.
        Pydantic's own validation errors trigger one extra repair attempt so
        model-side quirks (int-as-string, missing optionals) get one shot
        at correction.
        """
        schema = model_class.model_json_schema()

        parsed, response = await self.generate_json(
            prompt=prompt,
            schema=schema,
            system=system,
            task_type=task_type,
            temperature=temperature,
            constraints=constraints,
        )

        try:
            instance = model_class.model_validate(parsed)
        except ValidationError as exc:
            # Pydantic caught something jsonschema missed (rare — usually
            # a coercion rule difference).  One repair round with the
            # pydantic error text.
            _log.info(
                "structured.pydantic_validation_failed",
                error=str(exc)[:200],
            )
            repair_prompt = _build_repair_prompt(
                original_prompt=prompt,
                bad_output=json.dumps(parsed, default=str),
                error=f"pydantic validation: {exc}",
                schema=schema,
            )
            response = await self._pipeline.run(
                prompt=repair_prompt,
                system=_prepend_schema_to_system(system, schema),
                task_type=task_type,
                temperature=0.0,
                response_format=ResponseFormat(type="json_object"),
                constraints=constraints,
            )
            extraction = extract_json(response.content)
            if extraction.error is not None:
                raise StructuredOutputError(
                    f"pydantic repair extraction failed: {extraction.error}",
                    attempts=self._max_repair_attempts + 2,
                    last_output=response.content,
                    last_error=extraction.error,
                ) from exc
            try:
                instance = model_class.model_validate(extraction.value)
            except ValidationError as exc2:
                raise StructuredOutputError(
                    f"pydantic validation failed after repair: {exc2}",
                    attempts=self._max_repair_attempts + 2,
                    last_output=response.content,
                    last_error=str(exc2),
                ) from exc2

        return instance, response


# =============================================================================
# Helpers
# =============================================================================


def _prepend_schema_to_system(system: str | None, schema: dict[str, Any]) -> str:
    """Assemble a system message that instructs the model to emit JSON.

    Even when native structured output is available, models produce
    higher-quality outputs when the schema is also visible in the prompt.
    The user's own system message (if any) is preserved above the schema
    instruction so their persona/tone still applies.
    """
    instruction = (
        "You must respond with valid JSON matching this JSON Schema. "
        "Return only the JSON — no prose, no markdown, no code fences.\n\n"
        f"Schema:\n{json.dumps(schema, indent=2)}"
    )
    if system:
        return f"{system}\n\n---\n\n{instruction}"
    return instruction


def _build_repair_prompt(
    *,
    original_prompt: str,
    bad_output: str,
    error: str,
    schema: dict[str, Any],
) -> str:
    """Ask the model to fix its previous JSON output.

    We include the original ask, the malformed output, and the specific
    failure reason.  Local models react best when the error is short and
    concrete; we truncate the output aggressively.
    """
    truncated_output = bad_output.strip()
    if len(truncated_output) > 1500:
        truncated_output = truncated_output[:1500] + "…[truncated]"

    return (
        "Your previous JSON response was invalid. Fix it.\n\n"
        f"Original task:\n{original_prompt}\n\n"
        f"Previous output:\n{truncated_output}\n\n"
        f"Error: {error}\n\n"
        "Return only the corrected JSON, matching this schema:\n"
        f"{json.dumps(schema, indent=2)}\n\n"
        "No prose, no markdown, no code fences. JSON only."
    )


def _validate_against_schema(instance: Any, schema: dict[str, Any]) -> tuple[bool, str | None]:
    """Return ``(True, None)`` on success or ``(False, human_message)`` on failure.

    Never raises — a broken schema definition surfaces as a validation
    failure the pipeline can log, not as a Python exception that crashes
    the tool call.
    """
    try:
        jsonschema.validate(instance, schema)
        return True, None
    except jsonschema.ValidationError as exc:
        # exc.message is the reason; exc.json_path shows *where* — combine for
        # a compact single-line error the LLM can act on.
        path = exc.json_path if exc.json_path else "$"
        return False, f"{path}: {exc.message}"
    except jsonschema.SchemaError as exc:
        return False, f"schema error (author bug, not model): {exc.message}"
    except Exception as exc:  # noqa: BLE001
        return False, f"unexpected validation error: {exc}"
