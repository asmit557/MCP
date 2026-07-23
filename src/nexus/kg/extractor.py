"""LLM-based (entity, relation, entity) triple extraction.

Given a passage of text, ask the LLM to emit a JSON object with two
arrays: ``entities`` (name + kind + optional description) and
``triples`` ({subject, predicate, object}).  The service layer feeds
that into :class:`KGService` for persistence + dedup.

Design decisions
----------------

* One prompt, two arrays.  Emitting the entity list separately means the
  model can attach types + descriptions once instead of repeating them
  in every triple.  Downstream we deduplicate by normalised name.
* Temperature 0.0.  Extraction is not creative writing; determinism
  makes re-runs on the same corpus produce stable graphs.
* JSON-only output.  Response fences, prose preambles, and trailing
  commentary are all tolerated by :func:`_extract_json_object` — we
  care about robustness, not model discipline.
* Predicate normalisation to snake_case at parse time so ``"is CEO of"``
  and ``"is_ceo_of"`` collapse into one edge.  Reduces graph noise
  without needing a proper predicate ontology.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING, Any

import structlog

if TYPE_CHECKING:
    from nexus.router.pipeline import RouterPipeline

_log = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RawEntity:
    """One entity in the LLM's raw output."""

    name: str
    kind: str
    description: str | None


@dataclass(frozen=True, slots=True)
class RawTriple:
    """One ``(subject, predicate, object)`` from the LLM's raw output."""

    subject: str
    predicate: str
    object: str


@dataclass(frozen=True, slots=True)
class ExtractionResult:
    """What :meth:`TripleExtractor.extract` returns."""

    entities: list[RawEntity]
    triples: list[RawTriple]
    raw_response: str
    tokens_in: int
    tokens_out: int
    cost_usd: Decimal
    latency_ms: int


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

_EXTRACT_PROMPT = (
    "Extract entities and their relations from the passage below.  "
    "Return ONLY a JSON object with two keys:\n"
    '  "entities": [{{"name": "...", "kind": "person|org|place|'
    'concept|event|product|other", "description": "..."}}]\n'
    '  "triples":  [{{"subject": "...", "predicate": "...", '
    '"object": "..."}}]\n\n'
    "Rules:\n"
    "* Use short predicate phrases like 'founded', 'works_at', 'located_in'.  "
    "Prefer active voice.  Use snake_case.\n"
    "* Every subject and object must appear in the entities list.\n"
    "* Skip pronouns and vague references; only concrete named entities.\n"
    "* Descriptions are optional — one short sentence when the passage "
    "provides one, otherwise null.\n"
    "* Output ONLY the JSON.  No markdown fences, no prose.\n\n"
    "Passage:\n{text}\n\nJSON:"
)


# ---------------------------------------------------------------------------
# Extractor
# ---------------------------------------------------------------------------


class TripleExtractor:
    """Ask the router pipeline to emit KG triples from text."""

    def __init__(self, pipeline: "RouterPipeline") -> None:
        self._pipeline = pipeline

    async def extract(
        self, text: str, *, model: str | None = None
    ) -> ExtractionResult:
        """Extract entities + triples.  Empty result on parse failure."""
        start = time.time()
        prompt = _EXTRACT_PROMPT.format(text=text.strip()[:16000])
        # ``skip_guardrails`` would be tempting here but extraction
        # legitimately benefits from PII scrubbing / injection detection.
        response = await self._pipeline.run(
            prompt=prompt,
            temperature=0.0,
        )
        raw = (response.content or "").strip()
        entities, triples = _parse_extraction(raw)
        latency_ms = int((time.time() - start) * 1000)
        _log.info(
            "kg.extracted",
            entities=len(entities),
            triples=len(triples),
            chars=len(text),
            latency_ms=latency_ms,
        )
        return ExtractionResult(
            entities=entities,
            triples=triples,
            raw_response=raw,
            tokens_in=response.usage.tokens_in,
            tokens_out=response.usage.tokens_out,
            cost_usd=response.cost_usd,
            latency_ms=latency_ms,
        )


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)
_PREDICATE_NORMALIZE = re.compile(r"[^\w]+")


def _parse_extraction(text: str) -> tuple[list[RawEntity], list[RawTriple]]:
    """Extract ``(entities, triples)`` lists from an LLM response.

    Tolerates fenced JSON, prose-wrapped JSON, and single-key
    ({triples: [...]}) outputs.  Silently drops malformed entries.
    """
    blob = _extract_json_object(text)
    if blob is None:
        return [], []
    try:
        data = json.loads(blob)
    except json.JSONDecodeError:
        return [], []
    if not isinstance(data, dict):
        return [], []

    entities = _parse_entities(data.get("entities") or [])
    triples = _parse_triples(data.get("triples") or [])

    # Ensure every subject/object appears in entities.  Auto-add stubs
    # for entities that the model referenced in a triple but forgot to
    # list — cheaper than re-prompting.
    known = {_normalise_name(e.name) for e in entities}
    for t in triples:
        for name in (t.subject, t.object):
            n = _normalise_name(name)
            if n and n not in known:
                known.add(n)
                entities.append(RawEntity(name=name, kind="other", description=None))

    return entities, triples


def _extract_json_object(text: str) -> str | None:
    if not text:
        return None
    stripped = text.strip()
    if stripped.startswith("{"):
        return stripped
    fence = _JSON_FENCE_RE.search(text)
    if fence:
        candidate = fence.group(1).strip()
        if candidate.startswith("{"):
            return candidate
    m = _JSON_OBJECT_RE.search(text)
    if m:
        return m.group(0)
    return None


def _parse_entities(items: list[Any]) -> list[RawEntity]:
    out: list[RawEntity] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        norm = _normalise_name(name)
        if norm in seen:
            continue
        seen.add(norm)
        kind = str(item.get("kind") or item.get("type") or "other").strip() or "other"
        desc = item.get("description")
        if isinstance(desc, str):
            desc = desc.strip() or None
        else:
            desc = None
        out.append(RawEntity(name=name, kind=kind.lower(), description=desc))
    return out


def _parse_triples(items: list[Any]) -> list[RawTriple]:
    out: list[RawTriple] = []
    seen: set[tuple[str, str, str]] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        subject = str(item.get("subject") or item.get("s") or "").strip()
        predicate = str(item.get("predicate") or item.get("p") or "").strip()
        obj = str(item.get("object") or item.get("o") or "").strip()
        if not (subject and predicate and obj):
            continue
        predicate = _normalise_predicate(predicate)
        if not predicate:
            continue
        key = (_normalise_name(subject), predicate, _normalise_name(obj))
        if key in seen:
            continue
        seen.add(key)
        out.append(RawTriple(subject=subject, predicate=predicate, object=obj))
    return out


def _normalise_name(name: str) -> str:
    """Case-fold + strip for entity dedup.  Preserves original name
    everywhere else; this is comparison-only."""
    return name.strip().casefold()


def _normalise_predicate(pred: str) -> str:
    """Collapse a predicate phrase to snake_case."""
    lowered = pred.strip().lower()
    slug = _PREDICATE_NORMALIZE.sub("_", lowered).strip("_")
    return slug
