"""Deterministic JSON extraction + light repair for messy LLM outputs.

Even with native structured-output modes turned on, models sometimes:

* Wrap the JSON in a ```` ```json ... ``` ```` fence.
* Prepend "Here's the response:" or apologise before the JSON.
* Emit a trailing comma before ``}`` or ``]``.
* Use smart quotes instead of ``"``.
* Return two candidate JSON objects and expect the caller to pick one.

None of these are correctness issues we want to punish the user for — they
are model quirks we can fix without another round-trip.  This module does
the *string-level* repairs; the :class:`StructuredOutputPipeline` handles
the *semantic* retry when repair isn't enough.

Everything here is a pure function: no I/O, no LLM calls.  Repair either
succeeds locally or returns a clear error message the caller can send back
into a re-prompt.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class ExtractedJSON:
    """The outcome of trying to extract JSON from a raw model output.

    Exactly one of ``value`` or ``error`` is populated.  When ``repaired=True``
    the raw string needed our fix-ups to parse — a hint to callers that the
    model isn't quite honouring the schema and a repair round-trip may
    become necessary soon.
    """

    value: Any = None
    error: str | None = None
    repaired: bool = False


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


def extract_json(raw: str) -> ExtractedJSON:
    """Try to pull a valid JSON value out of ``raw`` with light repair.

    Attempt order:

    1. Direct ``json.loads`` on the trimmed string.
    2. Strip Markdown code fences (``` ```json ... ``` ```) and try again.
    3. Slice out the first balanced ``{...}`` or ``[...]`` region and try that.
    4. Run the string-level repair pass (smart quotes, trailing commas, …)
       against each attempt above and try again.

    Returns an :class:`ExtractedJSON` — inspect ``.value`` on success, or
    ``.error`` on failure.  Never raises.
    """
    if raw is None:
        return ExtractedJSON(error="empty response")
    text = raw.strip()
    if not text:
        return ExtractedJSON(error="empty response")

    # 1. Fast path.
    try:
        return ExtractedJSON(value=json.loads(text))
    except json.JSONDecodeError:
        pass

    # 2. Strip a Markdown code fence.
    unfenced = _strip_code_fence(text)
    if unfenced != text:
        try:
            return ExtractedJSON(value=json.loads(unfenced), repaired=True)
        except json.JSONDecodeError:
            text = unfenced

    # 3. Balanced-brace slice.
    sliced = _slice_first_json(text)
    if sliced is not None:
        try:
            return ExtractedJSON(value=json.loads(sliced), repaired=True)
        except json.JSONDecodeError:
            text = sliced

    # 4. Character-level repair pass.
    repaired = _repair_common_errors(text)
    if repaired != text:
        try:
            return ExtractedJSON(value=json.loads(repaired), repaired=True)
        except json.JSONDecodeError as exc:
            return ExtractedJSON(error=f"json decode after repair: {exc.msg} at pos {exc.pos}")

    try:
        return ExtractedJSON(value=json.loads(text), repaired=True)
    except json.JSONDecodeError as exc:
        return ExtractedJSON(error=f"json decode: {exc.msg} at pos {exc.pos}")


def parse_and_repair(raw: str) -> tuple[Any | None, str | None]:
    """Convenience tuple form for callers that don't want to import the dataclass."""
    result = extract_json(raw)
    return result.value, result.error


# ---------------------------------------------------------------------------
# String-level repair primitives
# ---------------------------------------------------------------------------


# ```json ... ``` (with or without the language tag).  Non-greedy so multi-block
# outputs are handled — we take the first, which is almost always the payload.
_FENCE_PATTERN = re.compile(
    r"```(?:json|jsonc|json5)?\s*\n?(.*?)```",
    re.IGNORECASE | re.DOTALL,
)

# Trailing commas before ``}`` or ``]`` — invalid in JSON, common in JS-flavoured output.
_TRAILING_COMMA_PATTERN = re.compile(r",(\s*[}\]])")

# Smart-quote replacements — models trained on prose sometimes emit these.
_SMART_QUOTES = {
    "\u201c": '"',  # left double
    "\u201d": '"',  # right double
    "\u2018": "'",  # left single
    "\u2019": "'",  # right single
}

# Lines starting with `//` — jsonc-style comments that some models add.
_COMMENT_LINE_PATTERN = re.compile(r"^\s*//.*$", re.MULTILINE)
# Multi-line /* ... */ comments.
_BLOCK_COMMENT_PATTERN = re.compile(r"/\*.*?\*/", re.DOTALL)


def _strip_code_fence(text: str) -> str:
    """Return the contents of the first triple-backtick block, or ``text``."""
    match = _FENCE_PATTERN.search(text)
    if match is None:
        return text
    return match.group(1).strip()


def _slice_first_json(text: str) -> str | None:
    """Return the first balanced ``{...}`` or ``[...]`` substring, or ``None``.

    We only balance the outermost bracket type — this is enough for extracting
    the "real" payload from prose like ``Sure, here's the JSON: {...}. Let me
    know if you need changes.``  Doesn't handle strings-with-braces edge case
    perfectly, but json.loads is the final arbiter — if the sliced region
    isn't parseable we fall through to the repair pass.
    """
    start_obj = text.find("{")
    start_arr = text.find("[")
    starts = [pos for pos in (start_obj, start_arr) if pos != -1]
    if not starts:
        return None
    start = min(starts)
    opener = text[start]
    closer = "}" if opener == "{" else "]"
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escape:
                escape = False
                continue
            if ch == "\\":
                escape = True
                continue
            if ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def _repair_common_errors(text: str) -> str:
    """Apply idempotent string-level fixes."""
    # Smart quotes → ASCII quotes.  Do this first so subsequent regexes see the
    # canonical form.
    for src, dst in _SMART_QUOTES.items():
        text = text.replace(src, dst)
    # Strip JS-style comments.
    text = _BLOCK_COMMENT_PATTERN.sub("", text)
    text = _COMMENT_LINE_PATTERN.sub("", text)
    # Kill trailing commas.
    text = _TRAILING_COMMA_PATTERN.sub(r"\1", text)
    return text.strip()
