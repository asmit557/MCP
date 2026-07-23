"""Structured-logging conventions.

Every ``_log.info / warning / error`` call in Nexus follows a small set
of rules so log records stay queryable by grep/jq/log aggregators.  This
module documents those rules AND ships a lightweight linter
(:func:`lint_log_events`) that a smoke test can run against the source
tree to catch drift.

Event names
-----------

Event names are dotted, snake_case, and start with a subsystem prefix:

    <subsystem>.<action>[.<qualifier>]

Examples that pass::

    db.connected
    router.decision
    cache.exact.store_failed
    hitl.approval_requested
    federation.peer_added

Examples that fail::

    dbConnected          # camelCase — reject
    connected            # missing subsystem prefix — reject
    db_connected         # underscore separator instead of dot — reject
    NexusStarted         # PascalCase — reject
    x                    # single-token, no dot — reject

Levels
------

* ``debug``   — hot-path detail useful for local dev, off in prod.
* ``info``    — one-shot lifecycle events, user-visible outcomes.
* ``warning`` — recoverable failures + degraded modes; sibling to the
  ``*_failed`` suffix.
* ``error``   — unrecoverable failure that will surface to the user.

Field names
-----------

Fields are lowercase snake_case.  Prefer the shared vocabulary in
:data:`SHARED_FIELDS` so joins across subsystems are trivial.

Redaction
---------

The redaction processor (see :mod:`nexus.observability.redaction`)
masks fields whose *key* looks like a secret AND string values that
match well-known secret patterns.  Callers shouldn't need to redact
manually — they should just not put raw secrets into log records at
all.

Linter
------

:func:`lint_log_events` walks a source tree and yields
:class:`LintFinding` records for events that violate the naming rules.
It's non-fatal by default; callers can wire it into pytest or CI.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

# Shared field-name catalog — keys the router / observability / trace
# tooling all expect to find under stable names.  Adding a new field
# here is cheap; renaming an existing one is a breaking change to
# downstream dashboards + queries.
SHARED_FIELDS: frozenset[str] = frozenset(
    {
        # Identity
        "trace_id", "parent_trace_id", "span_id",
        # Routing / backends
        "backend", "model", "task_type", "provider", "kind",
        # Usage + cost
        "tokens_in", "tokens_out", "tokens_processed",
        "cost_usd", "latency_ms", "duration_ms",
        # Lifecycle
        "id", "name", "status", "action",
        # Data plumbing
        "path", "url", "collection", "session_id", "job_id",
        # Errors
        "error", "reason", "stop_reason", "http_status",
    }
)


# Regex that matches a valid event name.  Enforces:
#   * one or more dotted, snake_case tokens
#   * every token is [a-z][a-z0-9_]* — no leading digit, no uppercase
#   * at least one dot (subsystem prefix required)
_EVENT_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*\.[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)*$")

# A source-file regex that captures the event-name argument of any
# ``_log.<level>("...")`` or ``logger.<level>("...")`` call.  DOTALL
# lets ``\s*`` span newlines so multi-line log calls are caught.
_LOG_CALL_RE = re.compile(
    r'(?:_log|logger|log)\.(?:debug|info|warning|error|critical)\s*\(\s*"([^"]+)"',
    re.DOTALL,
)


@dataclass(frozen=True, slots=True)
class LintFinding:
    """One convention violation found by :func:`lint_log_events`."""

    file: str
    line: int
    event: str
    reason: str


def is_valid_event_name(name: str) -> bool:
    """True when ``name`` matches ``<subsystem>.<action>[.<qualifier>]``."""
    return bool(_EVENT_NAME_RE.match(name))


def _reason_for(name: str) -> str:
    if not name:
        return "empty event name"
    if "." not in name:
        return "missing subsystem prefix (expected '<subsystem>.<action>')"
    if any(c.isupper() for c in name):
        return "must be lowercase snake_case"
    if " " in name:
        return "contains whitespace"
    if name.startswith(".") or name.endswith("."):
        return "leading/trailing dot"
    if ".." in name:
        return "empty token between dots"
    return "does not match ^[a-z][a-z0-9_]*(\\.[a-z][a-z0-9_]*)+$"


def lint_log_events(root: str | Path) -> Iterator[LintFinding]:
    """Yield findings for log-event calls that break the naming rules.

    Walks ``root`` recursively, reads every ``.py`` file, and inspects
    every ``_log.<level>("...")`` call site.  Non-Python files and
    binary/malformed files are silently skipped.
    """
    for path in _iter_python_files(Path(root)):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for match in _LOG_CALL_RE.finditer(text):
            event = match.group(1)
            if is_valid_event_name(event):
                continue
            # 1-based line number of the ``_log.<level>`` opening.
            line_no = text.count("\n", 0, match.start()) + 1
            yield LintFinding(
                file=str(path),
                line=line_no,
                event=event,
                reason=_reason_for(event),
            )


def _iter_python_files(root: Path) -> Iterable[Path]:
    if root.is_file():
        yield root
        return
    for path in root.rglob("*.py"):
        # Skip vendored / cached / build artefacts.
        if any(part in {"__pycache__", ".venv", "site-packages"} for part in path.parts):
            continue
        yield path
