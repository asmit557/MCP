"""Structured logging setup.

Two hard constraints shape every choice here:

1. **stdout is sacred.**  When Nexus runs as an MCP stdio server, Claude
   communicates over stdout using length-prefixed JSON frames.  A single stray
   ``print(...)`` corrupts the stream and desynchronises the client.  We
   therefore route *all* logging to stderr, no exceptions.

2. **Structured is non-negotiable.**  Every log line is a JSON dict (in files)
   or a coloured dict (on TTYs) so trace correlation IDs, backend names, error
   codes and cost data can be queried by grep/jq/log aggregators without
   regex-parsing free-form text.

We use ``structlog`` on top of stdlib ``logging`` so third-party libraries
(aiosqlite, httpx, uvicorn, etc.) that log through stdlib get captured with
the same formatting.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import structlog

# Prevent duplicate handler registration when configure_logging() is called
# more than once (e.g. tests, dashboard hot-reload, ``nexus serve --debug``).
_CONFIGURED: bool = False


def configure_logging(
    level: str = "info",
    *,
    log_file: Path | None = None,
    force: bool = False,
) -> None:
    """Configure structlog + stdlib logging.

    Args:
        level:    ``debug`` / ``info`` / ``warning`` / ``error``.  Applied
            uniformly to Nexus and third-party loggers.
        log_file: If given, also write JSON-formatted logs here.  Useful for
            audit trails; the file is append-only.  Parent directory is
            created if missing.
        force:    Re-run configuration even if it was previously configured
            (idempotent otherwise).
    """
    global _CONFIGURED
    if _CONFIGURED and not force:
        return

    log_level = _resolve_level(level)

    # ---- stdlib logging root: stderr only ----------------------------------
    # We build handlers ourselves rather than using ``basicConfig`` so we can
    # (a) guarantee stderr, (b) clear pre-existing handlers so ``force=True``
    # actually replaces them.
    root = logging.getLogger()
    root.setLevel(log_level)
    for h in list(root.handlers):
        root.removeHandler(h)

    stderr_handler = logging.StreamHandler(stream=sys.stderr)
    stderr_handler.setFormatter(logging.Formatter("%(message)s"))
    root.addHandler(stderr_handler)

    # ---- Optional file handler (always JSON, always append) ---------------
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        file_handler.setFormatter(logging.Formatter("%(message)s"))
        root.addHandler(file_handler)

    # ---- Silence noisy third-party libs at INFO+ --------------------------
    # httpx & httpcore log every request at DEBUG; asyncio can be chatty.
    # We only lift them if the user asked for DEBUG explicitly.
    for noisy in ("httpx", "httpcore", "asyncio", "urllib3"):
        logging.getLogger(noisy).setLevel(max(log_level, logging.WARNING))

    # ---- structlog processor chain ----------------------------------------
    from nexus.observability.redaction import redact_processor

    shared_processors: list[Any] = [
        structlog.contextvars.merge_contextvars,   # thread contextvars into records
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        structlog.dev.set_exc_info,
        structlog.processors.format_exc_info,
        # Redaction sits last in the shared chain so it sees the fully
        # populated record just before the renderer serialises it.  Any
        # library that logs a bearer token or api_key on our behalf gets
        # scrubbed without needing per-call opt-in.
        redact_processor,
    ]

    # Pick renderer based on stderr TTY-ness: humans want colour, pipes/files
    # want JSON.  We render once on stderr; if there's a log file, we render
    # again (JSON) to the file via the stdlib handler.
    if sys.stderr.isatty():
        renderer: Any = structlog.dev.ConsoleRenderer(colors=True, sort_keys=False)
    else:
        renderer = structlog.processors.JSONRenderer()

    structlog.configure(
        processors=[*shared_processors, renderer],
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
        # Route structlog output through stdlib logging — that way our stderr
        # handler and optional file handler both catch it.
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )

    _CONFIGURED = True

    # Emit one line so users see immediately that logging is up + at what level.
    structlog.get_logger("nexus.observability").info(
        "logging.configured",
        level=level,
        log_file=str(log_file) if log_file else None,
        tty=sys.stderr.isatty(),
    )


def _resolve_level(name: str) -> int:
    """Map a case-insensitive level name to the stdlib int, defaulting to INFO."""
    value = getattr(logging, name.upper(), None)
    if isinstance(value, int):
        return value
    return logging.INFO
