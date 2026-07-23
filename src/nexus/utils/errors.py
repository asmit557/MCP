"""User-facing error rendering.

Two responsibilities:

* :func:`format_error` — turn any exception into a short, one- or
  two-line human-readable string with an optional remedy.  MCP tools
  call this before returning ``{"error": ...}`` so the caller (Claude,
  a shell script, the CLI) gets consistent messages instead of a raw
  ``ClassName: repr(args)``.

* :func:`parse_retry_after` — read an HTTP ``Retry-After`` header value
  (integer seconds or RFC 7231 HTTP-date) and return the wait time in
  seconds.  Backend adapters call this from ``_raise_for_status`` when
  hitting a 429; :class:`nexus.utils.retry.retry_async` honours the
  resulting ``retry_after`` attribute.

Design constraints
------------------

* **Deterministic output for the same input** — no timestamps, no
  random suffixes.  Tests need to assert on the exact string.
* **Bounded length** — the caller (Claude, a JSON response, a log
  line) shouldn't see a 10 KB stack trace.  The formatter caps message
  bodies at 400 chars and appends ``…`` when truncated.
* **Fail-open** — every helper here catches its own exceptions and
  returns a best-effort string rather than raising over the caller.
"""

from __future__ import annotations

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any


_MAX_BODY_CHARS = 400


def format_error(exc: BaseException, *, include_hint: bool = True) -> str:
    """Return a short user-facing message for ``exc``.

    Shape (single line unless a hint or backend/model context expands it)::

        <ErrorClass>: <trimmed message>
          hint: <hint>              (optional)
          backend: <name>, model: <name>   (only for BackendError subclasses)

    Non-string exceptions and objects with no ``__str__`` fall back to
    ``type(exc).__name__``.
    """
    from nexus.backends.base import BackendError  # local import: avoid cycle

    try:
        head = _short_class_name(exc)
        body = _short_message(exc)
        lines = [f"{head}: {body}" if body else head]

        if include_hint:
            hint = getattr(exc, "hint", None)
            if isinstance(hint, str) and hint.strip():
                lines.append(f"  hint: {hint.strip()}")

        if isinstance(exc, BackendError):
            ctx: list[str] = []
            if exc.backend:
                ctx.append(f"backend: {exc.backend}")
            if exc.model:
                ctx.append(f"model: {exc.model}")
            retry_after = getattr(exc, "retry_after", None)
            if isinstance(retry_after, (int, float)):
                ctx.append(f"retry_after: {retry_after:g}s")
            if ctx:
                lines.append("  " + ", ".join(ctx))

        return "\n".join(lines)
    except Exception:  # noqa: BLE001 — must never raise over the caller
        try:
            return f"{type(exc).__name__}: {exc!s}"[:_MAX_BODY_CHARS]
        except Exception:  # noqa: BLE001
            return "UnknownError"


def parse_retry_after(value: str | None) -> float | None:
    """Parse an HTTP ``Retry-After`` header value.

    Returns the wait time in seconds:

    * Integer seconds — ``"30"`` → ``30.0``.
    * HTTP-date — ``"Wed, 21 Oct 2026 07:28:00 GMT"`` → seconds until
      that timestamp (clamped at 0 if already past).
    * ``None`` / empty / unparseable — returns ``None``.
    """
    if value is None:
        return None
    text = value.strip()
    if not text:
        return None
    # Try integer seconds first (the common case for OpenAI / Groq / etc).
    try:
        seconds = float(text)
        return max(0.0, seconds)
    except ValueError:
        pass
    # Fall back to HTTP-date parsing.
    try:
        when = parsedate_to_datetime(text)
    except (TypeError, ValueError):
        return None
    if when is None:
        return None
    # ``parsedate_to_datetime`` returns naive UTC for missing tzinfo — normalise.
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    delta = (when - datetime.now(timezone.utc)).total_seconds()
    return max(0.0, delta)


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _short_class_name(exc: BaseException) -> str:
    return type(exc).__name__


def _short_message(exc: BaseException) -> str:
    try:
        text = str(exc)
    except Exception:  # noqa: BLE001
        return ""
    text = text.replace("\n", " ").strip()
    if len(text) > _MAX_BODY_CHARS:
        return text[: _MAX_BODY_CHARS].rstrip() + "…"
    return text


__all__ = ["format_error", "parse_retry_after"]
