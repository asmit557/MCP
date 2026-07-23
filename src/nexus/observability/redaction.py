"""Secret-redaction processor for the structlog chain.

Any log record field whose *key* smells like a secret is replaced with
``"***REDACTED***"``.  We also scan string *values* for a small set of
well-known secret patterns (bearer tokens, ``sk-...`` keys, common
JWT shapes) and mask them in place, preserving the surrounding text so
the log line still reads as intended.

The processor is idempotent — running it twice on the same record does
nothing on the second pass since redacted values no longer match.

Design decisions
----------------

* **Fail open.** If redaction raises for any reason we return the record
  unmodified rather than crashing the log pipeline.  A missed redaction
  is a bug worth fixing; a dropped log line is worse.
* **No allowlist.** Field name matching is substring-based with a fixed
  vocabulary (``api_key``, ``token``, etc.).  Callers who need to log
  the *presence* of a token can log a boolean, not the token itself.
* **Bounded work.** String scanning uses precompiled regexes.  Values
  longer than ``_MAX_VALUE_CHARS`` are left alone entirely to avoid
  quadratic behaviour on giant payloads.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

REDACTED = "***REDACTED***"

# Substring patterns that identify a "this field holds a secret" key.
# Every check is lowercased before comparison.
_SECRET_KEY_SUBSTRINGS: tuple[str, ...] = (
    "api_key",
    "apikey",
    "secret",
    "password",
    "passwd",
    "auth_token",
    "access_token",
    "bearer",
    "private_key",
    "credentials",
    "authorization",
    "session_token",
    "refresh_token",
    "client_secret",
)

# Field names that legitimately contain the word ``token``/``key`` without
# holding a raw secret.  These get exempted so we don't garble useful logs.
_ALLOWLIST_EXACT: frozenset[str] = frozenset(
    {
        "tokens_in",
        "tokens_out",
        "tokens_processed",
        "total_tokens_in",
        "total_tokens_out",
        "max_tokens",
        "token_count",
        "n_tokens",
        "token_id",
        "key",           # dict key names, seen widely
        "keys",
        "token_kind",
        "token_type",
    }
)

# Substring patterns for values.  The regex captures the prefix so we can
# preserve context in the log ("Bearer XX...XX" reads better than a bare mask).
_VALUE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Bearer tokens: keep the word, mask the payload.
    re.compile(r"(?i)\b(Bearer)\s+([A-Za-z0-9._\-+/]{16,})"),
    # OpenAI-style keys.
    re.compile(r"\b(sk-[A-Za-z0-9]{20,})"),
    # Anthropic-style keys.
    re.compile(r"\b(sk-ant-[A-Za-z0-9_\-]{20,})"),
    # AWS access keys.
    re.compile(r"\b(AKIA[0-9A-Z]{16})"),
    # Generic JWT (three base64url segments).
    re.compile(r"\b(eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,})"),
    # 40+ char hex strings look like SHA-1 signatures / GitHub personal tokens.
    re.compile(r"\b([A-Fa-f0-9]{40,})"),
)

_MAX_VALUE_CHARS = 10_000

# Runtime-mutable set of raw secret values that must ALWAYS be masked,
# regardless of surrounding key name.  Populated by
# :class:`nexus.vault.SecretVault` on startup and on every ``set`` /
# ``delete``.  Kept as a set for O(1) membership + so duplicates are
# free.  Values shorter than ``_MIN_DYNAMIC_LEN`` are ignored — a two-
# character "secret" would garble half the log line.
_DYNAMIC_SECRET_VALUES: set[str] = set()
_MIN_DYNAMIC_LEN = 6


def register_secret_value(value: str) -> None:
    """Add ``value`` to the always-mask set.

    No-op for values shorter than 6 chars — masking those would
    corrupt too much unrelated text.  Idempotent.
    """
    if isinstance(value, str) and len(value) >= _MIN_DYNAMIC_LEN:
        _DYNAMIC_SECRET_VALUES.add(value)


def unregister_secret_value(value: str) -> None:
    """Remove ``value`` from the always-mask set.  Idempotent."""
    _DYNAMIC_SECRET_VALUES.discard(value)


def clear_registered_secret_values() -> None:
    """Reset the runtime-registered set.  Used by tests + at vault shutdown."""
    _DYNAMIC_SECRET_VALUES.clear()


def _mask_dynamic_secrets(value: str) -> str:
    """Replace every occurrence of a registered secret value."""
    if not _DYNAMIC_SECRET_VALUES:
        return value
    for secret in _DYNAMIC_SECRET_VALUES:
        if secret and secret in value:
            value = value.replace(secret, REDACTED)
    return value


def redact_processor(_logger: Any, _method: str, event_dict: dict[str, Any]) -> dict[str, Any]:
    """Structlog processor entry point.

    Redacts secret-like keys and any known secret value shapes in every
    field of ``event_dict``.  Return value replaces the original dict.
    """
    try:
        return _redact_mapping(event_dict)
    except Exception:  # noqa: BLE001
        # Never crash the log pipeline.  A missed redaction should be
        # rare and is preferable to a dropped log line.
        return event_dict


def redact_value(value: Any) -> Any:
    """Redact a single value (public helper for tests + callers)."""
    return _redact_any(value, _key=None)


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _redact_mapping(mapping: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in mapping.items():
        if _is_secret_key(key):
            out[key] = REDACTED if value not in (None, "", 0) else value
        else:
            out[key] = _redact_any(value, _key=key)
    return out


def _redact_any(value: Any, *, _key: str | None) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return _redact_string(value)
    if isinstance(value, dict):
        return _redact_mapping(value)
    if isinstance(value, (list, tuple, set)):
        return type(value)(_redact_any(v, _key=None) for v in value)
    return value


def _redact_string(value: str) -> str:
    if not value or len(value) > _MAX_VALUE_CHARS:
        return value
    for pattern in _VALUE_PATTERNS:
        value = pattern.sub(_replace_secret_match, value)
    # Dynamic set after the pattern pass so a value that matches BOTH a
    # pattern AND a registered secret still ends up masked.
    value = _mask_dynamic_secrets(value)
    return value


def _replace_secret_match(match: re.Match[str]) -> str:
    # If the pattern has two groups (e.g. ``Bearer <token>``) keep the
    # prefix so the log line still reads as intended.
    groups = match.groups()
    if len(groups) == 2 and groups[0]:
        return f"{groups[0]} {REDACTED}"
    return REDACTED


def _is_secret_key(key: Any) -> bool:
    if not isinstance(key, str):
        return False
    lower = key.lower()
    if lower in _ALLOWLIST_EXACT:
        return False
    return any(sub in lower for sub in _SECRET_KEY_SUBSTRINGS)


def secret_key_substrings() -> Iterable[str]:
    """Expose the internal vocabulary — used by tests + docs."""
    return _SECRET_KEY_SUBSTRINGS
