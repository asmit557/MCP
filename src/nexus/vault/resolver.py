"""``{{vault.NAME}}`` template substitution.

Any string field passing through the router pipeline (system prompts,
user prompts, tool arguments) may reference a stored secret with
``{{vault.NAME}}``.  The resolver walks the input, replaces every
placeholder with the raw secret bytes, and hands the resolved text to
the backend.  Unknown names raise :class:`VaultError` so callers can
surface a clear error instead of silently sending a placeholder to the
provider (which would leak the placeholder into training data).

Recursion into nested dicts and lists is enabled by default so
``resolve_json({"headers": {"Authorization": "Bearer {{vault.X}}"}})``
does what you'd expect.

The resolver is intentionally decoupled from :class:`SecretVault` — it
takes any callable that maps ``name -> value``.  Tests can pass a plain
dict; callers can pass ``vault.get`` bound to a real vault instance.
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from typing import Any

from nexus.vault.service import VaultError

_TEMPLATE_RE = re.compile(r"\{\{\s*vault\.([A-Z][A-Z0-9_]{0,63})\s*\}\}")


AsyncLookup = Callable[[str], Awaitable[str | None]]


async def resolve_text(text: str, lookup: AsyncLookup) -> str:
    """Replace every ``{{vault.NAME}}`` in ``text``.

    ``lookup`` is an async callable — typically :meth:`SecretVault.get`.
    An unknown or empty value raises :class:`VaultError` with the name
    included so the operator can add it (or fix a typo).
    """
    if not text or "{{" not in text:
        return text
    # Two-pass: (1) collect names to resolve once even if used multiple
    # times, (2) substitute.  Cheaper than a callback-per-match that
    # would await inside ``re.sub``.
    names = {m.group(1) for m in _TEMPLATE_RE.finditer(text)}
    if not names:
        return text
    values: dict[str, str] = {}
    for name in names:
        v = await lookup(name)
        if v is None or v == "":
            raise VaultError(f"vault secret not found: {name}")
        values[name] = v
    return _TEMPLATE_RE.sub(lambda m: values[m.group(1)], text)


async def resolve_any(value: Any, lookup: AsyncLookup) -> Any:
    """Recursively resolve every string leaf in a dict / list / scalar."""
    if isinstance(value, str):
        return await resolve_text(value, lookup)
    if isinstance(value, dict):
        return {k: await resolve_any(v, lookup) for k, v in value.items()}
    if isinstance(value, list):
        return [await resolve_any(v, lookup) for v in value]
    if isinstance(value, tuple):
        return tuple([await resolve_any(v, lookup) for v in value])
    return value


def has_placeholder(text: str) -> bool:
    """Cheap pre-check — used by hot paths to skip resolution entirely."""
    return isinstance(text, str) and bool(_TEMPLATE_RE.search(text))


__all__ = [
    "AsyncLookup",
    "has_placeholder",
    "resolve_any",
    "resolve_text",
]
