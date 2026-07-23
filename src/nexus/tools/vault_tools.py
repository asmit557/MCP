"""Local secrets vault MCP tools.

The MCP surface is deliberately limited to write / list / delete.  A
``vault_get`` tool would let Claude echo the raw secret straight back
into the chat, defeating the whole point of the vault — so we don't
expose one.  In-process callers (backend adapters, guardrail resolvers)
still reach :meth:`SecretVault.get` directly.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from nexus.observability import trace
from nexus.vault import VaultError

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from nexus.server import NexusApp


def register(mcp: "FastMCP", app: "NexusApp") -> None:
    """Register the three vault MCP tools."""

    @mcp.tool()
    async def vault_set(name: str, value: str) -> dict[str, Any]:
        """Store a secret under ``name`` in the local vault.

        The ``value`` bytes never appear in any trace or log — this
        tool call itself is redacted by the observability layer.

        Args:
            name:  Env-var-style identifier
                   (``^[A-Z][A-Z0-9_]{0,63}$``), e.g. ``OPENAI_API_KEY``.
            value: The secret contents.

        Returns:
            ``{name, backend, created_at, updated_at}`` — never the value.
        """
        # NB: the trace input elides ``value`` on purpose — even though
        # redaction would catch it, safer to never emit it in the first place.
        async with trace("vault_set", {"name": name}) as tr:
            if app.vault is None:
                out: dict[str, Any] = {"error": "vault disabled"}
                tr.output = out
                return out
            try:
                info = await app.vault.set(name, value)
            except VaultError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = {
                "name": info.name,
                "backend": info.backend,
                "created_at": info.created_at.isoformat(),
                "updated_at": info.updated_at.isoformat(),
            }
            tr.output = out
            return out

    @mcp.tool()
    async def vault_list_names() -> dict[str, Any]:
        """List every stored secret's metadata.  Values are never returned."""
        async with trace("vault_list_names", {}) as tr:
            if app.vault is None:
                out: dict[str, Any] = {"error": "vault disabled"}
                tr.output = out
                return out
            items = await app.vault.list_info()
            out = {
                "count": len(items),
                "items": [
                    {
                        "name": i.name,
                        "backend": i.backend,
                        "created_at": i.created_at.isoformat(),
                        "updated_at": i.updated_at.isoformat(),
                        "last_used_at": (
                            i.last_used_at.isoformat()
                            if i.last_used_at
                            else None
                        ),
                    }
                    for i in items
                ],
            }
            tr.output = out
            return out

    @mcp.tool()
    async def vault_delete(name: str) -> dict[str, Any]:
        """Remove a secret.  Idempotent — a missing name returns ``removed: false``."""
        async with trace("vault_delete", {"name": name}) as tr:
            if app.vault is None:
                out: dict[str, Any] = {"error": "vault disabled"}
                tr.output = out
                return out
            try:
                removed = await app.vault.delete(name)
            except VaultError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = {"name": name.strip().upper(), "removed": removed}
            tr.output = out
            return out


__all__ = ["register"]
