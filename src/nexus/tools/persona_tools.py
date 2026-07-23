"""Persona MCP tools (M5).

CRUD + versioning + apply-to-session/delegate + YAML import/export.
Every tool no-ops with ``{"error": "personas disabled"}`` when the
service isn't wired.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from nexus.observability import trace
from nexus.personas import PersonaError

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from nexus.server import NexusApp


def register(mcp: "FastMCP", app: "NexusApp") -> None:
    """Register persona tools."""

    @mcp.tool()
    async def persona_create(
        name: str,
        system_prompt: str,
        description: str | None = None,
        author: str | None = None,
        tags: list[str] | None = None,
        temperature: float | None = None,
        model_hint: str | None = None,
        examples: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        """Create a new persona at version 1.

        ``system_prompt`` is required + non-empty.  ``temperature`` and
        ``model_hint`` are optional defaults applied when the persona
        is used via delegate / debate.  ``examples`` is a list of
        ``{role, content}`` dicts used for few-shot prompting (some
        subsystems support this, others ignore it).
        """
        async with trace(
            "persona_create", {"name": name, "tags": tags}
        ) as tr:
            if app.personas is None:
                out: dict[str, Any] = {"error": "personas disabled"}
                tr.output = out
                return out
            try:
                p = await app.personas.create(
                    name=name,
                    system_prompt=system_prompt,
                    description=description,
                    author=author,
                    tags=tags,
                    temperature=temperature,
                    model_hint=model_hint,
                    examples=examples,
                    change_note="created via MCP tool",
                )
            except PersonaError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = _persona_dict(p)
            tr.output = out
            return out

    @mcp.tool()
    async def persona_update(
        name: str,
        system_prompt: str | None = None,
        description: str | None = None,
        tags: list[str] | None = None,
        temperature: float | None = None,
        model_hint: str | None = None,
        examples: list[dict[str, str]] | None = None,
        change_note: str | None = None,
    ) -> dict[str, Any]:
        """Publish a new version of an existing persona.

        Content fields (``system_prompt``, ``temperature``, ``model_hint``,
        ``examples``) bump the version counter.  Metadata (``description``,
        ``tags``) updates in place.  Omitted content fields inherit from
        the current version.
        """
        async with trace(
            "persona_update", {"name": name, "change_note": change_note}
        ) as tr:
            if app.personas is None:
                out: dict[str, Any] = {"error": "personas disabled"}
                tr.output = out
                return out
            try:
                p = await app.personas.update(
                    name,
                    system_prompt=system_prompt,
                    description=description,
                    tags=tags,
                    temperature=temperature,
                    model_hint=model_hint,
                    examples=examples,
                    change_note=change_note,
                )
            except PersonaError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = _persona_dict(p)
            tr.output = out
            return out

    @mcp.tool()
    async def persona_get(name_or_id: str) -> dict[str, Any]:
        """Fetch a persona with its current version's content."""
        async with trace("persona_get", {"key": name_or_id}) as tr:
            if app.personas is None:
                out: dict[str, Any] = {"error": "personas disabled"}
                tr.output = out
                return out
            try:
                p = await app.personas.get(name_or_id)
            except PersonaError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = _persona_dict(p)
            tr.output = out
            return out

    @mcp.tool()
    async def persona_list(
        tag: str | None = None, limit: int = 100
    ) -> dict[str, Any]:
        """Enumerate personas, optionally filtered by tag."""
        async with trace("persona_list", {"tag": tag, "limit": limit}) as tr:
            if app.personas is None:
                out: dict[str, Any] = {"error": "personas disabled"}
                tr.output = out
                return out
            personas = await app.personas.list(tag=tag, limit=limit)
            out = {
                "personas": [
                    {
                        "name": p.name,
                        "description": p.description,
                        "author": p.author,
                        "tags": p.tags,
                        "current_version": p.current_version,
                        "temperature": p.temperature,
                        "model_hint": p.model_hint,
                        "updated_at": p.updated_at.isoformat(),
                    }
                    for p in personas
                ]
            }
            tr.output = out
            return out

    @mcp.tool()
    async def persona_versions(name_or_id: str) -> dict[str, Any]:
        """List every historical version of a persona, newest first."""
        async with trace("persona_versions", {"key": name_or_id}) as tr:
            if app.personas is None:
                out: dict[str, Any] = {"error": "personas disabled"}
                tr.output = out
                return out
            try:
                versions = await app.personas.list_versions(name_or_id)
            except PersonaError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = {
                "versions": [
                    {
                        "version": v.version,
                        "system_prompt": v.system_prompt,
                        "temperature": v.temperature,
                        "model_hint": v.model_hint,
                        "change_note": v.change_note,
                        "created_at": v.created_at.isoformat(),
                    }
                    for v in versions
                ]
            }
            tr.output = out
            return out

    @mcp.tool()
    async def persona_delete(name_or_id: str) -> dict[str, Any]:
        """Delete a persona and every version.  Cascade via FK."""
        async with trace("persona_delete", {"key": name_or_id}) as tr:
            if app.personas is None:
                out: dict[str, Any] = {"error": "personas disabled"}
                tr.output = out
                return out
            ok = await app.personas.delete(name_or_id)
            out = {"deleted": ok}
            tr.output = out
            return out

    @mcp.tool()
    async def persona_apply_to_session(
        persona_name: str, session_id_or_name: str
    ) -> dict[str, Any]:
        """Set a session's system prompt to a persona's current version.

        Message history is preserved — this only rewrites ``sessions.system``
        which is prepended to every future turn.
        """
        async with trace(
            "persona_apply_to_session",
            {"persona": persona_name, "session": session_id_or_name},
        ) as tr:
            if app.personas is None or app.sessions is None:
                out: dict[str, Any] = {"error": "personas or sessions disabled"}
                tr.output = out
                return out
            try:
                p = await app.personas.apply_to_session(
                    persona_name, session_id_or_name, app.sessions
                )
            except PersonaError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = {"applied": p.name, "session": session_id_or_name}
            tr.output = out
            return out

    @mcp.tool()
    async def persona_apply_to_delegate(
        persona_name: str, worker_name: str | None = None
    ) -> dict[str, Any]:
        """Register (or replace) a delegate worker from a persona.

        The worker is registered under ``worker_name`` (default: the
        persona's own name).  Callable via ``delegate_solve`` on the
        next call — no restart needed.
        """
        async with trace(
            "persona_apply_to_delegate",
            {"persona": persona_name, "worker": worker_name},
        ) as tr:
            if app.personas is None or app.delegate is None:
                out: dict[str, Any] = {"error": "personas or delegate disabled"}
                tr.output = out
                return out
            try:
                p = await app.personas.apply_to_delegate(
                    persona_name, app.delegate, worker_name=worker_name
                )
            except PersonaError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = {"applied": p.name, "worker": worker_name or p.name}
            tr.output = out
            return out

    @mcp.tool()
    async def persona_export(
        name_or_id: str, format: str = "yaml"
    ) -> dict[str, Any]:
        """Serialise a persona for sharing.  ``format``: ``yaml`` or ``json``."""
        async with trace(
            "persona_export", {"key": name_or_id, "format": format}
        ) as tr:
            if app.personas is None:
                out: dict[str, Any] = {"error": "personas disabled"}
                tr.output = out
                return out
            try:
                if format == "yaml":
                    text = await app.personas.export_yaml(name_or_id)
                    out = {"format": "yaml", "content": text}
                elif format == "json":
                    data = await app.personas.export_dict(name_or_id)
                    out = {"format": "json", "content": data}
                else:
                    out = {"error": f"unknown format {format!r}; use 'yaml' or 'json'"}
            except PersonaError as exc:
                out = {"error": str(exc)}
            tr.output = out
            return out

    @mcp.tool()
    async def persona_import(
        content: str | dict[str, Any],
        format: str = "yaml",
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Load a persona from a serialised payload.

        Pass ``content`` as a YAML string when ``format='yaml'`` or as
        a dict/JSON string when ``format='json'``.  ``overwrite=True``
        replaces an existing persona (bumps its version); ``False``
        (default) errors on name collision.
        """
        async with trace(
            "persona_import", {"format": format, "overwrite": overwrite}
        ) as tr:
            if app.personas is None:
                out: dict[str, Any] = {"error": "personas disabled"}
                tr.output = out
                return out
            try:
                if format == "yaml":
                    if not isinstance(content, str):
                        raise PersonaError("yaml format requires str content")
                    p = await app.personas.import_yaml(content, overwrite=overwrite)
                elif format == "json":
                    if isinstance(content, str):
                        import json as _json
                        data = _json.loads(content)
                    elif isinstance(content, dict):
                        data = content
                    else:
                        raise PersonaError("json format requires str or dict content")
                    p = await app.personas.import_dict(data, overwrite=overwrite)
                else:
                    raise PersonaError(
                        f"unknown format {format!r}; use 'yaml' or 'json'"
                    )
            except PersonaError as exc:
                out = {"error": str(exc)}
                tr.output = out
                return out
            out = _persona_dict(p)
            tr.output = out
            return out


# ---------------------------------------------------------------------------
# Serialisation
# ---------------------------------------------------------------------------


def _persona_dict(p: Any) -> dict[str, Any]:
    return {
        "id": p.id,
        "name": p.name,
        "description": p.description,
        "author": p.author,
        "tags": p.tags,
        "current_version": p.current_version,
        "system_prompt": p.system_prompt,
        "temperature": p.temperature,
        "model_hint": p.model_hint,
        "examples": p.examples,
        "created_at": p.created_at.isoformat(),
        "updated_at": p.updated_at.isoformat(),
    }
