"""Persona service — versioned prompt library.

Storage model
-------------

Two tables (schema v10):

* ``personas`` — one row per named persona.  ``current_version`` is
  the pointer into ``persona_versions``.  Metadata (description,
  author, tags) lives here so ``list_personas`` doesn't have to join.
* ``persona_versions`` — one row per version.  Every ``update`` bumps
  the version + inserts a new row + points ``personas.current_version``
  at it.  Older versions stay queryable via :meth:`get_version` for
  history / rollback.

Application helpers
-------------------

A persona is only useful if it can be pointed at something:

* :meth:`apply_to_session` — updates a :class:`SessionStore` session's
  system prompt to the persona's current version.
* :meth:`apply_to_delegate` — registers (or updates) a worker on the
  running :class:`DelegateAgent` using the persona's system prompt +
  temperature + model_hint.
* :meth:`as_agent_spec` — builds an :class:`AgentSpec` without
  registering it (useful for ad-hoc debate panels).

Import / export
---------------

YAML round-trip via PyYAML (already a Nexus dep for config).  The wire
format is deliberately simple + human-editable — one YAML doc per
persona, top-level keys map 1:1 to the fields on
:class:`Persona` + :class:`PersonaVersion` current content.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any

import structlog

from nexus.observability.tracing import utcnow
from nexus.personas.library import BUILTIN_PERSONAS

if TYPE_CHECKING:
    from nexus.agents.multi import DelegateAgent
    from nexus.memory.session import SessionStore
    from nexus.observability.traces_db import TracesDB

_log = structlog.get_logger(__name__)


class PersonaError(Exception):
    """Raised on validation / lookup / IO failures."""


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PersonaVersion:
    """One immutable snapshot of a persona's content."""

    id: str
    persona_id: str
    version: int
    system_prompt: str
    temperature: float | None
    model_hint: str | None
    examples: list[dict[str, str]]
    change_note: str | None
    created_at: datetime


@dataclass(frozen=True, slots=True)
class Persona:
    """A named persona + its current version's content."""

    id: str
    name: str
    description: str | None
    author: str | None
    tags: list[str]
    current_version: int
    created_at: datetime
    updated_at: datetime
    metadata: dict[str, Any] = field(default_factory=dict)
    # ``version`` snapshot is populated on every fetch so callers don't
    # need a second query for the common case.
    system_prompt: str = ""
    temperature: float | None = None
    model_hint: str | None = None
    examples: list[dict[str, str]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


class PersonaService:
    """CRUD + versioning + apply helpers for personas."""

    def __init__(self, db: "TracesDB") -> None:
        self._db = db

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def startup(self, *, seed_builtins: bool = True) -> int:
        """Seed the built-in library if it's not already there.

        Returns the number of personas newly seeded — 0 on subsequent
        boots because ``INSERT OR IGNORE`` dedups on name.
        """
        if not seed_builtins:
            return 0
        added = 0
        for entry in BUILTIN_PERSONAS:
            existing = await self._get_persona_row(entry["name"])
            if existing is not None:
                continue
            await self.create(
                name=entry["name"],
                system_prompt=entry["system_prompt"],
                description=entry.get("description"),
                author=entry.get("author", "nexus"),
                tags=entry.get("tags", []),
                temperature=entry.get("temperature"),
                model_hint=entry.get("model_hint"),
                examples=entry.get("examples", []),
                change_note="seeded from BUILTIN_PERSONAS",
            )
            added += 1
        if added:
            _log.info("personas.seeded", count=added)
        return added

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    async def create(
        self,
        *,
        name: str,
        system_prompt: str,
        description: str | None = None,
        author: str | None = None,
        tags: list[str] | None = None,
        temperature: float | None = None,
        model_hint: str | None = None,
        examples: list[dict[str, str]] | None = None,
        metadata: dict[str, Any] | None = None,
        change_note: str | None = None,
    ) -> Persona:
        """Create a new persona at version 1."""
        name = name.strip()
        if not name:
            raise PersonaError("persona name cannot be empty")
        prompt = (system_prompt or "").strip()
        if not prompt:
            raise PersonaError("system_prompt cannot be empty")

        persona_id = uuid.uuid4().hex[:16]
        version_id = uuid.uuid4().hex[:16]
        now_iso = utcnow().isoformat()

        conn = self._db.conn
        async with self._db.write_lock:
            try:
                await conn.execute(
                    """
                    INSERT INTO personas (
                        id, name, description, author,
                        current_version, created_at, updated_at,
                        tags_json, metadata_json
                    ) VALUES (?, ?, ?, ?, 1, ?, ?, ?, ?)
                    """,
                    (
                        persona_id,
                        name,
                        description,
                        author,
                        now_iso,
                        now_iso,
                        json.dumps(list(tags or [])),
                        json.dumps(metadata or {}),
                    ),
                )
            except Exception as exc:  # noqa: BLE001
                await conn.rollback()
                if "UNIQUE" in str(exc):
                    raise PersonaError(
                        f"persona {name!r} already exists"
                    ) from exc
                raise
            await conn.execute(
                """
                INSERT INTO persona_versions (
                    id, persona_id, version, system_prompt,
                    temperature, model_hint, examples_json,
                    change_note, created_at
                ) VALUES (?, ?, 1, ?, ?, ?, ?, ?, ?)
                """,
                (
                    version_id,
                    persona_id,
                    prompt,
                    temperature,
                    model_hint,
                    json.dumps(examples or []),
                    change_note,
                    now_iso,
                ),
            )
            await conn.commit()
        _log.info("personas.created", id=persona_id, name=name)
        return await self.get(name)

    async def update(
        self,
        name: str,
        *,
        system_prompt: str | None = None,
        description: str | None = None,
        tags: list[str] | None = None,
        temperature: float | None = None,
        model_hint: str | None = None,
        examples: list[dict[str, str]] | None = None,
        change_note: str | None = None,
    ) -> Persona:
        """Publish a new version.

        Only ``system_prompt`` / ``temperature`` / ``model_hint`` /
        ``examples`` create a new version row; ``description`` / ``tags``
        are metadata that live on the parent and update in place.
        """
        row = await self._get_persona_row(name)
        if row is None:
            raise PersonaError(f"persona {name!r} not found")

        # Fetch current version to inherit any fields the caller didn't
        # supply — full replacement of a subset of fields.
        current = await self._get_version_row(row["id"], row["current_version"])
        assert current is not None

        new_prompt = (
            system_prompt.strip() if isinstance(system_prompt, str) else current["system_prompt"]
        )
        if not new_prompt:
            raise PersonaError("system_prompt cannot be empty")

        new_temp = temperature if temperature is not None else current["temperature"]
        new_hint = model_hint if model_hint is not None else current["model_hint"]
        new_examples = (
            examples if examples is not None else json.loads(current["examples_json"] or "[]")
        )

        new_version = int(row["current_version"]) + 1
        version_id = uuid.uuid4().hex[:16]
        now_iso = utcnow().isoformat()

        conn = self._db.conn
        async with self._db.write_lock:
            await conn.execute(
                """
                INSERT INTO persona_versions (
                    id, persona_id, version, system_prompt,
                    temperature, model_hint, examples_json,
                    change_note, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    version_id,
                    row["id"],
                    new_version,
                    new_prompt,
                    new_temp,
                    new_hint,
                    json.dumps(new_examples),
                    change_note,
                    now_iso,
                ),
            )
            # Metadata updates (description / tags) fold in atomically.
            updates: dict[str, Any] = {
                "current_version": new_version,
                "updated_at": now_iso,
            }
            if description is not None:
                updates["description"] = description
            if tags is not None:
                updates["tags_json"] = json.dumps(list(tags))
            assignments = ", ".join(f"{k} = ?" for k in updates)
            await conn.execute(
                f"UPDATE personas SET {assignments} WHERE id = ?",
                list(updates.values()) + [row["id"]],
            )
            await conn.commit()
        _log.info(
            "personas.updated",
            name=name,
            new_version=new_version,
        )
        return await self.get(name)

    async def get(self, name_or_id: str) -> Persona:
        row = await self._get_persona_row(name_or_id)
        if row is None:
            raise PersonaError(f"persona {name_or_id!r} not found")
        version = await self._get_version_row(row["id"], row["current_version"])
        return _row_to_persona(row, version)

    async def get_version(self, name_or_id: str, version: int) -> PersonaVersion:
        row = await self._get_persona_row(name_or_id)
        if row is None:
            raise PersonaError(f"persona {name_or_id!r} not found")
        v = await self._get_version_row(row["id"], version)
        if v is None:
            raise PersonaError(
                f"persona {name_or_id!r} has no version {version}"
            )
        return _row_to_version(v)

    async def list_versions(self, name_or_id: str) -> list[PersonaVersion]:
        row = await self._get_persona_row(name_or_id)
        if row is None:
            raise PersonaError(f"persona {name_or_id!r} not found")
        conn = self._db.conn
        async with conn.execute(
            "SELECT * FROM persona_versions WHERE persona_id = ? "
            "ORDER BY version DESC",
            (row["id"],),
        ) as cur:
            rows = await cur.fetchall()
        return [_row_to_version(r) for r in rows]

    async def list(
        self, *, tag: str | None = None, limit: int = 100
    ) -> list[Persona]:
        conn = self._db.conn
        sql = "SELECT * FROM personas ORDER BY updated_at DESC LIMIT ?"
        async with conn.execute(sql, (int(limit),)) as cur:
            rows = await cur.fetchall()
        out: list[Persona] = []
        for row in rows:
            tags = _safe_list(row["tags_json"])
            if tag and tag not in tags:
                continue
            v = await self._get_version_row(row["id"], row["current_version"])
            out.append(_row_to_persona(row, v))
        return out

    async def delete(self, name_or_id: str) -> bool:
        row = await self._get_persona_row(name_or_id)
        if row is None:
            return False
        conn = self._db.conn
        async with self._db.write_lock:
            await conn.execute(
                "DELETE FROM personas WHERE id = ?", (row["id"],)
            )
            await conn.commit()
        _log.info("personas.deleted", id=row["id"], name=row["name"])
        return True

    # ------------------------------------------------------------------
    # Apply
    # ------------------------------------------------------------------

    async def apply_to_session(
        self,
        persona_name: str,
        session_id_or_name: str,
        sessions: "SessionStore",
    ) -> Persona:
        """Update a session's system prompt to this persona's current version."""
        persona = await self.get(persona_name)
        # Sessions table stores ``system`` at the session row level.  We
        # update it directly — the SessionStore doesn't expose an
        # explicit setter (multi-turn history stays intact regardless).
        try:
            session = await sessions.get_session(session_id_or_name)
        except Exception as exc:  # noqa: BLE001
            raise PersonaError(f"session lookup failed: {exc}") from exc

        conn = self._db.conn
        async with self._db.write_lock:
            await conn.execute(
                "UPDATE sessions SET system = ?, last_used_at = ? "
                "WHERE session_id = ?",
                (persona.system_prompt, utcnow().isoformat(), session.session_id),
            )
            await conn.commit()
        _log.info(
            "personas.applied_to_session",
            persona=persona_name,
            session=session.session_id,
        )
        return persona

    async def apply_to_delegate(
        self,
        persona_name: str,
        delegate: "DelegateAgent",
        *,
        worker_name: str | None = None,
    ) -> Persona:
        """Register (or replace) a delegate worker from this persona."""
        persona = await self.get(persona_name)
        from nexus.agents.multi import AgentSpec

        spec = AgentSpec(
            name=worker_name or persona.name,
            system_prompt=persona.system_prompt,
            temperature=persona.temperature or 0.2,
            model_hint=persona.model_hint,
        )
        delegate.register_worker(spec)
        _log.info(
            "personas.applied_to_delegate",
            persona=persona_name,
            worker=spec.name,
        )
        return persona

    def as_agent_spec(self, persona: Persona, *, name: str | None = None) -> Any:
        """Build a runtime :class:`AgentSpec` without persisting a worker.

        Handy for ad-hoc debate panels or one-shot agent runs where
        you don't want to mutate the delegate's registered pool.
        """
        from nexus.agents.multi import AgentSpec

        return AgentSpec(
            name=name or persona.name,
            system_prompt=persona.system_prompt,
            temperature=persona.temperature or 0.2,
            model_hint=persona.model_hint,
        )

    # ------------------------------------------------------------------
    # Import / export
    # ------------------------------------------------------------------

    async def export_dict(self, name_or_id: str) -> dict[str, Any]:
        """Serialise a persona (with current version) to a plain dict."""
        p = await self.get(name_or_id)
        return {
            "name": p.name,
            "description": p.description,
            "author": p.author,
            "tags": list(p.tags),
            "version": p.current_version,
            "system_prompt": p.system_prompt,
            "temperature": p.temperature,
            "model_hint": p.model_hint,
            "examples": list(p.examples),
            "metadata": dict(p.metadata),
        }

    async def export_yaml(self, name_or_id: str) -> str:
        """Return the persona as a YAML document."""
        import yaml

        data = await self.export_dict(name_or_id)
        return yaml.safe_dump(data, sort_keys=False, allow_unicode=True)

    async def import_dict(
        self,
        data: dict[str, Any],
        *,
        overwrite: bool = False,
    ) -> Persona:
        """Load a persona from a serialised dict.

        ``overwrite=True`` will replace an existing persona by name via
        :meth:`update`; ``False`` (default) raises on name collision.
        """
        name = str(data.get("name") or "").strip()
        if not name:
            raise PersonaError("import payload missing 'name'")
        system_prompt = data.get("system_prompt")
        if not system_prompt:
            raise PersonaError("import payload missing 'system_prompt'")

        existing = await self._get_persona_row(name)
        common = dict(
            description=data.get("description"),
            tags=list(data.get("tags") or []),
            temperature=data.get("temperature"),
            model_hint=data.get("model_hint"),
            examples=list(data.get("examples") or []),
        )
        if existing is None:
            return await self.create(
                name=name,
                system_prompt=system_prompt,
                author=data.get("author"),
                metadata=data.get("metadata"),
                change_note="imported",
                **common,
            )
        if not overwrite:
            raise PersonaError(
                f"persona {name!r} already exists; pass overwrite=True to replace"
            )
        return await self.update(
            name, system_prompt=system_prompt, change_note="imported (overwrite)", **common
        )

    async def import_yaml(self, text: str, *, overwrite: bool = False) -> Persona:
        import yaml

        try:
            data = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise PersonaError(f"invalid YAML: {exc}") from exc
        if not isinstance(data, dict):
            raise PersonaError("YAML document must be a mapping")
        return await self.import_dict(data, overwrite=overwrite)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    async def _get_persona_row(self, name_or_id: str) -> Any | None:
        conn = self._db.conn
        async with conn.execute(
            "SELECT * FROM personas WHERE id = ? OR name = ?",
            (name_or_id, name_or_id),
        ) as cur:
            return await cur.fetchone()

    async def _get_version_row(
        self, persona_id: str, version: int
    ) -> Any | None:
        conn = self._db.conn
        async with conn.execute(
            "SELECT * FROM persona_versions "
            "WHERE persona_id = ? AND version = ?",
            (persona_id, int(version)),
        ) as cur:
            return await cur.fetchone()


# ---------------------------------------------------------------------------
# Row helpers
# ---------------------------------------------------------------------------


def _safe_list(raw: str | None) -> list[str]:
    try:
        v = json.loads(raw) if raw else []
    except (json.JSONDecodeError, TypeError):
        return []
    return [str(x) for x in v] if isinstance(v, list) else []


def _row_to_version(row: Any) -> PersonaVersion:
    try:
        examples = json.loads(row["examples_json"]) if row["examples_json"] else []
        if not isinstance(examples, list):
            examples = []
    except (json.JSONDecodeError, TypeError):
        examples = []
    return PersonaVersion(
        id=row["id"],
        persona_id=row["persona_id"],
        version=int(row["version"]),
        system_prompt=row["system_prompt"],
        temperature=(
            float(row["temperature"]) if row["temperature"] is not None else None
        ),
        model_hint=row["model_hint"],
        examples=[e for e in examples if isinstance(e, dict)],
        change_note=row["change_note"],
        created_at=datetime.fromisoformat(row["created_at"]),
    )


def _row_to_persona(row: Any, version_row: Any | None) -> Persona:
    tags = _safe_list(row["tags_json"])
    try:
        meta = json.loads(row["metadata_json"]) if row["metadata_json"] else {}
        if not isinstance(meta, dict):
            meta = {}
    except (json.JSONDecodeError, TypeError):
        meta = {}
    if version_row is not None:
        v = _row_to_version(version_row)
        system_prompt = v.system_prompt
        temperature = v.temperature
        model_hint = v.model_hint
        examples = v.examples
    else:
        system_prompt = ""
        temperature = None
        model_hint = None
        examples = []
    return Persona(
        id=row["id"],
        name=row["name"],
        description=row["description"],
        author=row["author"],
        tags=tags,
        current_version=int(row["current_version"]),
        created_at=datetime.fromisoformat(row["created_at"]),
        updated_at=datetime.fromisoformat(row["updated_at"]),
        metadata=meta,
        system_prompt=system_prompt,
        temperature=temperature,
        model_hint=model_hint,
        examples=examples,
    )
