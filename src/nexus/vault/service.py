"""Local secrets vault — encrypted secret storage + auto-redaction.

The service coordinates two things:

1. The **name index** in the ``secrets`` table so listing / dashboard
   queries don't touch the keyring (which can be slow and prompts the
   user on some platforms).
2. The **secret bytes** which live in whichever :class:`VaultBackend`
   was picked at startup (keyring by default, encrypted file as a
   headless fallback).

Retrieval is deliberately not exposed as an MCP tool.  Only in-process
callers (guardrail resolvers, backend adapters, the CLI) can pull raw
values via :meth:`SecretVault.get`.  Everything else must reference
secrets by name through the ``{{vault.NAME}}`` template — see
:mod:`nexus.vault.resolver`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import structlog

from nexus.observability.traces_db import TracesDB
from nexus.observability.tracing import utcnow
from nexus.vault.backends import VaultBackend, VaultBackendError, build_backend

_log = structlog.get_logger(__name__)

_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")
"""Vault names look like env vars — SHOUTY_SNAKE_CASE, ≤ 64 chars, must
start with a letter.  Enforced so the ``{{vault.NAME}}`` template stays
easy to parse and impossible to confuse with regular text."""


class VaultError(Exception):
    """Raised for validation / lookup errors surfaced to MCP tool callers."""


@dataclass(frozen=True, slots=True)
class SecretInfo:
    """One row from the ``secrets`` table.  Never carries the value."""

    name: str
    backend: str
    created_at: datetime
    updated_at: datetime
    last_used_at: datetime | None


class SecretVault:
    """Facade over a backend + the ``secrets`` metadata table.

    Not thread-safe against concurrent ``set``/``delete`` on the same
    name — the MCP tool layer runs single-threaded on the asyncio loop
    which serialises for us.
    """

    def __init__(
        self,
        db: TracesDB,
        *,
        backend: str = "keyring",
        data_dir: str,
    ) -> None:
        self._db = db
        self._backend_kind = backend
        self._backend: VaultBackend = build_backend(backend, data_dir=data_dir)
        # Notified when a secret is set / deleted so listeners (like the
        # redaction processor) can refresh their in-memory pattern set.
        self._change_listeners: list[Any] = []

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def startup(self) -> None:
        """Nothing to bootstrap — table + backend are ready lazily.

        Kept for symmetry with other subsystems so wiring is uniform.
        """
        _log.info("vault.ready", backend=self._backend_kind)

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    async def set(self, name: str, value: str) -> SecretInfo:
        """Store or overwrite a secret."""
        clean_name = _validate_name(name)
        if not isinstance(value, str) or not value:
            raise VaultError("value must be a non-empty string")

        now = utcnow().isoformat()
        # 1. Backend first — if the backend rejects, we never persist
        # a bogus name row.
        try:
            await self._backend.set(clean_name, value)
        except VaultBackendError as exc:
            raise VaultError(str(exc)) from exc

        # 2. Metadata upsert.
        async with self._db.write_lock:
            async with self._db.conn.execute(
                "SELECT name FROM secrets WHERE name = ?", (clean_name,)
            ) as cur:
                existing = await cur.fetchone()
            if existing is None:
                await self._db.conn.execute(
                    """
                    INSERT INTO secrets
                        (name, backend, created_at, updated_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (clean_name, self._backend_kind, now, now),
                )
            else:
                await self._db.conn.execute(
                    """
                    UPDATE secrets
                    SET backend = ?, updated_at = ?
                    WHERE name = ?
                    """,
                    (self._backend_kind, now, clean_name),
                )
            await self._db.conn.commit()

        info = await self._require_info(clean_name)
        self._notify_change("set", clean_name, value)
        _log.info("vault.set", name=clean_name, backend=self._backend_kind)
        return info

    async def get(self, name: str) -> str | None:
        """Return the raw secret value, or ``None`` if not stored.

        In-process use only — this coroutine is NOT exposed as an MCP tool.
        Updates ``last_used_at`` so dashboards can spot dead secrets.
        """
        clean_name = _validate_name(name)
        try:
            value = await self._backend.get(clean_name)
        except VaultBackendError as exc:
            raise VaultError(str(exc)) from exc
        if value is not None:
            # Fire-and-forget UPDATE; we don't await under the write lock
            # for a read-only helper to avoid stalling the caller on a
            # cheap timestamp bump.
            now = utcnow().isoformat()
            try:
                async with self._db.write_lock:
                    await self._db.conn.execute(
                        "UPDATE secrets SET last_used_at = ? WHERE name = ?",
                        (now, clean_name),
                    )
                    await self._db.conn.commit()
            except Exception as exc:  # noqa: BLE001
                _log.debug("vault.last_used_update_failed", error=str(exc))
        return value

    async def delete(self, name: str) -> bool:
        """Remove a secret.  Idempotent — a missing name returns ``False``."""
        clean_name = _validate_name(name)
        # Best-effort: nuke the metadata row first so a subsequent list
        # can't see a name whose bytes we've already scheduled for
        # deletion.  Backend delete is idempotent.
        removed = False
        async with self._db.write_lock:
            cur = await self._db.conn.execute(
                "DELETE FROM secrets WHERE name = ?", (clean_name,)
            )
            removed = (cur.rowcount or 0) > 0
            await self._db.conn.commit()
        try:
            await self._backend.delete(clean_name)
        except VaultBackendError as exc:
            _log.warning("vault.backend_delete_failed", error=str(exc))

        if removed:
            self._notify_change("delete", clean_name, None)
        _log.info("vault.delete", name=clean_name, removed=removed)
        return removed

    async def list_info(self) -> list[SecretInfo]:
        """Every stored secret's metadata — never the value."""
        async with self._db.conn.execute(
            """
            SELECT name, backend, created_at, updated_at, last_used_at
            FROM secrets
            ORDER BY updated_at DESC
            """
        ) as cur:
            rows = await cur.fetchall()
        return [
            SecretInfo(
                name=r["name"],
                backend=r["backend"],
                created_at=datetime.fromisoformat(r["created_at"]),
                updated_at=datetime.fromisoformat(r["updated_at"]),
                last_used_at=(
                    datetime.fromisoformat(r["last_used_at"])
                    if r["last_used_at"]
                    else None
                ),
            )
            for r in rows
        ]

    async def list_names(self) -> list[str]:
        """Just the names — used by the redaction processor on startup."""
        return [i.name for i in await self.list_info()]

    async def snapshot_values(self) -> dict[str, str]:
        """Fetch every secret's raw value.  In-process use only.

        Called once at startup to warm the redaction pattern set.  Never
        exposed as an MCP tool — see :meth:`get` for the single-secret
        counterpart.
        """
        out: dict[str, str] = {}
        for info in await self.list_info():
            try:
                v = await self._backend.get(info.name)
            except VaultBackendError:
                continue
            if v:
                out[info.name] = v
        return out

    # ------------------------------------------------------------------
    # Change notifications
    # ------------------------------------------------------------------

    def on_change(self, listener: Any) -> None:
        """Register a listener called on every ``set`` / ``delete``.

        Listener signature: ``(op: "set"|"delete", name: str,
        value: str | None) -> None``.  Runs synchronously inside the
        vault call — keep the callback fast and side-effect-free
        (this is what wires the redaction processor).
        """
        self._change_listeners.append(listener)

    def _notify_change(self, op: str, name: str, value: str | None) -> None:
        for cb in self._change_listeners:
            try:
                cb(op, name, value)
            except Exception as exc:  # noqa: BLE001
                _log.warning("vault.listener_failed", error=str(exc))

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    async def _require_info(self, name: str) -> SecretInfo:
        async with self._db.conn.execute(
            """
            SELECT name, backend, created_at, updated_at, last_used_at
            FROM secrets WHERE name = ?
            """,
            (name,),
        ) as cur:
            row = await cur.fetchone()
        assert row is not None  # invariant: caller just inserted it
        return SecretInfo(
            name=row["name"],
            backend=row["backend"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            last_used_at=(
                datetime.fromisoformat(row["last_used_at"])
                if row["last_used_at"]
                else None
            ),
        )


def _validate_name(name: str) -> str:
    """Normalise + validate a vault name.  Raises :class:`VaultError`."""
    if not isinstance(name, str):
        raise VaultError("name must be a string")
    cleaned = name.strip().upper()
    if not _NAME_RE.match(cleaned):
        raise VaultError(
            "name must match ^[A-Z][A-Z0-9_]{0,63}$ (env-var style)"
        )
    return cleaned


__all__ = [
    "SecretInfo",
    "SecretVault",
    "VaultError",
]
