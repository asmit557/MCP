"""Storage backends for the local secrets vault.

Two implementations ship — the vault picks one at startup based on
``config.vault.backend``:

* :class:`KeyringBackend` — reads / writes through the ``keyring`` library
  which hits the OS credential store (Windows Credential Manager, macOS
  Keychain, Linux Secret Service / kwallet).  Requires the ``[personal]``
  extras group.  This is the default because it's the safest place for a
  secret on any machine that has a keyring daemon.

* :class:`FileBackend` — writes a Fernet-encrypted JSON blob under
  ``<data_dir>/vault.enc``.  Key is derived from a per-install passphrase
  file (created on first use, chmod 600) via PBKDF2-HMAC-SHA256.  Use
  this on headless servers or when the keyring extra isn't installed.

Both expose the same three coroutines: ``set``, ``get``, ``delete``.  A
missing name in ``get`` returns ``None`` — the service layer decides
whether that is an error.
"""

from __future__ import annotations

import base64
import json
import os
import secrets as _secrets
from pathlib import Path
from typing import Protocol


_SERVICE_NAME = "nexus"
"""Namespace used inside the OS credential store so we don't collide with
other apps that also use ``keyring`` (many devs share a Keychain)."""


class VaultBackendError(Exception):
    """Raised when a backend can't be initialised or a store operation fails."""


class VaultBackend(Protocol):
    """Minimal shape every backend satisfies."""

    async def set(self, name: str, value: str) -> None: ...
    async def get(self, name: str) -> str | None: ...
    async def delete(self, name: str) -> None: ...


# ---------------------------------------------------------------------------
# Keyring backend
# ---------------------------------------------------------------------------


class KeyringBackend:
    """Reads / writes secrets via the ``keyring`` library.

    ``keyring`` proxies to whichever backend is available (Credential
    Manager on Windows, Keychain on macOS, Secret Service on Linux).
    All calls are synchronous under the hood — we wrap them in
    ``asyncio.to_thread`` so the async surface stays consistent with
    the file backend and doesn't block the event loop.
    """

    def __init__(self) -> None:
        try:
            import keyring  # noqa: F401 — imported for side-effect check
        except ImportError as exc:
            raise VaultBackendError(
                "keyring backend requires the [personal] extras "
                '(pip install "nexus-mcp[personal]")'
            ) from exc

    async def set(self, name: str, value: str) -> None:
        import asyncio
        import keyring

        await asyncio.to_thread(keyring.set_password, _SERVICE_NAME, name, value)

    async def get(self, name: str) -> str | None:
        import asyncio
        import keyring

        return await asyncio.to_thread(keyring.get_password, _SERVICE_NAME, name)

    async def delete(self, name: str) -> None:
        import asyncio
        import keyring
        from keyring.errors import PasswordDeleteError

        def _do_delete() -> None:
            try:
                keyring.delete_password(_SERVICE_NAME, name)
            except PasswordDeleteError:
                # Idempotent — "already gone" is not an error.
                pass

        await asyncio.to_thread(_do_delete)


# ---------------------------------------------------------------------------
# File backend
# ---------------------------------------------------------------------------


class FileBackend:
    """Fernet-encrypted JSON blob under ``<data_dir>/vault.enc``.

    The Fernet key is derived once from a per-install passphrase stored
    alongside the blob (``vault.key``) via PBKDF2-HMAC-SHA256 with 200k
    iterations.  The passphrase file is created with ``0o600`` perms on
    POSIX; Windows relies on the parent data dir's ACLs.

    Design notes
    ------------

    * **Whole-file rewrite on every set/delete.**  Vault size is expected
      to stay in the low hundreds of entries — a full rewrite is O(n) but
      never a bottleneck at that scale.
    * **PBKDF2 not Argon2.**  Argon2 is stronger but adds a heavy dep;
      PBKDF2 at 200k iterations is enough for a locally-stored blob whose
      threat model is filesystem access, not GPU-farm cracking.
    * **Migration**: if the passphrase file is deleted, the vault becomes
      unreadable — this is by design.  Rotate by re-setting every secret.
    """

    _PBKDF2_ITERATIONS = 200_000

    def __init__(self, data_dir: str | Path) -> None:
        try:
            from cryptography.fernet import Fernet  # noqa: F401
            from cryptography.hazmat.primitives.kdf.pbkdf2 import (
                PBKDF2HMAC,  # noqa: F401
            )
        except ImportError as exc:
            raise VaultBackendError(
                "file backend requires the [personal] extras "
                '(pip install "nexus-mcp[personal]")'
            ) from exc

        self._dir = Path(data_dir).expanduser().resolve()
        self._blob_path = self._dir / "vault.enc"
        self._key_path = self._dir / "vault.key"

    # ------------------------------------------------------------------
    # Public coroutines
    # ------------------------------------------------------------------

    async def set(self, name: str, value: str) -> None:
        import asyncio

        await asyncio.to_thread(self._write_entry, name, value)

    async def get(self, name: str) -> str | None:
        import asyncio

        return await asyncio.to_thread(self._read_entry, name)

    async def delete(self, name: str) -> None:
        import asyncio

        await asyncio.to_thread(self._delete_entry, name)

    # ------------------------------------------------------------------
    # Thread-side implementation
    # ------------------------------------------------------------------

    def _ensure_key(self) -> bytes:
        """Return the Fernet key, generating one on first call."""
        from cryptography.fernet import Fernet
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

        self._dir.mkdir(parents=True, exist_ok=True)
        if not self._key_path.exists():
            # First-run bootstrap: passphrase = 32 random bytes b64-encoded,
            # salt = 16 random bytes.  We stash both in the key file.
            passphrase = base64.urlsafe_b64encode(_secrets.token_bytes(32)).decode()
            salt = _secrets.token_bytes(16)
            payload = {"pass": passphrase, "salt": base64.b64encode(salt).decode()}
            self._key_path.write_text(json.dumps(payload), encoding="utf-8")
            try:
                os.chmod(self._key_path, 0o600)
            except OSError:
                # Windows: ACL semantics differ; owning-user perms are the
                # relevant control, and the parent data dir is expected to
                # already be user-owned.
                pass

        with open(self._key_path, encoding="utf-8") as fh:
            payload = json.load(fh)
        salt = base64.b64decode(payload["salt"])
        kdf = PBKDF2HMAC(
            algorithm=hashes.SHA256(),
            length=32,
            salt=salt,
            iterations=self._PBKDF2_ITERATIONS,
        )
        derived = kdf.derive(payload["pass"].encode("utf-8"))
        return base64.urlsafe_b64encode(derived)

    def _load_entries(self) -> dict[str, str]:
        from cryptography.fernet import Fernet, InvalidToken

        if not self._blob_path.exists():
            return {}
        key = self._ensure_key()
        try:
            plaintext = Fernet(key).decrypt(self._blob_path.read_bytes())
        except InvalidToken as exc:
            raise VaultBackendError(
                "vault blob failed to decrypt — vault.key may have been "
                "rotated or the blob is corrupt"
            ) from exc
        data = json.loads(plaintext.decode("utf-8"))
        return {str(k): str(v) for k, v in data.items()}

    def _save_entries(self, entries: dict[str, str]) -> None:
        from cryptography.fernet import Fernet

        key = self._ensure_key()
        payload = json.dumps(entries).encode("utf-8")
        ciphertext = Fernet(key).encrypt(payload)
        # Atomic write via temp file + os.replace — a crash mid-write can
        # never leave the vault half-written.
        tmp = self._blob_path.with_suffix(".enc.tmp")
        tmp.write_bytes(ciphertext)
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        os.replace(tmp, self._blob_path)

    def _write_entry(self, name: str, value: str) -> None:
        entries = self._load_entries()
        entries[name] = value
        self._save_entries(entries)

    def _read_entry(self, name: str) -> str | None:
        entries = self._load_entries()
        return entries.get(name)

    def _delete_entry(self, name: str) -> None:
        entries = self._load_entries()
        if name in entries:
            del entries[name]
            self._save_entries(entries)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def build_backend(kind: str, *, data_dir: str | Path) -> VaultBackend:
    """Return a backend of the requested kind.

    ``kind`` is validated against the two supported values.  Any other
    string raises so a misconfiguration surfaces at startup rather than
    at the first ``vault_set`` call.
    """
    if kind == "keyring":
        return KeyringBackend()
    if kind == "file":
        return FileBackend(data_dir)
    raise VaultBackendError(f"unknown vault backend: {kind!r}")


__all__ = [
    "FileBackend",
    "KeyringBackend",
    "VaultBackend",
    "VaultBackendError",
    "build_backend",
]
