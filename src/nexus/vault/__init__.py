"""Local secrets vault — encrypted-at-rest secret storage.

Public API::

    from nexus.vault import SecretVault, VaultError
    from nexus.vault.resolver import resolve_text, resolve_any

The default backend is the OS keyring (Credential Manager / Keychain /
Secret Service).  An encrypted-file fallback ships for headless boxes.

Secrets are referenced from prompts + tool args via the
``{{vault.NAME}}`` template — resolved just before dispatch to the
backend so the raw value never lands in Nexus's traces or logs.
"""

from __future__ import annotations

from nexus.vault.backends import VaultBackendError
from nexus.vault.service import SecretInfo, SecretVault, VaultError

__all__ = [
    "SecretInfo",
    "SecretVault",
    "VaultBackendError",
    "VaultError",
]
