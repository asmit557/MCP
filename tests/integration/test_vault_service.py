"""Integration tests for :class:`SecretVault`.

Exercises the file backend against the real DB.  The keyring backend is
covered by a separate isolated smoke test that swaps its internal
callable so no OS credential store is touched.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from nexus.observability.redaction import (
    _DYNAMIC_SECRET_VALUES,
    clear_registered_secret_values,
    redact_value,
)
from nexus.vault import SecretVault, VaultError


@pytest.fixture(autouse=True)
def _reset_redaction() -> Any:
    """Redaction has module-level state; keep tests independent."""
    clear_registered_secret_values()
    yield
    clear_registered_secret_values()


@pytest.fixture
async def vault(traces_db: Any, tmp_path: Path) -> SecretVault:
    v = SecretVault(traces_db, backend="file", data_dir=str(tmp_path))
    await v.startup()
    return v


class TestNameValidation:
    async def test_lowercase_normalised_to_upper(
        self, vault: SecretVault
    ) -> None:
        info = await vault.set("my_key", "value123")
        assert info.name == "MY_KEY"

    async def test_leading_digit_rejected(self, vault: SecretVault) -> None:
        with pytest.raises(VaultError):
            await vault.set("1BAD", "v")

    async def test_special_chars_rejected(self, vault: SecretVault) -> None:
        with pytest.raises(VaultError):
            await vault.set("BAD-NAME", "v")

    async def test_empty_value_rejected(self, vault: SecretVault) -> None:
        with pytest.raises(VaultError, match="value"):
            await vault.set("EMPTY_VALUE", "")


class TestCRUD:
    async def test_set_then_get(self, vault: SecretVault) -> None:
        await vault.set("TEST", "secret-value-hunter42")
        assert (await vault.get("TEST")) == "secret-value-hunter42"

    async def test_get_missing_returns_none(self, vault: SecretVault) -> None:
        assert (await vault.get("NOPE")) is None

    async def test_overwrite_updates_value(self, vault: SecretVault) -> None:
        await vault.set("TEST", "first-value")
        await vault.set("TEST", "second-value")
        assert (await vault.get("TEST")) == "second-value"

    async def test_delete_removes_secret(self, vault: SecretVault) -> None:
        await vault.set("TEST", "byebye-key")
        removed = await vault.delete("TEST")
        assert removed is True
        assert (await vault.get("TEST")) is None

    async def test_delete_missing_returns_false(self, vault: SecretVault) -> None:
        assert (await vault.delete("NEVER_SET")) is False


class TestListing:
    async def test_names_and_info(self, vault: SecretVault) -> None:
        await vault.set("ALPHA", "one-alpha-token")
        await vault.set("BETA", "two-beta-token")
        names = await vault.list_names()
        assert set(names) == {"ALPHA", "BETA"}

        info = await vault.list_info()
        # Newest first (BETA came second).
        assert info[0].name == "BETA"

    async def test_list_never_returns_values(self, vault: SecretVault) -> None:
        await vault.set("HIDDEN", "top-secret-value")
        info = await vault.list_info()
        # The dataclass has no "value" field at all — this is a
        # structural guarantee, not a runtime check.
        assert not hasattr(info[0], "value")


class TestChangeListeners:
    async def test_listener_fires_on_set_and_delete(
        self, vault: SecretVault
    ) -> None:
        events: list[tuple[str, str, str | None]] = []
        vault.on_change(lambda op, name, val: events.append((op, name, val)))

        await vault.set("WATCHED", "watched-value-42")
        await vault.delete("WATCHED")

        assert [(e[0], e[1]) for e in events] == [
            ("set", "WATCHED"),
            ("delete", "WATCHED"),
        ]
        assert events[0][2] == "watched-value-42"
        assert events[1][2] is None


class TestRedactionIntegration:
    async def test_stored_value_masked_in_arbitrary_strings(
        self, vault: SecretVault
    ) -> None:
        from nexus.observability.redaction import register_secret_value

        await vault.set("MY_TOKEN", "very-unique-value-abc")
        # Register through the same hook the server startup uses.
        register_secret_value("very-unique-value-abc")

        line = "Fetch failed: X-Token=very-unique-value-abc"
        assert "very-unique-value-abc" not in redact_value(line)
        assert "***REDACTED***" in redact_value(line)

    async def test_short_secrets_are_not_registered(self) -> None:
        from nexus.observability.redaction import register_secret_value

        register_secret_value("hi")
        # Below the 6-char minimum → never enters the pattern set.
        assert "hi" not in _DYNAMIC_SECRET_VALUES


class TestPersistence:
    async def test_survives_service_restart(
        self, traces_db: Any, tmp_path: Path
    ) -> None:
        v1 = SecretVault(traces_db, backend="file", data_dir=str(tmp_path))
        await v1.startup()
        await v1.set("PERSISTED", "persisted-secret-value")

        # Fresh instance against the same DB + data dir — reload path.
        v2 = SecretVault(traces_db, backend="file", data_dir=str(tmp_path))
        await v2.startup()
        assert (await v2.get("PERSISTED")) == "persisted-secret-value"
        assert "PERSISTED" in (await v2.list_names())


class TestKeyringSwappable:
    """The keyring backend defers imports; stub it out for a smoke check."""

    async def test_keyring_backend_kind_recorded(
        self,
        traces_db: Any,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Substitute a dict-backed fake for the keyring module so we don't
        # touch the real OS credential store during CI.
        store: dict[tuple[str, str], str] = {}

        class _FakeKeyring:
            def set_password(self, service: str, name: str, value: str) -> None:
                store[(service, name)] = value

            def get_password(self, service: str, name: str) -> str | None:
                return store.get((service, name))

            def delete_password(self, service: str, name: str) -> None:
                store.pop((service, name), None)

        import sys

        fake = _FakeKeyring()
        monkeypatch.setitem(sys.modules, "keyring", fake)  # type: ignore[arg-type]

        # Provide the errors submodule that the delete path imports.
        class _Errors:
            class PasswordDeleteError(Exception):
                pass

        monkeypatch.setitem(sys.modules, "keyring.errors", _Errors)  # type: ignore[arg-type]

        v = SecretVault(traces_db, backend="keyring", data_dir=str(tmp_path))
        await v.startup()
        info = await v.set("KEYRING_TEST", "kr-value-secret42")
        assert info.backend == "keyring"
        assert (await v.get("KEYRING_TEST")) == "kr-value-secret42"
