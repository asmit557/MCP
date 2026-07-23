"""End-to-end CRUD + versioning for :class:`PersonaService`."""

from __future__ import annotations

from typing import Any

import pytest

from nexus.personas import PersonaError, PersonaService


@pytest.fixture
async def service(traces_db: Any) -> PersonaService:
    return PersonaService(traces_db)


class TestSeed:
    async def test_startup_seeds_two_builtins(self, service: PersonaService) -> None:
        added = await service.startup()
        assert added == 2
        listed = await service.list()
        assert {p.name for p in listed} >= {"code-reviewer", "socratic-teacher"}

    async def test_startup_is_idempotent(self, service: PersonaService) -> None:
        await service.startup()
        added_again = await service.startup()
        assert added_again == 0


class TestCreate:
    async def test_creates_at_version_one(self, service: PersonaService) -> None:
        p = await service.create(
            name="custom", system_prompt="You are custom.", tags=["test"]
        )
        assert p.current_version == 1
        assert p.system_prompt == "You are custom."

    async def test_duplicate_name_rejected(self, service: PersonaService) -> None:
        await service.create(name="dup", system_prompt="v1")
        with pytest.raises(PersonaError, match="already exists"):
            await service.create(name="dup", system_prompt="v2")

    async def test_empty_prompt_rejected(self, service: PersonaService) -> None:
        with pytest.raises(PersonaError, match="system_prompt"):
            await service.create(name="empty", system_prompt="   ")


class TestUpdate:
    async def test_bumps_version(self, service: PersonaService) -> None:
        await service.create(name="p", system_prompt="v1")
        p2 = await service.update("p", system_prompt="v2 tighter", change_note="tighter")
        assert p2.current_version == 2

    async def test_omitted_fields_inherit_from_current(
        self, service: PersonaService
    ) -> None:
        await service.create(name="q", system_prompt="v1", temperature=0.5)
        # Only change tags; temperature should stay at 0.5.
        p2 = await service.update("q", tags=["new"])
        assert p2.temperature == 0.5

    async def test_list_versions_newest_first(self, service: PersonaService) -> None:
        await service.create(name="r", system_prompt="v1")
        await service.update("r", system_prompt="v2")
        await service.update("r", system_prompt="v3")
        versions = await service.list_versions("r")
        assert [v.version for v in versions] == [3, 2, 1]

    async def test_get_specific_old_version(self, service: PersonaService) -> None:
        await service.create(name="s", system_prompt="v1 original")
        await service.update("s", system_prompt="v2 replaced")
        old = await service.get_version("s", 1)
        assert old.system_prompt == "v1 original"


class TestDelete:
    async def test_deletes_and_reports_true(self, service: PersonaService) -> None:
        await service.create(name="d", system_prompt="x")
        assert await service.delete("d") is True

    async def test_second_delete_returns_false(self, service: PersonaService) -> None:
        await service.create(name="d", system_prompt="x")
        await service.delete("d")
        assert await service.delete("d") is False


class TestYAMLRoundTrip:
    async def test_export_import(self, service: PersonaService) -> None:
        await service.create(
            name="original",
            system_prompt="You are the original.",
            temperature=0.3,
            tags=["yaml", "test"],
        )
        yaml_text = await service.export_yaml("original")
        assert "original" in yaml_text
        # Import back under a new name.
        import yaml

        data = yaml.safe_load(yaml_text)
        data["name"] = "reimported"
        imported = await service.import_dict(data)
        assert imported.name == "reimported"
        assert imported.system_prompt == "You are the original."
        assert imported.temperature == 0.3

    async def test_import_collision_without_overwrite_rejected(
        self, service: PersonaService
    ) -> None:
        await service.create(name="x", system_prompt="v1")
        with pytest.raises(PersonaError, match="already exists"):
            await service.import_dict(
                {"name": "x", "version": "1.0.0", "kind": "persona",
                 "system_prompt": "v2"},
                overwrite=False,
            )
