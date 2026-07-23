"""Configuration loading — combines YAML + env + .env + kwargs.

Pydantic-settings gives us env + ``.env`` for free.  We add a custom source
for the YAML file so a single ``load_config()`` call yields a fully-merged
:class:`~nexus.config.schema.NexusConfig` instance.

Priority (highest first):

1. Constructor kwargs — used by tests and CLI overrides.
2. ``NEXUS_*`` environment variables.
3. ``.env`` file (loaded by pydantic-settings itself).
4. YAML file (``~/.nexus/config/nexus.yaml`` by default).
5. Built-in schema defaults.

The module also exposes :func:`get_config` — a lazily-populated singleton so
subsystems that don't get config injected can still find it.  This is an
escape hatch; the primary pattern is "server builds config once, threads it
down".
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import structlog
import yaml
from pydantic.fields import FieldInfo
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource

from nexus.config.defaults import (
    DEFAULT_CACHE_DIR,
    DEFAULT_CONFIG_DIR,
    DEFAULT_CONFIG_PATH,
    DEFAULT_DATA_DIR,
    DEFAULT_LOG_DIR,
    DEFAULT_VECTORS_DIR,
)
from nexus.config.schema import NexusConfig

_log = structlog.get_logger(__name__)

# The env var users can point at a non-default YAML.  We pick it up inside
# ``settings_customise_sources`` (which runs during ``NexusConfig()``
# construction) so callers don't have to plumb the path through kwargs.
_CONFIG_PATH_ENV_VAR = "NEXUS_CONFIG_PATH"


# ---------------------------------------------------------------------------
# Custom YAML source for pydantic-settings
# ---------------------------------------------------------------------------


class YamlSettingsSource(PydanticBaseSettingsSource):
    """Reads a YAML file and exposes it as a pydantic-settings source.

    Robust to a missing file (returns empty dict — schema defaults win) and to
    a malformed file (logs a warning and returns empty).  Never raises during
    settings construction — a bad YAML shouldn't break server startup, it
    should degrade to defaults with a loud log.
    """

    def __init__(self, settings_cls: type[BaseSettings], yaml_path: Path | None):
        super().__init__(settings_cls)
        self._path = yaml_path
        self._data: dict[str, Any] = self._load()

    def _load(self) -> dict[str, Any]:
        if self._path is None or not self._path.exists():
            _log.debug("config.yaml_missing", path=str(self._path))
            return {}
        try:
            with self._path.open("r", encoding="utf-8") as fh:
                loaded = yaml.safe_load(fh)
        except yaml.YAMLError as exc:
            _log.warning(
                "config.yaml_parse_error",
                path=str(self._path),
                error=str(exc),
                hint="Falling back to schema defaults for this session.",
            )
            return {}
        except OSError as exc:
            _log.warning("config.yaml_read_error", path=str(self._path), error=str(exc))
            return {}
        if loaded is None:
            return {}
        if not isinstance(loaded, dict):
            _log.warning(
                "config.yaml_wrong_shape",
                path=str(self._path),
                got=type(loaded).__name__,
                hint="Top-level YAML must be a mapping.",
            )
            return {}
        return loaded

    # ---- PydanticBaseSettingsSource protocol -----------------------------

    def get_field_value(
        self, field: FieldInfo, field_name: str
    ) -> tuple[Any, str, bool]:
        # ``value, key, is_complex`` — pydantic-settings uses ``is_complex`` to
        # decide whether to attempt JSON-decoding a string value.  Our YAML
        # values are already typed by the parser, so complex = False.
        value = self._data.get(field_name)
        return value, field_name, False

    def __call__(self) -> dict[str, Any]:
        # Return raw YAML values directly.  We deliberately skip
        # ``prepare_field_value`` because pydantic-settings' default
        # implementation tries to ``json.loads`` any value whose field type
        # looks complex (nested BaseModel, dict, list) — but our YAML parser
        # already produced Python-native objects, not JSON strings.  Passing
        # a dict through ``json.loads`` raises ``TypeError``.  Filtering
        # against ``model_fields`` limits us to keys the schema declares.
        merged: dict[str, Any] = {}
        for field_name in self.settings_cls.model_fields:
            if field_name in self._data and self._data[field_name] is not None:
                merged[field_name] = self._data[field_name]
        return merged


# ---------------------------------------------------------------------------
# The config class the loader builds — subclass so we can hook sources
# without polluting the schema module.
# ---------------------------------------------------------------------------


class _NexusConfigWithYaml(NexusConfig):
    """Subclass that wires in the YAML source alongside env + init."""

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        yaml_path = _resolve_yaml_path()
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            YamlSettingsSource(settings_cls, yaml_path),
            file_secret_settings,
        )


def _resolve_yaml_path() -> Path | None:
    """Locate the YAML config file — env override → default path.

    Returns ``None`` if the file doesn't exist; the YAML source then contributes
    nothing and schema defaults win.
    """
    override = os.environ.get(_CONFIG_PATH_ENV_VAR)
    if override:
        return Path(override).expanduser()
    if DEFAULT_CONFIG_PATH.exists():
        return DEFAULT_CONFIG_PATH
    return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

_CACHED_CONFIG: NexusConfig | None = None


def load_config(
    config_path: Path | str | None = None,
    *,
    reload: bool = False,
    **overrides: Any,
) -> NexusConfig:
    """Build a :class:`NexusConfig` from all four sources and cache it.

    Args:
        config_path:  Explicit path to the YAML file.  If given, it wins over
            ``NEXUS_CONFIG_PATH`` and the default location.  ``None`` uses the
            env var or default.
        reload:       If ``True``, ignore the cached config and rebuild.
        **overrides:  Passed as constructor kwargs (top priority — for tests).

    Returns:
        A fully-validated :class:`NexusConfig`.
    """
    global _CACHED_CONFIG
    if _CACHED_CONFIG is not None and not reload and not overrides and config_path is None:
        return _CACHED_CONFIG

    if config_path is not None:
        os.environ[_CONFIG_PATH_ENV_VAR] = str(Path(config_path).expanduser())

    cfg = _NexusConfigWithYaml(**overrides)
    _CACHED_CONFIG = cfg
    _log.debug(
        "config.loaded",
        yaml_path=str(_resolve_yaml_path()),
        data_dir=str(cfg.server.data_dir),
        transport=cfg.server.transport,
        tool_profile=cfg.server.tool_profile,
    )
    return cfg


def get_config() -> NexusConfig:
    """Return the cached config, loading defaults if none was loaded yet.

    This is the escape hatch for callers that can't cleanly receive a config
    reference (e.g. tool handlers registered at import time).  Prefer explicit
    threading everywhere else.
    """
    if _CACHED_CONFIG is None:
        return load_config()
    return _CACHED_CONFIG


def reload_config() -> NexusConfig:
    """Force a re-read from disk.  Used by the dashboard's config editor."""
    return load_config(reload=True)


# ---------------------------------------------------------------------------
# Filesystem bootstrap
# ---------------------------------------------------------------------------


def ensure_data_dirs(cfg: NexusConfig) -> None:
    """Create ``data_dir`` and its known sub-directories if missing.

    Called once at server startup and by ``nexus init``.  Idempotent.  We
    *only* create the directories that current-milestone features write to —
    everything else is created lazily on first use.
    """
    data_dir = cfg.server.data_dir
    for path in (
        data_dir,
        DEFAULT_CONFIG_DIR if data_dir == DEFAULT_DATA_DIR else data_dir / "config",
        DEFAULT_LOG_DIR if data_dir == DEFAULT_DATA_DIR else data_dir / "logs",
        DEFAULT_CACHE_DIR if data_dir == DEFAULT_DATA_DIR else data_dir / "cache",
        DEFAULT_VECTORS_DIR if data_dir == DEFAULT_DATA_DIR else data_dir / "vectors",
    ):
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            _log.error("config.mkdir_failed", path=str(path), error=str(exc))
            raise
