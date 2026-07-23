"""Configuration subsystem — schema, defaults, loader.

Public API::

    from nexus.config import NexusConfig, load_config, get_config

The rest is implementation detail.  Callers should never import from
``nexus.config.schema`` directly — use the re-exports here so we can move
things around later without breaking callers.
"""

from __future__ import annotations

from nexus.config.defaults import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_DATA_DIR,
    DEFAULT_DB_PATH,
    DEFAULT_ENV_FILE,
    DEFAULT_LOG_DIR,
    DEFAULT_VECTORS_DIR,
    starter_yaml_content,
)
from nexus.config.loader import (
    ensure_data_dirs,
    get_config,
    load_config,
    reload_config,
)
from nexus.config.schema import (
    BackendConfig,
    BackendsConfig,
    CacheConfig,
    NexusConfig,
    ObservabilityConfig,
    RouterConfig,
    ServerConfig,
    TaskTypeConfig,
)

__all__ = [
    # paths / bootstrap
    "DEFAULT_CONFIG_PATH",
    "DEFAULT_DATA_DIR",
    "DEFAULT_DB_PATH",
    "DEFAULT_ENV_FILE",
    "DEFAULT_LOG_DIR",
    "DEFAULT_VECTORS_DIR",
    "starter_yaml_content",
    # loader
    "ensure_data_dirs",
    "get_config",
    "load_config",
    "reload_config",
    # schemas
    "BackendConfig",
    "BackendsConfig",
    "CacheConfig",
    "NexusConfig",
    "ObservabilityConfig",
    "RouterConfig",
    "ServerConfig",
    "TaskTypeConfig",
]
