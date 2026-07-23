"""Self-diagnostics engine behind ``nexus doctor``.

Design
------

Every check is a :class:`DoctorCheck` — one runtime probe that returns a
:class:`CheckResult` with a ``pass`` / ``warn`` / ``fail`` status, a
one-line message, and an optional remedy.  The CLI runs them in
priority order and prints a grouped table.

Checks are grouped by category so the report reads top-to-bottom:

* **runtime** — Python version, platform.
* **config** — YAML present + loadable, env file present.
* **storage** — data dir writable, DB present, schema current.
* **backends** — per-enabled-provider api-key + reachability.
* **optional_deps** — presence + version of every soft dependency.
* **integration** — Claude Desktop registration.

Every check runs in isolation — one failing check must never raise
past the runner.  Failures land in ``CheckResult(status="fail")`` with
the exception rendered into the message.
"""

from __future__ import annotations

import asyncio
import importlib
import platform
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CheckResult:
    """One probe's finding."""

    name: str
    category: str
    status: str  # "pass" | "warn" | "fail" | "skip"
    message: str
    remedy: str | None = None
    details: dict[str, Any] = field(default_factory=dict)


CATEGORIES: tuple[str, ...] = (
    "runtime",
    "config",
    "storage",
    "backends",
    "optional_deps",
    "integration",
)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


async def run_all_checks(
    *,
    include_categories: Iterable[str] | None = None,
) -> list[CheckResult]:
    """Run every built-in check.  ``include_categories`` filters."""
    wanted = set(include_categories) if include_categories else set(CATEGORIES)
    results: list[CheckResult] = []

    check_fns: list[Callable[..., "asyncio.Future | CheckResult | list[CheckResult]"]] = [
        _check_python_version,
        _check_platform,
        _check_config_present,
        _check_config_loadable,
        _check_env_file,
        _check_data_dir,
        _check_database,
        _check_backends,
        _check_optional_deps,
        _check_claude_desktop,
    ]

    for fn in check_fns:
        try:
            out = fn()
            if asyncio.iscoroutine(out):
                out = await out
        except Exception as exc:  # noqa: BLE001
            out = CheckResult(
                name=fn.__name__.removeprefix("_check_"),
                category="runtime",
                status="fail",
                message=f"internal check error: {type(exc).__name__}: {exc}",
                remedy="report this as a bug on GitHub with the full stack trace",
            )
        if isinstance(out, CheckResult):
            batch = [out]
        else:
            batch = list(out)
        for r in batch:
            if r.category in wanted:
                results.append(r)
    return results


def summary_counts(results: list[CheckResult]) -> dict[str, int]:
    counts = {"pass": 0, "warn": 0, "fail": 0, "skip": 0}
    for r in results:
        counts[r.status] = counts.get(r.status, 0) + 1
    return counts


# ---------------------------------------------------------------------------
# Runtime
# ---------------------------------------------------------------------------


def _check_python_version() -> CheckResult:
    major, minor = sys.version_info[:2]
    version_str = f"{major}.{minor}.{sys.version_info.micro}"
    if (major, minor) < (3, 11):
        return CheckResult(
            name="python_version",
            category="runtime",
            status="fail",
            message=f"Python {version_str} < 3.11 required",
            remedy="install Python 3.11 or newer",
        )
    return CheckResult(
        name="python_version",
        category="runtime",
        status="pass",
        message=f"Python {version_str}",
    )


def _check_platform() -> CheckResult:
    return CheckResult(
        name="platform",
        category="runtime",
        status="pass",
        message=f"{platform.system()} {platform.release()} ({platform.machine()})",
    )


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def _check_config_present() -> CheckResult:
    from nexus.config import DEFAULT_CONFIG_PATH

    if DEFAULT_CONFIG_PATH.exists():
        return CheckResult(
            name="config_file",
            category="config",
            status="pass",
            message=f"{DEFAULT_CONFIG_PATH}",
        )
    return CheckResult(
        name="config_file",
        category="config",
        status="warn",
        message=f"no config at {DEFAULT_CONFIG_PATH} — running with defaults",
        remedy="run `nexus init` to create a starter config",
    )


def _check_config_loadable() -> CheckResult:
    try:
        from nexus.config import load_config

        cfg = load_config(reload=True)
    except Exception as exc:  # noqa: BLE001
        return CheckResult(
            name="config_loadable",
            category="config",
            status="fail",
            message=f"config failed to load: {type(exc).__name__}: {exc}",
            remedy="run `nexus config check` for detailed field errors",
        )
    return CheckResult(
        name="config_loadable",
        category="config",
        status="pass",
        message=f"parsed OK (transport={cfg.server.transport}, "
                f"log_level={cfg.server.log_level})",
    )


def _check_env_file() -> CheckResult:
    from nexus.config import DEFAULT_ENV_FILE

    if DEFAULT_ENV_FILE.exists():
        return CheckResult(
            name="env_file",
            category="config",
            status="pass",
            message=f"{DEFAULT_ENV_FILE}",
        )
    return CheckResult(
        name="env_file",
        category="config",
        status="warn",
        message="no .env file — cloud provider API keys unavailable",
        remedy="run `nexus init` to create a starter .env",
    )


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------


def _check_data_dir() -> CheckResult:
    try:
        from nexus.config import load_config

        cfg = load_config()
        data_dir = Path(cfg.server.data_dir)
    except Exception as exc:  # noqa: BLE001
        return CheckResult(
            name="data_dir",
            category="storage",
            status="fail",
            message=f"cannot resolve data_dir: {exc}",
        )
    try:
        data_dir.mkdir(parents=True, exist_ok=True)
        probe = data_dir / ".doctor-write-probe"
        probe.write_bytes(b"ok")
        probe.unlink()
    except OSError as exc:
        return CheckResult(
            name="data_dir",
            category="storage",
            status="fail",
            message=f"data_dir not writable ({data_dir}): {exc}",
            remedy=f"check permissions on {data_dir.parent}",
        )
    return CheckResult(
        name="data_dir",
        category="storage",
        status="pass",
        message=f"{data_dir} (writable)",
    )


def _check_database() -> list[CheckResult]:
    from nexus.config import load_config
    from nexus.observability.traces_db import _CURRENT_SCHEMA_VERSION

    cfg = load_config()
    db_path = Path(cfg.server.data_dir) / "nexus.db"
    if not db_path.exists():
        return [
            CheckResult(
                name="database",
                category="storage",
                status="warn",
                message=f"DB not created yet at {db_path}",
                remedy="run `nexus serve` once — the DB is auto-created on first boot",
            )
        ]
    try:
        import sqlite3

        conn = sqlite3.connect(str(db_path))
        try:
            row = conn.execute(
                "SELECT value FROM _meta WHERE key = 'schema_version'"
            ).fetchone()
            current = row[0] if row else "?"
            cur = conn.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table'"
            ).fetchone()
            table_count = int(cur[0]) if cur else 0
        finally:
            conn.close()
    except Exception as exc:  # noqa: BLE001
        return [
            CheckResult(
                name="database",
                category="storage",
                status="fail",
                message=f"could not open {db_path}: {exc}",
                remedy="delete the DB to reset, or run `nexus backup` first",
            )
        ]

    size_bytes = db_path.stat().st_size
    size_str = _human_size(size_bytes)
    schema_result = CheckResult(
        name="db_schema",
        category="storage",
        status="pass" if current == _CURRENT_SCHEMA_VERSION else "warn",
        message=(
            f"schema v{current} (current: v{_CURRENT_SCHEMA_VERSION})"
            if current == _CURRENT_SCHEMA_VERSION
            else f"schema v{current}, code expects v{_CURRENT_SCHEMA_VERSION}"
        ),
        remedy=(
            None
            if current == _CURRENT_SCHEMA_VERSION
            else "run `nexus serve` — migrations apply automatically on boot"
        ),
    )
    return [
        CheckResult(
            name="database",
            category="storage",
            status="pass",
            message=f"{db_path} ({size_str}, {table_count} tables)",
        ),
        schema_result,
    ]


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------


_BACKEND_NAMES: tuple[str, ...] = (
    "ollama", "lmstudio", "llamacpp", "vllm", "mlx",
    "openai", "anthropic", "groq", "together", "fireworks",
    "deepseek", "gemini", "openrouter", "mistral", "cohere",
)


def _check_backends() -> list[CheckResult]:
    import os

    from nexus.config import load_config

    try:
        cfg = load_config(reload=True)
    except Exception as exc:  # noqa: BLE001
        return [
            CheckResult(
                name="backends",
                category="backends",
                status="fail",
                message=f"config load failed: {exc}",
            )
        ]
    out: list[CheckResult] = []
    enabled_count = 0
    for name in _BACKEND_NAMES:
        bc = getattr(cfg.backends, name, None)
        if bc is None or not bc.enabled:
            continue
        enabled_count += 1
        if bc.api_key_env:
            has_key = bool(os.environ.get(bc.api_key_env))
            out.append(
                CheckResult(
                    name=f"backend:{name}",
                    category="backends",
                    status="pass" if has_key else "warn",
                    message=(
                        f"api key from ${bc.api_key_env} present"
                        if has_key
                        else f"api key ${bc.api_key_env} missing"
                    ),
                    remedy=(
                        None if has_key
                        else f"set {bc.api_key_env} in ~/.nexus/.env or export it"
                    ),
                )
            )
        else:
            base_url = bc.base_url or "(default)"
            out.append(
                CheckResult(
                    name=f"backend:{name}",
                    category="backends",
                    status="pass",
                    message=f"local backend at {base_url}",
                )
            )
    if enabled_count == 0:
        out.append(
            CheckResult(
                name="backends",
                category="backends",
                status="warn",
                message="no backends enabled — router has nothing to route to",
                remedy="enable at least one backend in nexus.yaml (ollama is a good start)",
            )
        )
    return out


# ---------------------------------------------------------------------------
# Optional deps
# ---------------------------------------------------------------------------


# (module, feature area, human name).  Missing modules are ``warn``,
# not ``fail`` — every optional dep is genuinely optional.
_OPTIONAL_DEPS: tuple[tuple[str, str, str], ...] = (
    ("aiosqlite", "storage", "aiosqlite (core DB adapter)"),
    ("httpx", "network", "httpx (cloud backend HTTP)"),
    ("mcp", "protocol", "mcp SDK"),
    ("pydantic", "config", "pydantic v2"),
    ("yaml", "config", "PyYAML"),
    ("structlog", "logging", "structlog"),
    ("rich", "cli", "rich (CLI formatting)"),
    ("typer", "cli", "typer"),
    ("fastapi", "dashboard", "fastapi (dashboard)"),
    ("jinja2", "dashboard", "jinja2 (templates)"),
    ("uvicorn", "dashboard", "uvicorn"),
    ("fitz", "rag", "pymupdf (PDF parsing)"),
    ("pdfplumber", "rag", "pdfplumber (PDF fallback)"),
    ("tree_sitter", "rag", "tree-sitter (code parsing)"),
    ("tree_sitter_languages", "rag", "tree-sitter language grammars"),
    ("duckdb", "sql", "duckdb (SQL agent + CSV parser)"),
    ("lancedb", "vectors", "lancedb (scale vector store)"),
    ("presidio_analyzer", "guardrails", "presidio-analyzer (PII detection)"),
    ("pytesseract", "multimodal", "pytesseract (OCR)"),
    ("PIL", "multimodal", "Pillow (image handling)"),
    ("docker", "agents", "docker SDK (sandbox alt backend)"),
    ("kuzu", "kg", "kuzu (graph DB backend)"),
    ("playwright", "agents", "playwright (browser automation)"),
    ("readability", "agents", "readability-lxml (web research)"),
)


def _check_optional_deps() -> list[CheckResult]:
    out: list[CheckResult] = []
    for module_name, area, human in _OPTIONAL_DEPS:
        try:
            mod = importlib.import_module(module_name)
        except ImportError:
            out.append(
                CheckResult(
                    name=f"dep:{module_name}",
                    category="optional_deps",
                    status="skip",
                    message=f"{human}: not installed",
                    remedy=None,
                    details={"area": area},
                )
            )
            continue
        version = getattr(mod, "__version__", None) or "?"
        out.append(
            CheckResult(
                name=f"dep:{module_name}",
                category="optional_deps",
                status="pass",
                message=f"{human}: v{version}",
                details={"area": area, "version": version},
            )
        )
    return out


# ---------------------------------------------------------------------------
# Integration
# ---------------------------------------------------------------------------


def _check_claude_desktop() -> CheckResult:
    import json

    from nexus.cli import _claude_desktop_config_path

    cfg_path = _claude_desktop_config_path()
    if cfg_path is None or not cfg_path.exists():
        return CheckResult(
            name="claude_desktop",
            category="integration",
            status="skip",
            message="Claude Desktop config not found on this OS profile",
        )
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        return CheckResult(
            name="claude_desktop",
            category="integration",
            status="fail",
            message=f"config exists but unreadable: {exc}",
            remedy="run `nexus init --force` to rewrite the entry",
        )
    servers = (data or {}).get("mcpServers") or {}
    if "nexus" not in servers:
        return CheckResult(
            name="claude_desktop",
            category="integration",
            status="warn",
            message=f"registered servers: {list(servers)}; nexus is NOT registered",
            remedy="run `nexus init` (skip other steps with --force)",
        )
    return CheckResult(
        name="claude_desktop",
        category="integration",
        status="pass",
        message=f"nexus registered in {cfg_path.name}",
    )


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _human_size(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"
