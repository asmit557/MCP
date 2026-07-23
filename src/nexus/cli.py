"""Admin CLI for Nexus.

Commands
--------

* ``nexus version``       — print version and exit.
* ``nexus serve``         — start the MCP server (Claude Desktop calls this).
* ``nexus init``          — bootstrap ``~/.nexus/`` + register with Claude Desktop.
* ``nexus status``        — human-readable snapshot of the current install.
* ``nexus doctor``        — comprehensive self-diagnostics with remedies.
* ``nexus config check``  — deep validation of the loaded YAML.
* ``nexus backup``        — atomic SQLite backup (``VACUUM INTO``).
* ``nexus restore``       — restore from a backup with schema-version guard.
* ``nexus tools list``    — enumerate every registered MCP tool.

Design constraints:

* Every Rich console instance uses ``stderr=True``.  ``stdout`` is reserved
  for the MCP protocol; if a user runs ``nexus serve`` and any CLI helper
  accidentally prints to stdout, Claude's stdio connection breaks.
* Commands are idempotent where possible.  ``nexus init`` on an existing
  install is safe (skips files that already exist unless ``--force``).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import sqlite3
import sys
from pathlib import Path
from typing import Optional

import structlog
import typer
from rich.console import Console
from rich.table import Table

# Silence structlog's default stdout output before any subsystem imports it.
# The real logging setup happens inside ``NexusApp.startup()``; CLI commands
# that don't run the server still shouldn't pollute stdout (``nexus doctor
# --json`` is machine-readable and relies on a clean stdout stream).
structlog.configure(
    wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING),
    logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
    cache_logger_on_first_use=True,
)

from nexus import __version__
from nexus.config import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_ENV_FILE,
    ensure_data_dirs,
    load_config,
    starter_yaml_content,
)
from nexus.config.defaults import starter_env_content

app = typer.Typer(
    name="nexus",
    help="Nexus — the intelligent local LLM router MCP.",
    no_args_is_help=True,
    add_completion=False,
    context_settings={"help_option_names": ["-h", "--help"]},
)

# Sub-apps for nested commands: ``nexus config check``, ``nexus tools list``.
config_app = typer.Typer(
    name="config",
    help="Config commands.",
    no_args_is_help=True,
    add_completion=False,
)
app.add_typer(config_app, name="config")

tools_app = typer.Typer(
    name="tools",
    help="MCP tool commands.",
    no_args_is_help=True,
    add_completion=False,
)
app.add_typer(tools_app, name="tools")

docs_app = typer.Typer(
    name="docs",
    help="Documentation generators.",
    no_args_is_help=True,
    add_completion=False,
)
app.add_typer(docs_app, name="docs")

# Console goes to stderr so `nexus serve` doesn't pollute stdout (MCP protocol).
console = Console(stderr=True)


# =============================================================================
# Commands
# =============================================================================


@app.command()
def version() -> None:
    """Print the Nexus version and exit."""
    console.print(f"nexus [bold]{__version__}[/bold]")


@app.command()
def serve(
    transport: Optional[str] = typer.Option(
        None,
        "--transport",
        "-t",
        help="Override server.transport: stdio | http | both",
    ),
    config: Optional[Path] = typer.Option(
        None,
        "--config",
        "-c",
        help="Path to nexus.yaml (default: ~/.nexus/config/nexus.yaml)",
    ),
    log_level: Optional[str] = typer.Option(
        None,
        "--log-level",
        "-l",
        help="Override server.log_level: debug | info | warning | error",
    ),
) -> None:
    """Start the Nexus MCP server (this is what Claude Desktop invokes)."""
    cfg = load_config(config_path=config, reload=True)
    if transport:
        cfg.server.transport = transport  # type: ignore[assignment]
    if log_level:
        cfg.server.log_level = log_level  # type: ignore[assignment]

    # Import locally so the CLI can start fast even if MCP deps are heavy.
    from nexus.server import NexusApp

    nexus_app = NexusApp(cfg)
    try:
        nexus_app.run()
    except KeyboardInterrupt:
        # anyio surfaces Ctrl+C as KeyboardInterrupt here; the app's own
        # try/finally already ran shutdown, so exit quietly.
        raise SystemExit(0) from None


@app.command()
def init(
    force: bool = typer.Option(
        False,
        "--force",
        "-f",
        help="Overwrite existing config / env files instead of skipping them.",
    ),
    no_claude_register: bool = typer.Option(
        False,
        "--no-claude-register",
        help="Skip auto-registering Nexus with Claude Desktop.",
    ),
) -> None:
    """Bootstrap ``~/.nexus/`` — data dirs, starter config, Claude Desktop wiring."""
    console.print("[bold]Initialising Nexus[/bold]")

    cfg = load_config()

    # 1. Data directory tree.
    ensure_data_dirs(cfg)
    console.print(f"  [green]✓[/green] Data directory: [cyan]{cfg.server.data_dir}[/cyan]")

    # 2. Starter YAML.
    if DEFAULT_CONFIG_PATH.exists() and not force:
        console.print(
            f"  [yellow]•[/yellow] Config exists: [cyan]{DEFAULT_CONFIG_PATH}[/cyan] "
            "(pass [dim]--force[/dim] to overwrite)"
        )
    else:
        DEFAULT_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        DEFAULT_CONFIG_PATH.write_text(starter_yaml_content(), encoding="utf-8")
        console.print(f"  [green]✓[/green] Wrote config: [cyan]{DEFAULT_CONFIG_PATH}[/cyan]")

    # 3. Starter .env — this file holds secrets, so lock it down on POSIX.
    if DEFAULT_ENV_FILE.exists() and not force:
        console.print(f"  [yellow]•[/yellow] Env file exists: [cyan]{DEFAULT_ENV_FILE}[/cyan]")
    else:
        DEFAULT_ENV_FILE.write_text(starter_env_content(), encoding="utf-8")
        try:
            os.chmod(DEFAULT_ENV_FILE, 0o600)  # rw for owner only
        except OSError:
            # Windows chmod is a no-op / errors; NTFS ACLs are the real control.
            pass
        console.print(f"  [green]✓[/green] Wrote env file: [cyan]{DEFAULT_ENV_FILE}[/cyan]")

    # 4. Claude Desktop registration.
    if not no_claude_register:
        written_to = _register_with_claude_desktop()
        if written_to is None:
            console.print(
                "  [yellow]•[/yellow] Claude Desktop config path not found — "
                "register manually per the docs."
            )
        else:
            console.print(
                f"  [green]✓[/green] Registered with Claude Desktop: [cyan]{written_to}[/cyan]"
            )

    console.print(
        "\n[bold green]Done.[/bold green]  Restart Claude Desktop, then look for "
        "the [cyan]nexus[/cyan] MCP tools.  If nothing appears, run "
        "[dim]nexus status[/dim] to check config."
    )


@app.command()
def status() -> None:
    """Print a human-readable snapshot of the current install."""
    cfg = load_config()
    db_path = cfg.server.data_dir / "nexus.db"

    # --- Top-level facts ---
    header = Table(title=f"Nexus {__version__}", show_header=False, box=None, pad_edge=False)
    header.add_column(style="bold")
    header.add_column()
    header.add_row(
        "Config path",
        f"[cyan]{DEFAULT_CONFIG_PATH}[/cyan]"
        + ("  [green](exists)[/green]" if DEFAULT_CONFIG_PATH.exists() else "  [dim](default)[/dim]"),
    )
    header.add_row("Data directory", f"[cyan]{cfg.server.data_dir}[/cyan]")
    db_info = _human_size(db_path.stat().st_size) if db_path.exists() else "[dim]not created[/dim]"
    header.add_row("Database", f"[cyan]{db_path}[/cyan]  ({db_info})")
    header.add_row("Transport", cfg.server.transport)
    header.add_row("Log level", cfg.server.log_level)
    header.add_row("Tool profile", cfg.server.tool_profile)
    console.print(header)
    console.print()

    # --- Backend table ---
    backends_table = Table(title="Backends", show_header=True, header_style="bold")
    backends_table.add_column("Backend")
    backends_table.add_column("Enabled")
    backends_table.add_column("Prio", justify="right")
    backends_table.add_column("Endpoint / API key")

    for name in (
        "ollama",
        "lmstudio",
        "llamacpp",
        "vllm",
        "mlx",
        "openai",
        "anthropic",
        "groq",
        "together",
        "fireworks",
        "deepseek",
        "gemini",
        "openrouter",
        "mistral",
        "cohere",
    ):
        bc = getattr(cfg.backends, name)
        enabled = "[green]yes[/green]" if bc.enabled else "[dim]no[/dim]"
        if bc.base_url:
            endpoint = bc.base_url
        elif bc.api_key_env:
            secret_set = bool(os.environ.get(bc.api_key_env))
            marker = "[green]set[/green]" if secret_set else "[red]missing[/red]"
            endpoint = f"env:[cyan]{bc.api_key_env}[/cyan] {marker}"
        else:
            endpoint = "[dim]—[/dim]"
        backends_table.add_row(name, enabled, str(bc.priority), endpoint)

    console.print(backends_table)


# =============================================================================
# Helpers
# =============================================================================


def _register_with_claude_desktop() -> Path | None:
    """Add Nexus to Claude Desktop's ``mcpServers``.

    Returns the config file path we wrote to, or ``None`` when the file's
    parent directory doesn't exist (which means Claude Desktop isn't
    installed on this OS profile).
    """
    config_path = _claude_desktop_config_path()
    if config_path is None:
        return None
    if not config_path.parent.exists():
        # Claude Desktop dir absent → we don't create it; that would be a
        # weird side-effect for a user who doesn't have the app installed.
        return None

    data: dict = {}
    if config_path.exists():
        try:
            loaded = json.loads(config_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
        except (json.JSONDecodeError, OSError):
            # If the file is corrupt we back it up and start fresh rather than
            # silently losing the user's other MCP configs.
            backup = config_path.with_suffix(".json.bak")
            try:
                shutil.copy2(config_path, backup)
            except OSError:
                pass

    servers = data.setdefault("mcpServers", {})
    nexus_cmd = shutil.which("nexus") or "nexus"
    servers["nexus"] = {
        "command": nexus_cmd,
        "args": ["serve", "--transport", "stdio"],
    }

    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return config_path


def _claude_desktop_config_path() -> Path | None:
    """Return the Claude Desktop config location for this OS, or ``None``.

    Windows ships two variants:

    * The classic installer stores config under ``%APPDATA%\\Claude\\``.
    * The Microsoft Store / MSIX build sandboxes to
      ``%LOCALAPPDATA%\\Packages\\<pkg>\\LocalCache\\Roaming\\Claude*\\``.

    We prefer an existing file over a non-existing default, so returning
    the *first* candidate that already contains a config on disk beats
    creating an orphan file at the classic path when the user actually
    uses the Store version.
    """
    candidates: list[Path] = []
    if sys.platform == "win32":
        appdata = os.environ.get("APPDATA")
        if appdata:
            candidates.append(
                Path(appdata) / "Claude" / "claude_desktop_config.json"
            )
        # MSIX / Store version.  Package name has varied ("Claude",
        # "Claude-3p", etc.) across releases; scan every ``Claude*``
        # package we find.
        local = os.environ.get("LOCALAPPDATA")
        if local:
            packages_root = Path(local) / "Packages"
            if packages_root.is_dir():
                for pkg in packages_root.glob("Claude*"):
                    roaming = pkg / "LocalCache" / "Roaming"
                    if not roaming.is_dir():
                        continue
                    for subdir in roaming.glob("Claude*"):
                        candidates.append(subdir / "claude_desktop_config.json")
    elif sys.platform == "darwin":
        candidates.append(
            Path.home()
            / "Library"
            / "Application Support"
            / "Claude"
            / "claude_desktop_config.json"
        )
    else:
        # Linux (Claude Desktop isn't officially released here yet;
        # this is the conventional XDG location it will end up at if /
        # when it ships.)
        xdg = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
        candidates.append(Path(xdg) / "Claude" / "claude_desktop_config.json")

    if not candidates:
        return None
    # Prefer an existing file so we don't create an orphan at the
    # classic path when the user actually runs the Store version.
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]


def _human_size(n: float) -> str:
    """Format a byte count as e.g. ``"12.4 MB"``."""
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


# =============================================================================
# M6 commands: doctor, config check, backup, restore, tools list
# =============================================================================


_STATUS_STYLE = {
    "pass": "[green]PASS[/green]",
    "warn": "[yellow]WARN[/yellow]",
    "fail": "[red]FAIL[/red]",
    "skip": "[dim]SKIP[/dim]",
}


@app.command()
def doctor(
    show_skips: bool = typer.Option(
        False,
        "--show-skips",
        help="Include SKIP results (missing optional deps, etc).",
    ),
    only: Optional[str] = typer.Option(
        None,
        "--only",
        help="Comma-separated categories to include "
             "(runtime,config,storage,backends,optional_deps,integration).",
    ),
    json_out: bool = typer.Option(
        False,
        "--json",
        help="Emit machine-readable JSON on stdout instead of the table.",
    ),
) -> None:
    """Run every self-check and print a grouped report with remedies."""
    from nexus.cli_doctor import (
        CATEGORIES,
        run_all_checks,
        summary_counts,
    )

    wanted: set[str] | None = None
    if only:
        wanted = {c.strip() for c in only.split(",") if c.strip()}
        unknown = wanted - set(CATEGORIES)
        if unknown:
            console.print(
                f"[red]unknown category:[/red] {', '.join(sorted(unknown))}"
            )
            raise typer.Exit(2)

    results = asyncio.run(
        run_all_checks(include_categories=wanted)
    )
    if not show_skips:
        results = [r for r in results if r.status != "skip"]

    if json_out:
        # Machine output goes to stdout so a caller can pipe / capture it.
        payload = {
            "nexus_version": __version__,
            "summary": summary_counts(results),
            "results": [
                {
                    "name": r.name,
                    "category": r.category,
                    "status": r.status,
                    "message": r.message,
                    "remedy": r.remedy,
                    "details": r.details,
                }
                for r in results
            ],
        }
        print(json.dumps(payload, indent=2))
        # Exit non-zero when anything failed.
        if payload["summary"]["fail"] > 0:
            raise typer.Exit(1)
        return

    console.print(f"[bold]nexus doctor[/bold] — {__version__}")

    grouped: dict[str, list] = {}
    for r in results:
        grouped.setdefault(r.category, []).append(r)

    for category in CATEGORIES:
        rows = grouped.get(category) or []
        if not rows:
            continue
        table = Table(
            title=category,
            show_header=True,
            header_style="bold",
            title_justify="left",
        )
        table.add_column("Status", width=6)
        table.add_column("Check")
        table.add_column("Detail")
        for r in rows:
            style = _STATUS_STYLE.get(r.status, r.status.upper())
            detail = r.message
            if r.remedy:
                detail += f"\n[dim]{r.remedy}[/dim]"
            table.add_row(style, r.name, detail)
        console.print(table)
        console.print()

    counts = summary_counts(results)
    console.print(
        f"[bold]Summary:[/bold] "
        f"[green]{counts['pass']} pass[/green]  "
        f"[yellow]{counts['warn']} warn[/yellow]  "
        f"[red]{counts['fail']} fail[/red]"
        + (f"  [dim]{counts['skip']} skip[/dim]" if counts["skip"] else "")
    )
    if counts["fail"] > 0:
        raise typer.Exit(1)


@config_app.command("check")
def config_check(
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Treat WARN as failure (non-zero exit) — good for CI.",
    ),
) -> None:
    """Validate the loaded YAML: env vars, paths, enabled-but-unreachable deps."""
    console.print("[bold]nexus config check[/bold]")

    problems: list[tuple[str, str, str, str | None]] = []
    # (level, area, message, remedy)

    try:
        # Always rebuild so the check reflects the live env state, not a
        # cache from an earlier CLI invocation in the same process.
        cfg = load_config(reload=True)
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]FAIL[/red] could not load config: {exc}")
        raise typer.Exit(1) from exc

    # Env vars referenced by enabled cloud backends.
    for name in (
        "openai", "anthropic", "groq", "together", "fireworks",
        "deepseek", "gemini", "openrouter", "mistral", "cohere",
    ):
        bc = getattr(cfg.backends, name, None)
        if bc is None or not bc.enabled or not bc.api_key_env:
            continue
        if not os.environ.get(bc.api_key_env):
            problems.append((
                "warn",
                f"backends.{name}",
                f"enabled but ${bc.api_key_env} is not set in the environment",
                f"add {bc.api_key_env}=... to ~/.nexus/.env or export it",
            ))

    # Data + log dir writable.
    data_dir = Path(cfg.server.data_dir)
    try:
        data_dir.mkdir(parents=True, exist_ok=True)
        probe = data_dir / ".probe"
        probe.write_bytes(b"")
        probe.unlink()
    except OSError as exc:
        problems.append((
            "fail",
            "server.data_dir",
            f"{data_dir} not writable: {exc}",
            f"check ownership of {data_dir.parent}",
        ))

    # Vector store: lancedb selected but not importable.
    vs_backend = getattr(cfg, "vectorstore", None)
    if vs_backend is not None and getattr(vs_backend, "backend", "memory") == "lancedb":
        try:
            import lancedb  # noqa: F401
        except ImportError:
            problems.append((
                "warn",
                "vectorstore.backend",
                "set to 'lancedb' but the module isn't installed",
                'run `pip install "nexus-mcp[vectors]"`',
            ))

    if not problems:
        console.print("[green]OK[/green]  no problems found")
        return

    table = Table(show_header=True, header_style="bold")
    table.add_column("Level", width=6)
    table.add_column("Area")
    table.add_column("Detail")
    for level, area, message, remedy in problems:
        style = _STATUS_STYLE.get(level, level.upper())
        detail = message
        if remedy:
            detail += f"\n[dim]{remedy}[/dim]"
        table.add_row(style, area, detail)
    console.print(table)

    has_fail = any(level == "fail" for level, *_ in problems)
    has_warn = any(level == "warn" for level, *_ in problems)
    if has_fail or (strict and has_warn):
        raise typer.Exit(1)


@app.command()
def backup(
    output: Optional[Path] = typer.Argument(
        None,
        help="Output path (default: <data_dir>/backups/nexus-<schema>-<ts>.db)",
    ),
) -> None:
    """Atomic SQLite backup via ``VACUUM INTO`` — safe while server is running."""
    from datetime import datetime, timezone
    from nexus.observability.traces_db import _CURRENT_SCHEMA_VERSION

    cfg = load_config()
    db_path = Path(cfg.server.data_dir) / "nexus.db"
    if not db_path.exists():
        console.print(f"[red]FAIL[/red] no DB at {db_path}")
        raise typer.Exit(1)

    if output is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        out_dir = Path(cfg.server.data_dir) / "backups"
        out_dir.mkdir(parents=True, exist_ok=True)
        output = out_dir / f"nexus-v{_CURRENT_SCHEMA_VERSION}-{stamp}.db"
    else:
        output = Path(output).expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)

    if output.exists():
        console.print(
            f"[red]FAIL[/red] refusing to overwrite existing {output}"
        )
        raise typer.Exit(1)

    try:
        conn = sqlite3.connect(str(db_path))
        try:
            # VACUUM INTO writes a clean copy in one atomic operation — safe
            # to run against a live WAL DB that may have concurrent readers.
            conn.execute(f"VACUUM INTO '{str(output).replace(chr(39), chr(39) * 2)}'")
        finally:
            conn.close()
    except sqlite3.Error as exc:
        console.print(f"[red]FAIL[/red] backup error: {exc}")
        raise typer.Exit(1) from exc

    size = _human_size(output.stat().st_size)
    console.print(
        f"[green]✓[/green] Backed up [cyan]{db_path}[/cyan] → "
        f"[cyan]{output}[/cyan]  ({size})"
    )


@app.command()
def restore(
    source: Path = typer.Argument(..., help="Path to a backup file to restore from."),
    force: bool = typer.Option(
        False,
        "--force",
        help="Skip the schema-version compatibility check.  Use with care.",
    ),
) -> None:
    """Restore ``nexus.db`` from a backup file.

    The current DB is moved aside with a ``.pre-restore-<ts>`` suffix before
    the backup is copied in — the restore is undo-able as long as you keep
    that file.
    """
    from datetime import datetime, timezone
    from nexus.observability.traces_db import _CURRENT_SCHEMA_VERSION

    src = Path(source).expanduser()
    if not src.exists():
        console.print(f"[red]FAIL[/red] backup not found at {src}")
        raise typer.Exit(1)

    cfg = load_config()
    ensure_data_dirs(cfg)
    dst = Path(cfg.server.data_dir) / "nexus.db"

    # ---- Schema-version guard ----
    try:
        conn = sqlite3.connect(str(src))
        try:
            row = conn.execute(
                "SELECT value FROM _meta WHERE key = 'schema_version'"
            ).fetchone()
            src_version = row[0] if row else "?"
        finally:
            conn.close()
    except sqlite3.Error as exc:
        console.print(f"[red]FAIL[/red] cannot open backup: {exc}")
        raise typer.Exit(1) from exc

    if src_version != _CURRENT_SCHEMA_VERSION and not force:
        console.print(
            f"[red]FAIL[/red] backup is schema v{src_version}, "
            f"code expects v{_CURRENT_SCHEMA_VERSION}.\n"
            f"[dim]pass --force to restore anyway — migrations will apply "
            f"on next `nexus serve`.[/dim]"
        )
        raise typer.Exit(1)

    # ---- Move existing DB aside + copy backup in ----
    if dst.exists():
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        moved = dst.with_suffix(f".pre-restore-{stamp}.db")
        try:
            shutil.move(str(dst), str(moved))
        except OSError as exc:
            console.print(f"[red]FAIL[/red] cannot move existing DB: {exc}")
            raise typer.Exit(1) from exc
        console.print(
            f"  [dim]•[/dim] existing DB moved to [cyan]{moved}[/cyan]"
        )

    try:
        shutil.copy2(str(src), str(dst))
    except OSError as exc:
        console.print(f"[red]FAIL[/red] copy failed: {exc}")
        raise typer.Exit(1) from exc

    console.print(
        f"[green]✓[/green] Restored [cyan]{src}[/cyan] → [cyan]{dst}[/cyan] "
        f"(schema v{src_version})"
    )


@tools_app.command("list")
def tools_list(
    category: Optional[str] = typer.Option(
        None,
        "--category",
        "-c",
        help="Filter by category prefix (e.g. 'rag', 'sql', 'firewall').",
    ),
    json_out: bool = typer.Option(
        False,
        "--json",
        help="Emit JSON on stdout instead of the table.",
    ),
) -> None:
    """List every registered MCP tool with its docstring first line."""
    # Build a fresh NexusApp — its ``__init__`` registers every tool without
    # touching backends / DB.  We never call ``startup()``, so this is cheap.
    cfg = load_config()
    from nexus.server import NexusApp

    nexus_app = NexusApp(cfg)
    try:
        tm = nexus_app.mcp._tool_manager  # noqa: SLF001
        raw = tm._tools  # noqa: SLF001
    except AttributeError as exc:
        console.print(f"[red]FAIL[/red] tool manager not exposed: {exc}")
        raise typer.Exit(1) from exc

    tools: list[dict[str, str]] = []
    for name in sorted(raw):
        obj = raw[name]
        # FastMCP wraps tools; ``.fn`` or ``.callable`` may hold the handler.
        handler = (
            getattr(obj, "fn", None)
            or getattr(obj, "callable", None)
            or getattr(obj, "func", None)
        )
        doc = ((handler.__doc__ or "").strip() if handler else "").splitlines()
        summary = doc[0].strip() if doc else ""
        tools.append({"name": name, "summary": summary})

    if category:
        tools = [t for t in tools if t["name"].startswith(category)]

    if json_out:
        print(json.dumps({"count": len(tools), "tools": tools}, indent=2))
        return

    if not tools:
        console.print("[yellow]No tools matched.[/yellow]")
        return

    # Group by prefix (segment before first underscore) so the table reads
    # top-to-bottom like a category index.
    def _prefix(name: str) -> str:
        return name.split("_", 1)[0] if "_" in name else name

    grouped: dict[str, list[dict[str, str]]] = {}
    for t in tools:
        grouped.setdefault(_prefix(t["name"]), []).append(t)

    console.print(
        f"[bold]nexus tools[/bold] — {len(tools)} registered "
        f"({len(grouped)} categories)"
    )
    for prefix in sorted(grouped):
        table = Table(
            title=prefix,
            show_header=True,
            header_style="bold",
            title_justify="left",
        )
        table.add_column("Name")
        table.add_column("Summary")
        for t in grouped[prefix]:
            table.add_row(t["name"], t["summary"][:120])
        console.print(table)
        console.print()


@docs_app.command("generate")
def docs_generate(
    output: Path = typer.Option(
        Path("docs"),
        "--output",
        "-o",
        help="Directory to write the docs tree into (default: ./docs).",
    ),
    source_root: Optional[Path] = typer.Option(
        None,
        "--source-root",
        help="Root of the nexus source tree for event scanning "
             "(default: auto-detect from the installed package).",
    ),
) -> None:
    """Generate the MCP tool reference, config reference, and event catalog.

    Writes ``<output>/README.md`` as the index, ``<output>/tools/`` with one
    page per tool prefix, ``<output>/config.md``, and ``<output>/events.md``.
    Re-run any time tools / config / log events change.
    """
    cfg = load_config()
    from nexus import docs as docs_mod
    from nexus.server import NexusApp

    # ``NexusApp.__init__`` registers every tool — no ``startup()`` needed,
    # so this is fast and doesn't touch the DB or backends.
    nexus_app = NexusApp(cfg)

    # Resolve source root from the installed nexus package if the user
    # didn't override it — that way ``pip install`` users can still
    # generate docs for their installed version.
    if source_root is None:
        import nexus as _nexus_pkg

        source_root = Path(_nexus_pkg.__file__).parent

    console.print(
        f"[bold]nexus docs generate[/bold] → [cyan]{output}[/cyan] "
        f"(source: [dim]{source_root}[/dim])"
    )
    written = docs_mod.write_docs_tree(
        output_dir=output,
        nexus_app=nexus_app,
        source_root=source_root,
    )
    total_bytes = sum(written.values())
    table = Table(show_header=True, header_style="bold")
    table.add_column("File")
    table.add_column("Bytes", justify="right")
    for rel in sorted(written):
        table.add_row(rel, f"{written[rel]:,}")
    console.print(table)
    console.print(
        f"[green]✓[/green] Wrote {len(written)} files, "
        f"{total_bytes:,} bytes total, under [cyan]{output}[/cyan]."
    )


@app.command()
def voice(
    seconds: float = typer.Option(
        6.0,
        "--seconds",
        "-s",
        min=0.5,
        max=300.0,
        help="How long to record.  Ctrl+C stops earlier and still transcribes.",
    ),
    model: str = typer.Option(
        "base",
        "--model",
        "-m",
        help="Whisper model — tiny / base / small / medium / large-v3 / distil-large-v3",
    ),
    samplerate: int = typer.Option(
        16000,
        "--samplerate",
        help="Sample rate in Hz.  Whisper is trained at 16 kHz.",
    ),
    language: Optional[str] = typer.Option(
        None,
        "--language",
        "-l",
        help="Force an ISO-639-1 code (en, es, hi…); omit for auto-detect.",
    ),
    quiet: bool = typer.Option(
        False,
        "--quiet",
        "-q",
        help="Suppress the countdown + status lines; only prints the transcript.",
    ),
) -> None:
    """Push-to-talk: record from the default microphone, transcribe locally.

    Requires the ``[personal]`` extras
    (``pip install "nexus-mcp[personal]"``).  Prints the transcript to
    stdout so you can pipe it into anything:

    \b
        nexus voice -s 8 | wl-copy      # Linux — copy to clipboard
        nexus voice -s 8 | pbcopy       # macOS
        nexus voice -s 8 | Set-Clipboard  # Windows PowerShell
    """
    try:
        import numpy as np
        import sounddevice as sd
    except ImportError as exc:
        console.print(
            "[red]FAIL[/red] microphone capture needs the [personal] extras "
            '([cyan]pip install "nexus-mcp[personal]"[/cyan])'
        )
        raise typer.Exit(1) from exc

    if not quiet:
        console.print(
            f"[dim]Recording {seconds:.1f}s from default mic "
            f"(model={model}, {samplerate} Hz)…[/dim]"
        )

    # sounddevice returns float32 in [-1, 1].  Whisper wants 16-bit PCM,
    # so we convert on the way out.
    try:
        recording = sd.rec(
            int(seconds * samplerate),
            samplerate=samplerate,
            channels=1,
            dtype="float32",
        )
        sd.wait()
    except KeyboardInterrupt:
        sd.stop()
        recording = None
        if not quiet:
            console.print("[yellow]stopped early — transcribing what we have[/yellow]")
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]FAIL[/red] recording error: {exc}")
        raise typer.Exit(1) from exc

    if recording is None or len(recording) == 0:
        console.print("[red]FAIL[/red] no audio captured")
        raise typer.Exit(1)

    # float32 → int16 PCM → WAV bytes.
    pcm16 = (np.clip(recording, -1.0, 1.0) * 32767).astype(np.int16)
    wav_bytes = _wav_bytes(pcm16.tobytes(), samplerate=samplerate)

    if not quiet:
        console.print("[dim]Transcribing…[/dim]")

    import asyncio

    from nexus.multimodal.audio_local import default_local_engine

    async def _run() -> str:
        engine = default_local_engine()
        result = await engine.transcribe(
            wav_bytes,
            model=model,
            language=language,
            source_label="mic",
        )
        return result.text

    try:
        text = asyncio.run(_run())
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]FAIL[/red] transcription error: {exc}")
        raise typer.Exit(1) from exc

    # The transcript goes to STDOUT so pipes work; status lines were on stderr.
    print(text)


def _wav_bytes(pcm_data: bytes, *, samplerate: int) -> bytes:
    """Wrap raw 16-bit-mono PCM in a WAV header.  Avoids a tempfile."""
    import io
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(samplerate)
        wf.writeframes(pcm_data)
    return buf.getvalue()


# Allow ``python -m nexus.cli`` in addition to the installed ``nexus`` script.
if __name__ == "__main__":
    app()
