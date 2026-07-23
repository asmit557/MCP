"""Documentation generators (M6).

Three docs are produced from live introspection of the codebase — no
static duplication:

* :func:`generate_tool_docs` — walks the FastMCP tool manager to emit
  one markdown page per tool prefix, listing every tool with its
  docstring + parameter table.  Used by ``nexus docs generate``.
* :func:`generate_config_docs` — walks the pydantic config models to
  emit a field-by-field reference including type, default, description.
* :func:`generate_event_catalog` — greps ``_log.<level>("event.name")``
  call sites across the source tree and lists every unique event name
  grouped by subsystem.
* :func:`write_docs_tree` — top-level driver that writes everything
  under ``<output>/`` with an index README.md.

Everything here is pure markdown emission — no external doc tools, no
sphinx dep.  Callers ship the produced tree wherever docs live
(GitHub, mkdocs, static site, etc.).
"""

from __future__ import annotations

import inspect
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable

from nexus import __version__

if TYPE_CHECKING:
    from nexus.server import NexusApp


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ToolDoc:
    name: str
    prefix: str
    summary: str
    description: str
    parameters: dict[str, Any]
    signature: str
    is_async: bool


@dataclass(frozen=True, slots=True)
class ConfigFieldDoc:
    path: str
    """Dotted path from the root, e.g. ``server.data_dir``."""
    type_hint: str
    default: str
    description: str


@dataclass(frozen=True, slots=True)
class EventDoc:
    subsystem: str
    name: str
    level: str
    occurrences: int
    example_file: str
    example_line: int


# ---------------------------------------------------------------------------
# Tool docs
# ---------------------------------------------------------------------------


def collect_tool_docs(nexus_app: "NexusApp") -> list[ToolDoc]:
    """Introspect the FastMCP tool manager and return a normalised list."""
    tm = nexus_app.mcp._tool_manager  # noqa: SLF001
    raw = tm._tools  # noqa: SLF001
    docs: list[ToolDoc] = []
    for name in sorted(raw):
        tool = raw[name]
        handler = getattr(tool, "fn", None) or getattr(tool, "callable", None)
        raw_doc = (getattr(tool, "description", None) or "").strip() or (
            (handler.__doc__ or "").strip() if handler else ""
        )
        summary_line = raw_doc.splitlines()[0].strip() if raw_doc else ""
        params = getattr(tool, "parameters", None) or {}
        if not isinstance(params, dict):
            params = {}
        prefix = name.split("_", 1)[0] if "_" in name else name
        try:
            sig = str(inspect.signature(handler)) if handler else "()"
        except (TypeError, ValueError):
            sig = "()"
        docs.append(
            ToolDoc(
                name=name,
                prefix=prefix,
                summary=summary_line,
                description=raw_doc,
                parameters=params,
                signature=sig,
                is_async=bool(getattr(tool, "is_async", True)),
            )
        )
    return docs


def _render_param_table(schema: dict[str, Any]) -> str:
    """Render a JSON-schema-shaped params dict as a markdown table."""
    props = schema.get("properties") or {}
    required = set(schema.get("required") or ())
    if not props:
        return "_No parameters._\n"
    lines = [
        "| Name | Type | Required | Default | Description |",
        "|------|------|----------|---------|-------------|",
    ]
    for name, spec in props.items():
        type_str = _param_type(spec)
        req = "yes" if name in required else "no"
        default = spec.get("default")
        default_str = _fmt_default(default) if default is not None else ""
        desc = (spec.get("description") or "").replace("\n", " ").replace("|", "\\|")
        lines.append(
            f"| `{name}` | {type_str} | {req} | {default_str} | {desc} |"
        )
    return "\n".join(lines) + "\n"


def _param_type(spec: dict[str, Any]) -> str:
    if "anyOf" in spec:
        parts = [_param_type(x) for x in spec["anyOf"]]
        return " \\| ".join(parts)
    t = spec.get("type")
    if t == "array":
        item = spec.get("items", {})
        return f"array[{_param_type(item) or 'any'}]"
    if isinstance(t, list):
        return " \\| ".join(str(x) for x in t)
    if t:
        return str(t)
    if "$ref" in spec:
        return spec["$ref"].split("/")[-1]
    return "any"


def _fmt_default(value: Any) -> str:
    if isinstance(value, str):
        return f"`{value!r}`"
    if isinstance(value, bool):
        return f"`{str(value).lower()}`"
    if value is None:
        return "`null`"
    return f"`{value}`"


def generate_tool_docs(
    nexus_app: "NexusApp",
) -> dict[str, str]:
    """Return ``{filename: markdown}`` for every tool prefix + an index.

    * ``tools/README.md`` — index with counts + links.
    * ``tools/<prefix>.md`` — one page per tool prefix (system, rag, etc).
    """
    tools = collect_tool_docs(nexus_app)
    grouped: dict[str, list[ToolDoc]] = defaultdict(list)
    for t in tools:
        grouped[t.prefix].append(t)

    out: dict[str, str] = {}

    # Index page.
    index_lines = [
        "# MCP Tool Reference",
        "",
        f"_Generated from Nexus v{__version__} — {len(tools)} tools "
        f"across {len(grouped)} categories._",
        "",
        "| Category | Tools |",
        "|----------|-------|",
    ]
    for prefix in sorted(grouped):
        index_lines.append(
            f"| [`{prefix}`](./{prefix}.md) | {len(grouped[prefix])} |"
        )
    index_lines.append("")
    out["tools/README.md"] = "\n".join(index_lines) + "\n"

    # Per-prefix pages.
    for prefix, prefix_tools in grouped.items():
        page = _render_tool_page(prefix, prefix_tools)
        out[f"tools/{prefix}.md"] = page
    return out


def _render_tool_page(prefix: str, tools: list[ToolDoc]) -> str:
    lines = [
        f"# `{prefix}` tools",
        "",
        f"_{len(tools)} tools in this category._",
        "",
        "**Contents**",
        "",
    ]
    for t in tools:
        anchor = t.name.lower().replace("_", "-")
        lines.append(f"- [`{t.name}`](#{anchor}) — {t.summary}")
    lines.append("")
    for t in tools:
        lines.append(f"## `{t.name}`")
        lines.append("")
        lines.append(f"**Signature:** `{t.name}{t.signature}`")
        lines.append("")
        if t.description:
            lines.append(t.description)
            lines.append("")
        lines.append("**Parameters**")
        lines.append("")
        lines.append(_render_param_table(t.parameters))
        lines.append("---")
        lines.append("")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Config docs
# ---------------------------------------------------------------------------


def collect_config_docs() -> list[ConfigFieldDoc]:
    """Walk pydantic models under :class:`NexusConfig` and return every leaf field."""
    from nexus.config.schema import NexusConfig

    return list(_walk_pydantic_model(NexusConfig, prefix=""))


def _walk_pydantic_model(cls: type, *, prefix: str) -> Iterable[ConfigFieldDoc]:
    fields = getattr(cls, "model_fields", None)
    if not fields:
        return
    for name, field in fields.items():
        dotted = f"{prefix}.{name}" if prefix else name
        annotation = field.annotation
        annotation_str = _stringify_annotation(annotation)
        # Recurse into nested BaseModel subclasses.
        if _is_pydantic_model(annotation):
            yield from _walk_pydantic_model(annotation, prefix=dotted)
            continue
        default = _pydantic_default(field)
        description = (field.description or "").replace("\n", " ").strip()
        yield ConfigFieldDoc(
            path=dotted,
            type_hint=annotation_str,
            default=default,
            description=description,
        )


def _stringify_annotation(annotation: Any) -> str:
    if annotation is None:
        return "None"
    if hasattr(annotation, "__name__"):
        return annotation.__name__
    return re.sub(r"\btyping\.", "", str(annotation))


def _is_pydantic_model(annotation: Any) -> bool:
    from pydantic import BaseModel

    try:
        return (
            isinstance(annotation, type)
            and issubclass(annotation, BaseModel)
        )
    except TypeError:
        return False


def _pydantic_default(field: Any) -> str:
    from pydantic_core import PydanticUndefined

    default = field.default
    if default is PydanticUndefined or default is Ellipsis:
        factory = field.default_factory
        if factory is not None:
            try:
                default = factory()
            except Exception:  # noqa: BLE001
                return f"(factory: {getattr(factory, '__name__', 'callable')})"
        else:
            return "(required)"
    return _short_repr(default)


def _short_repr(value: Any) -> str:
    text = repr(value)
    return text if len(text) <= 80 else text[:77] + "..."


def generate_config_docs() -> dict[str, str]:
    fields = collect_config_docs()
    lines = [
        "# Configuration reference",
        "",
        f"_Generated from Nexus v{__version__} — {len(fields)} fields._",
        "",
        "Every field is settable via YAML (``~/.nexus/config/nexus.yaml``) or "
        "an environment variable using the ``NEXUS_`` prefix + double "
        "underscore for nesting (``server.data_dir`` → "
        "``NEXUS_SERVER__DATA_DIR``).",
        "",
        "| Path | Type | Default | Description |",
        "|------|------|---------|-------------|",
    ]
    for f in fields:
        desc = f.description.replace("|", "\\|")
        default = f.default.replace("|", "\\|")
        type_hint = f.type_hint.replace("|", "\\|")
        lines.append(f"| `{f.path}` | `{type_hint}` | `{default}` | {desc} |")
    lines.append("")
    return {"config.md": "\n".join(lines) + "\n"}


# ---------------------------------------------------------------------------
# Event catalog
# ---------------------------------------------------------------------------


_LOG_CALL_RE = re.compile(
    r'(?:_log|logger|log)\.(debug|info|warning|error|critical)\s*\(\s*"([^"]+)"',
    re.DOTALL,
)


def collect_event_catalog(
    source_root: str | Path,
) -> list[EventDoc]:
    """Scan ``source_root`` for ``_log.<level>("event.name", ...)`` calls.

    Matches multi-line log calls too — the DOTALL flag on
    :data:`_LOG_CALL_RE` lets ``\\s*`` span newlines.
    """
    root = Path(source_root)
    hits: dict[str, dict[str, Any]] = {}
    for path in root.rglob("*.py"):
        if any(part in {"__pycache__", ".venv", "site-packages"} for part in path.parts):
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for match in _LOG_CALL_RE.finditer(text):
            level, name = match.group(1), match.group(2)
            # 1-based line number of the ``_log.<level>`` opening, computed
            # from the offset into the whole file.
            line_no = text.count("\n", 0, match.start()) + 1
            info = hits.setdefault(
                name,
                {"level": level, "count": 0, "file": str(path), "line": line_no},
            )
            info["count"] += 1
    out: list[EventDoc] = []
    for name, info in hits.items():
        subsystem = name.split(".", 1)[0] if "." in name else name
        out.append(
            EventDoc(
                subsystem=subsystem,
                name=name,
                level=info["level"],
                occurrences=info["count"],
                example_file=info["file"],
                example_line=info["line"],
            )
        )
    out.sort(key=lambda e: (e.subsystem, e.name))
    return out


def generate_event_catalog(source_root: str | Path) -> dict[str, str]:
    events = collect_event_catalog(source_root)
    grouped: dict[str, list[EventDoc]] = defaultdict(list)
    for e in events:
        grouped[e.subsystem].append(e)
    lines = [
        "# Structured log event catalog",
        "",
        f"_Generated from Nexus v{__version__} — {len(events)} unique events "
        f"across {len(grouped)} subsystems._",
        "",
        "Every event name follows the ``<subsystem>.<action>[.<qualifier>]`` "
        "convention.  See "
        "[`nexus.observability.conventions`](../src/nexus/observability/conventions.py) "
        "for the linter that enforces this.",
        "",
    ]
    for subsystem in sorted(grouped):
        lines.append(f"## `{subsystem}`")
        lines.append("")
        lines.append("| Event | Level | Occurrences | Example location |")
        lines.append("|-------|-------|-------------|------------------|")
        for e in grouped[subsystem]:
            example = f"{Path(e.example_file).as_posix()}:{e.example_line}"
            lines.append(
                f"| `{e.name}` | {e.level} | {e.occurrences} | "
                f"[`{Path(e.example_file).name}:{e.example_line}`]"
                f"(../{example.split('/', 1)[-1] if '/src/' in example else example}) |"
            )
        lines.append("")
    return {"events.md": "\n".join(lines) + "\n"}


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def write_docs_tree(
    output_dir: str | Path,
    *,
    nexus_app: "NexusApp",
    source_root: str | Path,
) -> dict[str, int]:
    """Emit the full docs tree.  Returns ``{filename: bytes_written}``."""
    out_root = Path(output_dir).expanduser()
    out_root.mkdir(parents=True, exist_ok=True)

    written: dict[str, int] = {}

    def _dump(payload: dict[str, str]) -> None:
        for rel, content in payload.items():
            path = out_root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            written[rel] = len(content.encode("utf-8"))

    _dump(generate_tool_docs(nexus_app))
    _dump(generate_config_docs())
    _dump(generate_event_catalog(source_root))

    # Top-level index.
    tools_page = written.get("tools/README.md")
    index = [
        f"# Nexus — v{__version__} docs",
        "",
        "Auto-generated from live introspection of the code.  Re-run "
        "``nexus docs generate --output <dir>`` after any change to tools, "
        "config, or log events.",
        "",
        "- [MCP tool reference](./tools/README.md)"
        + (f" — {sum(1 for k in written if k.startswith('tools/') and k.endswith('.md') and k != 'tools/README.md')} pages" if tools_page else ""),
        "- [Configuration reference](./config.md)",
        "- [Structured log event catalog](./events.md)",
        "",
    ]
    (out_root / "README.md").write_text("\n".join(index) + "\n", encoding="utf-8")
    written["README.md"] = len("\n".join(index))
    return written
