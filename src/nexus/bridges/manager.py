"""Bridge manager — spawn upstream MCP servers, proxy their tools locally.

For every entry in ``config.bridges.upstream_servers``, we spawn a
stdio subprocess and drive it with the official MCP client:

* ``ClientSession.initialize()`` → handshake
* ``list_tools()`` → enumerate the tools the upstream advertises
* For each upstream tool ``T``, register a Nexus tool named
  ``bridge_<name>_<T>`` that proxies ``call_tool`` back to the upstream

The whole subprocess lifecycle is owned by an ``asyncio.TaskGroup``
inside the manager so both the stdio streams and the session stay
alive for the process lifetime.  On :meth:`shutdown`, each task-group
is cancelled cleanly and its subprocess is joined.

Design notes
------------

* **Firewall check on every call.**  When a firewall service is
  available, every proxied invocation runs the tool name + arguments
  past ``check_url`` / ``check_arbitrary`` first.  A denial short-
  circuits with ``{"error": "blocked by firewall"}``.
* **Best-effort.**  A single upstream that fails to launch or handshake
  is logged and skipped — the rest still start.  The manager doesn't
  raise from :meth:`startup`.
* **Reload without restart.**  :meth:`reload` re-reads config, tears
  down obsolete bridges, spins up any new ones.  Existing MCP tools
  stay live for bridges that didn't change.
"""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import structlog

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from nexus.config.schema import BridgeServerConfig

_log = structlog.get_logger(__name__)


class BridgeError(Exception):
    """Raised for validation failures surfaced to MCP tool callers."""


@dataclass
class BridgeStatus:
    """One row for ``bridge_list`` — kept small on purpose."""

    name: str
    command: str
    args: list[str]
    connected: bool
    tool_count: int
    tools: list[str] = field(default_factory=list)
    error: str | None = None


@dataclass
class _RunningBridge:
    """Live handles for one spawned upstream."""

    name: str
    command: str
    args: list[str]
    session: Any                # mcp.ClientSession
    tools: list[str]
    task: asyncio.Task[None]
    stop_event: asyncio.Event
    error: str | None = None


class BridgeManager:
    """Spawns + proxies upstream MCP servers.

    The manager keeps one :class:`_RunningBridge` per configured
    upstream.  Each bridge runs a long-lived asyncio task that owns
    its subprocess + client session and blocks on ``stop_event`` until
    shutdown.
    """

    def __init__(
        self,
        mcp: "FastMCP",
        upstreams: list["BridgeServerConfig"],
        *,
        firewall: Any = None,
    ) -> None:
        self._mcp = mcp
        self._upstreams = upstreams
        self._firewall = firewall
        self._bridges: dict[str, _RunningBridge] = {}

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def startup(self) -> None:
        """Spawn every configured upstream.  Failures log + skip."""
        for cfg in self._upstreams:
            try:
                await self._start_one(cfg)
            except Exception as exc:  # noqa: BLE001
                _log.warning(
                    "bridges.upstream_failed",
                    name=cfg.name,
                    command=cfg.command,
                    error=str(exc)[:200],
                )

    async def shutdown(self) -> None:
        """Signal every bridge to stop and await its task.  Idempotent."""
        for bridge in list(self._bridges.values()):
            bridge.stop_event.set()
        # Await tasks — cancellation is racy on Windows, so give each
        # a short grace window.
        for bridge in list(self._bridges.values()):
            try:
                await asyncio.wait_for(bridge.task, timeout=3.0)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                bridge.task.cancel()
                with contextlib.suppress(Exception):
                    await bridge.task
        self._bridges.clear()

    async def reload(self) -> dict[str, Any]:
        """Reconcile against the current config.  Returns a diff report."""
        by_name = {u.name: u for u in self._upstreams}
        removed: list[str] = []
        added: list[str] = []

        # Stop bridges that disappeared or changed spec.
        for name, bridge in list(self._bridges.items()):
            upstream = by_name.get(name)
            if upstream is None or (
                upstream.command != bridge.command
                or list(upstream.args) != list(bridge.args)
            ):
                bridge.stop_event.set()
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(bridge.task, timeout=3.0)
                self._bridges.pop(name, None)
                removed.append(name)

        for cfg in self._upstreams:
            if cfg.name in self._bridges:
                continue
            try:
                await self._start_one(cfg)
                added.append(cfg.name)
            except Exception as exc:  # noqa: BLE001
                _log.warning(
                    "bridges.reload_upstream_failed",
                    name=cfg.name,
                    error=str(exc)[:200],
                )
        return {"added": added, "removed": removed}

    async def disable(self, name: str) -> bool:
        """Stop and forget one bridge.  Returns ``False`` when unknown."""
        bridge = self._bridges.pop(name, None)
        if bridge is None:
            return False
        bridge.stop_event.set()
        with contextlib.suppress(Exception):
            await asyncio.wait_for(bridge.task, timeout=3.0)
        return True

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    def list_status(self) -> list[BridgeStatus]:
        """Snapshot for ``bridge_list``.  Never blocks."""
        return [
            BridgeStatus(
                name=b.name,
                command=b.command,
                args=list(b.args),
                connected=not b.task.done(),
                tool_count=len(b.tools),
                tools=list(b.tools),
                error=b.error,
            )
            for b in self._bridges.values()
        ]

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    async def _start_one(self, cfg: "BridgeServerConfig") -> None:
        """Launch one upstream and register its tools onto :attr:`_mcp`."""
        ready = asyncio.Event()
        stop_event = asyncio.Event()

        # Container carrying the session out of the runner into this
        # coroutine so we can enumerate tools before returning.
        session_box: dict[str, Any] = {}

        async def _runner() -> None:
            """Long-lived task: spawn subprocess, run session, wait for stop."""
            from mcp import ClientSession
            from mcp.client.stdio import StdioServerParameters, stdio_client

            params = StdioServerParameters(
                command=cfg.command,
                args=list(cfg.args),
                env=dict(cfg.env) if cfg.env else None,
            )
            try:
                async with stdio_client(params) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        session_box["session"] = session
                        ready.set()
                        # Block until shutdown / reload signals us.
                        await stop_event.wait()
            except Exception as exc:  # noqa: BLE001
                session_box["error"] = str(exc)
                ready.set()
                raise

        task = asyncio.create_task(_runner(), name=f"bridge:{cfg.name}")
        # Wait for either handshake success or a failure inside the
        # runner (either way ``ready`` will be set).
        try:
            await asyncio.wait_for(ready.wait(), timeout=15.0)
        except asyncio.TimeoutError as exc:
            stop_event.set()
            task.cancel()
            with contextlib.suppress(Exception):
                await task
            raise BridgeError(
                f"upstream {cfg.name!r} did not complete handshake in 15s"
            ) from exc

        if session_box.get("error"):
            raise BridgeError(
                f"upstream {cfg.name!r} handshake failed: {session_box['error']}"
            )
        session = session_box["session"]

        # Enumerate + register each upstream tool as a Nexus proxy.
        list_result = await session.list_tools()
        upstream_tools = [t.name for t in list_result.tools]
        for t in list_result.tools:
            self._register_proxy(cfg.name, t, session)

        self._bridges[cfg.name] = _RunningBridge(
            name=cfg.name,
            command=cfg.command,
            args=list(cfg.args),
            session=session,
            tools=upstream_tools,
            task=task,
            stop_event=stop_event,
        )
        _log.info(
            "bridges.upstream_ready",
            name=cfg.name,
            tool_count=len(upstream_tools),
        )

    def _register_proxy(
        self,
        bridge_name: str,
        upstream_tool: Any,
        session: Any,
    ) -> None:
        """Register one ``bridge_<name>_<tool>`` MCP tool that forwards to session.

        FastMCP infers each tool's input schema from the Python signature
        of the registered function, so a bare ``**kwargs`` won't do — we
        synthesise a coroutine with concrete parameter names taken from
        the upstream tool's ``inputSchema.properties``.  The synthesised
        function delegates back to :meth:`_dispatch_proxy` which has the
        real logic (firewall gate + upstream call + result marshalling).
        """
        proxy_name = f"bridge_{_slug(bridge_name)}_{_slug(upstream_tool.name)}"
        description = (
            upstream_tool.description
            or f"Proxied {upstream_tool.name!r} from bridge {bridge_name!r}."
        )
        schema = getattr(upstream_tool, "inputSchema", None) or {}
        proxy = _build_proxy_function(
            proxy_name=proxy_name,
            description=description,
            schema=schema,
            dispatcher=lambda kwargs: self._dispatch_proxy(
                bridge_name=bridge_name,
                upstream_tool_name=upstream_tool.name,
                session=session,
                kwargs=kwargs,
                proxy_name=proxy_name,
            ),
        )
        self._mcp.add_tool(proxy, name=proxy_name, description=description)

    async def _dispatch_proxy(
        self,
        *,
        bridge_name: str,
        upstream_tool_name: str,
        session: Any,
        kwargs: dict[str, Any],
        proxy_name: str,
    ) -> dict[str, Any]:
        """Shared body for every proxy — firewall check + upstream call."""
        from nexus.observability import trace

        async with trace(
            proxy_name,
            {"bridge": bridge_name, "upstream_tool": upstream_tool_name},
        ) as tr:
            if self._firewall is not None:
                try:
                    verdict = await self._firewall.check_arbitrary(
                        kind="mcp_bridge",
                        subject=f"{bridge_name}:{upstream_tool_name}",
                        metadata=kwargs,
                    )
                    if verdict is not None and getattr(
                        verdict, "action", None
                    ) == "deny":
                        out: dict[str, Any] = {
                            "error": "blocked by firewall",
                            "rule": getattr(verdict, "matched_rule", None),
                        }
                        tr.output = out
                        return out
                except Exception as exc:  # noqa: BLE001
                    _log.debug(
                        "bridges.firewall_check_failed",
                        error=str(exc)[:200],
                    )
            try:
                result = await session.call_tool(
                    upstream_tool_name, arguments=kwargs
                )
            except Exception as exc:  # noqa: BLE001
                out = {"error": f"upstream call failed: {exc}"[:500]}
                tr.output = out
                return out
            out = _tool_result_to_dict(result)
            tr.output = out
            return out


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _slug(name: str) -> str:
    """Normalise a segment for MCP tool names.  Lower-case, ``[a-z0-9_]``."""
    import re

    cleaned = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    return cleaned or "unnamed"


def _json_schema_annotation(prop_schema: dict[str, Any]) -> Any:
    """Map a JSON-Schema property to a Python annotation string.

    Kept intentionally narrow — MCP tool schemas in practice use
    ``string`` / ``integer`` / ``number`` / ``boolean`` / ``array`` /
    ``object``.  Complex types collapse to :class:`typing.Any`.
    """
    if not isinstance(prop_schema, dict):
        return Any
    t = prop_schema.get("type")
    mapping: dict[str, Any] = {
        "string": str,
        "integer": int,
        "number": float,
        "boolean": bool,
        "array": list,
        "object": dict,
    }
    if isinstance(t, str) and t in mapping:
        return mapping[t]
    if isinstance(t, list):
        # ``["string", "null"]`` shape — treat as optional.
        for candidate in t:
            if candidate in mapping:
                return mapping[candidate]
    return Any


def _build_proxy_function(
    *,
    proxy_name: str,
    description: str,
    schema: dict[str, Any],
    dispatcher: Any,
) -> Any:
    """Synthesise an ``async def`` with parameters matching ``schema``.

    FastMCP builds the tool's ``inputSchema`` from the function's
    ``__signature__`` — we mirror the upstream tool's properties one-
    for-one so Claude sees the same shape end-to-end.
    """
    import inspect
    from typing import Any as _Any

    properties = schema.get("properties") if isinstance(schema, dict) else None
    required = set(schema.get("required") or []) if isinstance(schema, dict) else set()

    params: list[inspect.Parameter] = []
    annotations: dict[str, Any] = {}
    if isinstance(properties, dict) and properties:
        for pname, pspec in properties.items():
            annot = _json_schema_annotation(pspec)
            if pname in required:
                default: Any = inspect.Parameter.empty
            else:
                default = None
                annot = _Any  # optional params: don't over-constrain
            params.append(
                inspect.Parameter(
                    name=pname,
                    kind=inspect.Parameter.KEYWORD_ONLY,
                    default=default,
                    annotation=annot,
                )
            )
            annotations[pname] = annot

    async def _proxy(**kwargs: Any) -> dict[str, Any]:
        return await dispatcher(kwargs)

    _proxy.__name__ = proxy_name
    _proxy.__qualname__ = proxy_name
    _proxy.__doc__ = description
    _proxy.__signature__ = inspect.Signature(  # type: ignore[attr-defined]
        parameters=params,
        return_annotation=dict,
    )
    _proxy.__annotations__ = {**annotations, "return": dict}
    return _proxy


def _tool_result_to_dict(result: Any) -> dict[str, Any]:
    """Turn an mcp ``CallToolResult`` into a JSON-serialisable dict.

    The MCP SDK uses Pydantic models; ``model_dump`` gives us stable
    JSON on both v0.x and v1.x releases.
    """
    try:
        return result.model_dump()
    except AttributeError:
        # Old SDK versions expose ``dict()`` instead of ``model_dump()``.
        try:
            return dict(result)
        except (TypeError, ValueError):
            return {"raw": str(result)}


__all__ = [
    "BridgeError",
    "BridgeManager",
    "BridgeStatus",
]
