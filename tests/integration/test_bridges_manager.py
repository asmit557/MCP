"""Integration tests for :class:`BridgeManager`.

Spawns the in-process ``_fake_mcp_server`` module as an upstream stdio
subprocess, verifies handshake + tool enumeration + proxy dispatch.
Skipped on platforms where the MCP client can't spawn subprocesses
via anyio (which shouldn't happen in practice, but the guard keeps CI
predictable).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

from mcp.server.fastmcp import FastMCP

from nexus.bridges import BridgeManager
from nexus.config.schema import BridgeServerConfig
from nexus.observability import set_traces_db


_REPO_ROOT = Path(__file__).resolve().parents[2]


def _upstream_cfg(name: str = "fake") -> BridgeServerConfig:
    """Config that spawns the local fake MCP server as a subprocess."""
    return BridgeServerConfig(
        name=name,
        command=sys.executable,
        args=["-m", "tests.integration._fake_mcp_server"],
        env={},
    )


@pytest.fixture
def local_mcp() -> FastMCP:
    """A fresh Nexus-side FastMCP the manager can register tools onto."""
    return FastMCP("nexus-under-test")


@pytest.fixture(autouse=True)
def _wire_traces_db(traces_db: Any) -> Any:
    """The proxy dispatch enters ``trace(...)``, which needs the module-level DB.

    In production ``NexusApp.startup`` calls ``set_traces_db``.  We mirror
    that here so the bridge tests exercise the real dispatch path.
    """
    set_traces_db(traces_db)
    yield
    set_traces_db(None)


class TestStartupAndTools:
    async def test_starts_and_registers_proxies(
        self, local_mcp: FastMCP
    ) -> None:
        mgr = BridgeManager(local_mcp, [_upstream_cfg()])
        try:
            await mgr.startup()
            statuses = mgr.list_status()
            assert len(statuses) == 1
            status = statuses[0]
            assert status.connected is True
            assert set(status.tools) == {"echo", "add"}
            # Proxy tools should be registered on the local FastMCP.
            local_tools = set(local_mcp._tool_manager._tools)  # noqa: SLF001
            assert "bridge_fake_echo" in local_tools
            assert "bridge_fake_add" in local_tools
        finally:
            await mgr.shutdown()

    async def test_multiple_upstreams_each_prefixed(
        self, local_mcp: FastMCP
    ) -> None:
        cfgs = [_upstream_cfg("first"), _upstream_cfg("second")]
        mgr = BridgeManager(local_mcp, cfgs)
        try:
            await mgr.startup()
            local_tools = set(local_mcp._tool_manager._tools)  # noqa: SLF001
            assert {"bridge_first_echo", "bridge_second_echo"}.issubset(local_tools)
        finally:
            await mgr.shutdown()


class TestProxyDispatch:
    async def test_proxy_forwards_and_returns_upstream_result(
        self, local_mcp: FastMCP
    ) -> None:
        mgr = BridgeManager(local_mcp, [_upstream_cfg()])
        try:
            await mgr.startup()
            # Reach the proxy through FastMCP the same way Claude would.
            tool_mgr = local_mcp._tool_manager  # noqa: SLF001
            tool = tool_mgr._tools["bridge_fake_add"]  # noqa: SLF001
            result = await tool.run({"a": 3, "b": 4})
            # ``result`` shape depends on the SDK — but the payload should
            # somewhere carry the sum.
            payload = str(result)
            assert "7" in payload
        finally:
            await mgr.shutdown()


class TestLifecycle:
    async def test_disable_removes_bridge(
        self, local_mcp: FastMCP
    ) -> None:
        mgr = BridgeManager(local_mcp, [_upstream_cfg()])
        try:
            await mgr.startup()
            assert len(mgr.list_status()) == 1
            removed = await mgr.disable("fake")
            assert removed is True
            assert mgr.list_status() == []
        finally:
            await mgr.shutdown()

    async def test_disable_unknown_returns_false(
        self, local_mcp: FastMCP
    ) -> None:
        mgr = BridgeManager(local_mcp, [])
        removed = await mgr.disable("ghost")
        assert removed is False

    async def test_reload_no_op_when_config_unchanged(
        self, local_mcp: FastMCP
    ) -> None:
        cfg = _upstream_cfg()
        mgr = BridgeManager(local_mcp, [cfg])
        try:
            await mgr.startup()
            report = await mgr.reload()
            assert report["added"] == []
            assert report["removed"] == []
        finally:
            await mgr.shutdown()


class TestErrorHandling:
    async def test_bogus_command_logs_and_skips(
        self, local_mcp: FastMCP
    ) -> None:
        # A command that doesn't exist should NOT raise from startup —
        # the manager logs and moves on.
        bad_cfg = BridgeServerConfig(
            name="broken",
            command="this-command-does-not-exist-anywhere",
            args=[],
            env={},
        )
        mgr = BridgeManager(local_mcp, [bad_cfg])
        try:
            await mgr.startup()
            # Nothing registered.
            assert mgr.list_status() == []
        finally:
            await mgr.shutdown()
