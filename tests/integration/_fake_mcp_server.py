"""Tiny stdio MCP server used by bridge integration tests.

Run as: ``python -m tests.integration._fake_mcp_server``.

Exposes two tools:

* ``echo(text: str)`` — returns ``{"echoed": text}``.
* ``add(a: int, b: int)`` — returns ``{"sum": a + b}``.

Kept intentionally minimal so we're only testing the bridge plumbing,
not any specific upstream server implementation.
"""

from __future__ import annotations

import anyio
from mcp.server.fastmcp import FastMCP


def _build() -> FastMCP:
    server = FastMCP("fake-upstream")

    @server.tool()
    async def echo(text: str) -> dict[str, str]:
        """Echo the text back to the caller."""
        return {"echoed": text}

    @server.tool()
    async def add(a: int, b: int) -> dict[str, int]:
        """Return the sum of two integers."""
        return {"sum": a + b}

    return server


def main() -> None:
    server = _build()
    anyio.run(server.run_stdio_async)


if __name__ == "__main__":
    main()
