"""External MCP-server bridges — proxy upstream tools through Nexus.

Public API::

    from nexus.bridges import BridgeManager, BridgeError, BridgeStatus

Each configured upstream is spawned as a stdio subprocess; its tools
are exposed on the local FastMCP as ``bridge_<name>_<tool>`` so Claude
sees one unified surface.
"""

from __future__ import annotations

from nexus.bridges.manager import BridgeError, BridgeManager, BridgeStatus

__all__ = [
    "BridgeError",
    "BridgeManager",
    "BridgeStatus",
]
