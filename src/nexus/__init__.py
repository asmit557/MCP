"""Nexus — the intelligent local LLM router MCP.

Public API surface is intentionally minimal here.  Consumers should import from
sub-packages directly (``nexus.config``, ``nexus.backends``, ``nexus.router``,
``nexus.observability``) — this keeps the top-level namespace uncluttered and
makes deprecation surface easier to manage.
"""

from __future__ import annotations

__version__ = "1.0.0"
__all__ = ["__version__"]
