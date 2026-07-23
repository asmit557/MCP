"""Sandboxed code executor (F28).

Runs untrusted Python / shell code in a bounded environment: separate
process, temp workdir, wall-clock + output size caps, and — when a Docker
daemon is available — a full container with its own filesystem and no
host network access.

Public surface:

* :class:`CodeExecutor` — the high-level API.  Sessions are named
  workspaces that persist files across ``execute()`` calls, so a
  multi-step agent can write a script, install a package, run it, and
  read the resulting artefact.
* :class:`ExecResult`, :class:`SessionInfo` — return types.
* :class:`SandboxError` — raised on backend + session errors.
* Backends: :class:`SubprocessBackend` (default, cross-platform) and
  :class:`DockerBackend` (opt-in when the ``docker`` SDK + daemon are
  present).

Safety caveats (see :mod:`nexus.agents.sandbox.backends`):

* The subprocess backend runs as the current user with no filesystem
  isolation beyond a temp directory.  Use Docker for anything you don't
  fully trust.
* Neither backend blocks network access on its own; the Docker backend
  enables ``network_mode='none'`` by default.
"""

from __future__ import annotations

from nexus.agents.sandbox.backends import (
    DockerBackend,
    SandboxBackend,
    SubprocessBackend,
    build_default_backend,
)
from nexus.agents.sandbox.executor import (
    CodeExecutor,
    ExecResult,
    Language,
    SandboxError,
    SessionInfo,
)

__all__ = [
    "CodeExecutor",
    "DockerBackend",
    "ExecResult",
    "Language",
    "SandboxBackend",
    "SandboxError",
    "SessionInfo",
    "SubprocessBackend",
    "build_default_backend",
]
