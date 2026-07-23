"""Module entry point — enables ``python -m nexus``.

Equivalent to running the ``nexus`` console script installed by pip.  Useful
in environments where the entry point isn't on ``PATH`` (Docker, some IDE
run configurations, ``uvx`` invocations).
"""

from __future__ import annotations

from nexus.cli import app

if __name__ == "__main__":
    app()
