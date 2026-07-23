"""Route modules for the dashboard.

Each module exposes a ``register(app: FastAPI)`` function.  The app factory
imports and calls each one.  Adding a new route group = one new file + one
line in ``dashboard/app.py``.
"""

from __future__ import annotations
