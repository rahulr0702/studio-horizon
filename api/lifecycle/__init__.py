"""
api/lifecycle/__init__.py

Application lifecycle hooks for the STUDIO-Horizon FastAPI service.

Provides startup and shutdown event handlers:
  - on_startup: Ensures directories exist, initializes database
  - on_shutdown: Graceful connection pool cleanup
"""

from __future__ import annotations

from .startup import on_startup
from .shutdown import on_shutdown

__all__ = [
    "on_startup",
    "on_shutdown",
]
