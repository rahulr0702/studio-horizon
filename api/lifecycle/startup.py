"""
api/lifecycle/startup.py

Startup event handler for the FastAPI application.

Performs lightweight initialization — heavy operations (DB init,
directory creation) happen lazily on first access.
"""

from __future__ import annotations

from infrastructure.observability.storage_logger import (
    default_storage_logger,
)


async def on_startup() -> None:
    """Execute startup tasks."""
    default_storage_logger.info("API service starting")
