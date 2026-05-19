"""
api/lifecycle/shutdown.py

Shutdown event handler for the FastAPI application.
"""

from __future__ import annotations

from infrastructure.observability.storage_logger import (
    default_storage_logger,
)


async def on_shutdown() -> None:
    """Execute cleanup tasks on shutdown."""
    default_storage_logger.info("API service shutting down")
