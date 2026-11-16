"""
api/lifecycle/shutdown.py

Shutdown handler for the FastAPI application.
"""

from __future__ import annotations

from infrastructure.config import default_infra_config as cfg
from infrastructure.observability.storage_logger import (
    default_storage_logger,
)


async def on_shutdown() -> None:
    """Stop local workers and log shutdown."""
    from api.lifecycle import startup

    if startup._reconciler_task is not None:
        startup._reconciler_task.cancel()
    if cfg.TASK_MODE == "local":
        from orchestration.local_pipeline import local_pipeline

        local_pipeline.shutdown()
    default_storage_logger.info("API service shutting down")
