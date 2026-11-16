"""
api/lifecycle/startup.py

Startup handler for the FastAPI application.

Creates the local storage layout, starts the in-process pipeline coordinator,
and resumes jobs that were interrupted by a restart. Celery mode leaves
recovery to the worker deployment.
"""

from __future__ import annotations

from infrastructure.config import default_infra_config as cfg
from infrastructure.observability.storage_logger import (
    default_storage_logger,
)


_reconciler_task = None


def start_stuck_job_reconciler() -> None:
    """Celery mode: end and retry jobs no task will advance (api/services/stuck_jobs.py)."""
    import asyncio

    from api.services import stuck_jobs

    async def loop() -> None:
        while True:
            try:
                outcome = await asyncio.to_thread(stuck_jobs.reconcile)
                if outcome:
                    default_storage_logger.info("Stuck jobs reconciled", extra={"outcome": outcome})
            except Exception as exc:  # noqa: BLE001 - keep the loop alive; logged
                default_storage_logger.error("Stuck job reconciliation failed", extra={"error": str(exc)})
            await asyncio.sleep(stuck_jobs.INTERVAL_SECONDS)

    global _reconciler_task
    _reconciler_task = asyncio.get_running_loop().create_task(loop())


async def on_startup() -> None:
    """Execute startup tasks."""
    cfg.ensure_directories()
    from infrastructure.observability.log_setup import configure_logging

    # Local mode is one process: a rotating file is safe. Celery/Compose runs
    # several processes on shared storage: JSON lines to stdout (Docker logs).
    local_file = cfg.TASK_MODE == "local" and cfg.LOG_FILE_ENABLED
    configure_logging(cfg.LOG_DIR if local_file else None)
    default_storage_logger.info(
        "API service starting",
        extra={
            "app": cfg.APP_NAME,
            "version": cfg.APP_VERSION,
            "task_mode": cfg.TASK_MODE,
        },
    )

    if cfg.TASK_MODE == "celery":
        start_stuck_job_reconciler()

    if cfg.TASK_MODE == "local":
        from orchestration.local_pipeline import local_pipeline

        local_pipeline.start()
        resumed = local_pipeline.recover_jobs()
        if resumed:
            default_storage_logger.info(
                "Resumed interrupted local jobs",
                extra={"resumed_count": resumed},
            )
