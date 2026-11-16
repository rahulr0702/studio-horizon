"""Task dispatch helpers.

Celery remains the default for the Compose stack. Local mode runs the
pipeline in-process; the local coordinator suppresses the automatic
next-stage dispatch so it can execute stages sequentially and persist
real progress between them.
"""

from __future__ import annotations

import contextvars
import threading
from typing import Any

from infrastructure.config import default_infra_config as cfg
from infrastructure.observability.storage_logger import default_storage_logger

SUPPRESS_AUTO_DISPATCH: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "reeliq_suppress_auto_dispatch", default=False
)


def dispatch_next(task: Any, **kwargs: Any) -> None:
    """Queue the next pipeline stage in Celery or run it locally.

    In local mode the API submission path uses the local coordinator, which
    sets ``SUPPRESS_AUTO_DISPATCH`` and calls every stage itself. Any direct
    task invocation outside that coordinator still works: the follow-up
    stage is applied in a daemon thread instead of blocking the caller.
    """
    if SUPPRESS_AUTO_DISPATCH.get():
        return

    video_id = kwargs.get("video_id")
    if isinstance(video_id, str) and video_id:
        from infrastructure.database.repository import default_repository

        job = default_repository.get_job(video_id)
        if job is not None and job.status == "cancelled":
            default_storage_logger.info(
                "Next stage dispatch skipped - job cancelled",
                extra={
                    "video_id": video_id,
                    "task": getattr(task, "name", "unknown"),
                },
            )
            return

    if cfg.TASK_MODE == "celery":
        from orchestration import task_ownership

        own = task_ownership.CURRENT.get()
        if own is not None:
            # D6: queued, not sent. HorizonTask publishes it after this task has
            # committed and released the job lock (a free worker could otherwise
            # pick it up while the lock is still held, find the job busy and
            # drop it).
            own.pending.append((task, kwargs))
            return
        task.delay(**kwargs)
        return

    def _run() -> None:
        token = SUPPRESS_AUTO_DISPATCH.set(False)
        try:
            task.apply(kwargs=kwargs, throw=False)
        except Exception as exc:  # pragma: no cover - defensive logging
            default_storage_logger.error(
                "Local detached task failed",
                extra={"task": getattr(task, "name", "unknown"), "error": str(exc)},
            )
        finally:
            SUPPRESS_AUTO_DISPATCH.reset(token)

    threading.Thread(
        target=_run,
        name=f"reeliq-task-{getattr(task, 'name', 'unknown')}",
        daemon=True,
    ).start()
