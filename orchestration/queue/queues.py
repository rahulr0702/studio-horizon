"""
orchestration/queue/queues.py

Pipeline stage queue definitions and routing helpers.

Each pipeline stage has a dedicated queue for isolated worker pools.
GPU queues are pre-defined and activated when GPU workers are deployed.

Queue naming convention:
  horizon.{stage}           — CPU/default workers
  horizon.gpu.{stage}       — GPU-accelerated workers
"""

from __future__ import annotations

from enum import Enum

from infrastructure.config import default_infra_config as cfg


class QueueName(str, Enum):
    """
    Canonical queue names for each pipeline stage.

    Usage:
        queue = QueueName.ACQUISITION.value
        celery_app.conf.task_default_queue = queue
    """

    ACQUISITION = cfg.QUEUE_ACQUISITION
    NORMALIZATION = cfg.QUEUE_NORMALIZATION
    TRANSCRIPTION = cfg.QUEUE_TRANSCRIPTION
    INTELLIGENCE = cfg.QUEUE_INTELLIGENCE
    CLIP_DETECTION = cfg.QUEUE_CLIP_DETECTION
    RENDERING = cfg.QUEUE_RENDERING
    EXPORT = cfg.QUEUE_EXPORT
    DEFAULT = cfg.CELERY_TASK_DEFAULT_QUEUE

    # GPU queues (future)
    GPU_TRANSCRIPTION = cfg.GPU_QUEUE_TRANSCRIPTION
    GPU_RENDERING = cfg.GPU_QUEUE_RENDERING
    GPU_INFERENCE = cfg.GPU_QUEUE_INFERENCE


_STAGE_TO_QUEUE: dict[str, str] = {
    "acquisition": cfg.QUEUE_ACQUISITION,
    "normalization": cfg.QUEUE_NORMALIZATION,
    "transcription": cfg.QUEUE_TRANSCRIPTION,
    "intelligence": cfg.QUEUE_INTELLIGENCE,
    "clip_detection": cfg.QUEUE_CLIP_DETECTION,
    "rendering": cfg.QUEUE_RENDERING,
    "export": cfg.QUEUE_EXPORT,
}

_STAGE_TO_GPU_QUEUE: dict[str, str] = {
    "transcription": cfg.GPU_QUEUE_TRANSCRIPTION,
    "rendering": cfg.GPU_QUEUE_RENDERING,
}


def get_queue_for_stage(stage: str) -> str:
    """
    Get the default queue name for a pipeline stage.

    Args:
        stage: Pipeline stage name (e.g., "acquisition", "transcription").

    Returns:
        Queue name string.

    Raises:
        ValueError: If stage is unknown.
    """
    queue = _STAGE_TO_QUEUE.get(stage)
    if queue is None:
        raise ValueError(
            f"Unknown pipeline stage: {stage!r}. "
            f"Known stages: {list(_STAGE_TO_QUEUE)}"
        )
    return queue


def get_gpu_queue_for_stage(stage: str) -> str | None:
    """
    Get the GPU queue name for a pipeline stage, if one exists.

    Args:
        stage: Pipeline stage name.

    Returns:
        GPU queue name, or None if no GPU queue is defined for this stage.
    """
    return _STAGE_TO_GPU_QUEUE.get(stage)


def task_routes() -> dict:
    """
    Build Celery task routing table.

    Maps task name globs to destination queues.
    Enables GPU routing when GPU_WORKER_ENABLED is set.
    """
    routes: dict[str, dict[str, str]] = {
        "orchestration.tasks.acquisition.*": {
            "queue": cfg.QUEUE_ACQUISITION
        },
        "orchestration.tasks.normalization.*": {
            "queue": cfg.QUEUE_NORMALIZATION
        },
        "orchestration.tasks.intelligence.*": {
            "queue": cfg.QUEUE_INTELLIGENCE
        },
        "orchestration.tasks.clip_detection.*": {
            "queue": cfg.QUEUE_CLIP_DETECTION
        },
        "orchestration.tasks.export.*": {
            "queue": cfg.QUEUE_EXPORT
        },
    }

    if cfg.GPU_WORKER_ENABLED:
        routes["orchestration.tasks.transcription.*"] = {
            "queue": cfg.GPU_QUEUE_TRANSCRIPTION
        }
        routes["orchestration.tasks.rendering.*"] = {
            "queue": cfg.GPU_QUEUE_RENDERING
        }
    else:
        routes["orchestration.tasks.transcription.*"] = {
            "queue": cfg.QUEUE_TRANSCRIPTION
        }
        routes["orchestration.tasks.rendering.*"] = {
            "queue": cfg.QUEUE_RENDERING
        }

    return routes
