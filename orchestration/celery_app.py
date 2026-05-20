"""
orchestration/celery_app.py

Celery application factory for STUDIO-Horizon.

Creates and configures a Celery application instance bound to the
infrastructure configuration (Redis broker, result backend, queue routing).

Design:
  - Single Celery app instance shared across all tasks.
  - Queue-per-stage routing for isolated worker pools.
  - Task acks_late + reject_on_worker_lost for at-least-once delivery.
  - Soft/hard time limits prevent runaway tasks.
  - Future: GPU worker queues are pre-configured, enabled via config.
"""

from __future__ import annotations

from celery import Celery

from infrastructure.config import default_infra_config as cfg


def create_celery_app(
    name: str = "studio_horizon",
    broker_url: str | None = None,
    result_backend: str | None = None,
) -> Celery:
    """
    Create a configured Celery application instance.

    Args:
        name: Application name (used in worker process titles).
        broker_url: Redis broker URL (defaults to HORIZON_CELERY_BROKER_URL).
        result_backend: Redis result backend URL (defaults to
            HORIZON_CELERY_RESULT_BACKEND).

    Returns:
        Configured Celery application ready for task registration.
    """
    app = Celery(
        name,
        broker=broker_url or cfg.CELERY_BROKER_URL,
        backend=result_backend or cfg.CELERY_RESULT_BACKEND,
    )

    # ── Core Configuration ────────────────────────────────────────────────
    app.conf.update(
        task_acks_late=cfg.CELERY_TASK_ACKS_LATE,
        task_reject_on_worker_lost=cfg.CELERY_TASK_REJECT_ON_WORKER_LOST,
        task_soft_time_limit=cfg.CELERY_TASK_SOFT_TIME_LIMIT,
        task_time_limit=cfg.CELERY_TASK_TIME_LIMIT,
        task_default_queue=cfg.CELERY_TASK_DEFAULT_QUEUE,
        task_track_started=True,
        task_serializer="json",
        result_serializer="json",
        accept_content=["json"],
        result_expires=86400,  # 24 hours
        worker_max_tasks_per_child=100,
        worker_prefetch_multiplier=1,
        broker_connection_retry_on_startup=False,
        broker_connection_max_retries=0,
    )

    # ── Queue Isolation (one queue per pipeline stage) ─────────────────────
    app.conf.task_queues = _build_queue_config()

    # ── Task Routing (map task names to queues by naming convention) ───────
    app.conf.task_routes = _build_task_routes()

    # ── Autodiscover tasks in the orchestration.tasks package ──────────────
    app.autodiscover_tasks(["orchestration.tasks"])

    # ── Wire Celery observability signals ────────────────────────────────
    _wire_observability(app)

    return app


def _wire_observability(app: Celery) -> None:
    """Wire observability instrumentation into the Celery app."""
    try:
        from infrastructure.observability.celery_instrumentation import (
            instrument_celery,
        )
        instrument_celery(app)
    except Exception:
        # Observability is non-critical — never block app startup
        import logging
        logging.getLogger("infrastructure.observability").exception(
            "Failed to wire Celery instrumentation"
        )


def _build_queue_config() -> list:
    """
    Build queue definitions for all pipeline stages.

    Each stage gets a dedicated queue for worker pool isolation.
    GPU queues are included but only enabled when GPU_WORKER_ENABLED is set.
    """
    from kombu import Queue

    queues = [
        Queue(cfg.QUEUE_ACQUISITION),
        Queue(cfg.QUEUE_NORMALIZATION),
        Queue(cfg.QUEUE_TRANSCRIPTION),
        Queue(cfg.QUEUE_CLIP_DETECTION),
        Queue(cfg.QUEUE_RENDERING),
        Queue(cfg.QUEUE_EXPORT),
        Queue(cfg.CELERY_TASK_DEFAULT_QUEUE),
    ]

    if cfg.GPU_WORKER_ENABLED:
        queues.extend([
            Queue(cfg.GPU_QUEUE_TRANSCRIPTION),
            Queue(cfg.GPU_QUEUE_RENDERING),
            Queue(cfg.GPU_QUEUE_INFERENCE),
        ])

    return queues


def _build_task_routes() -> dict:
    """
    Build task routing table.

    Convention: tasks named "orchestration.tasks.{stage}.*" are routed
    to "horizon.{stage}". GPU workers get their own queue suffix.
    """
    routes: dict[str, dict] = {
        f"orchestration.tasks.acquisition.*": {
            "queue": cfg.QUEUE_ACQUISITION,
        },
        f"orchestration.tasks.normalization.*": {
            "queue": cfg.QUEUE_NORMALIZATION,
        },
        f"orchestration.tasks.transcription.*": {
            "queue": cfg.QUEUE_TRANSCRIPTION,
        },
        f"orchestration.tasks.clip_detection.*": {
            "queue": cfg.QUEUE_CLIP_DETECTION,
        },
        f"orchestration.tasks.rendering.*": {
            "queue": cfg.QUEUE_RENDERING,
        },
        f"orchestration.tasks.export.*": {
            "queue": cfg.QUEUE_EXPORT,
        },
    }

    if cfg.GPU_WORKER_ENABLED:
        routes["orchestration.tasks.transcription.*"] = {
            "queue": cfg.GPU_QUEUE_TRANSCRIPTION,
        }
        routes["orchestration.tasks.rendering.*"] = {
            "queue": cfg.GPU_QUEUE_RENDERING,
        }

    return routes


# Module-level default instance
default_celery_app = create_celery_app()
