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


# Redis re-delivers an unacknowledged task (task_acks_late=True) once its
# visibility_timeout passes. It must outlast the longest task, the hard time
# limit, or a long task is handed to a second worker while the first is still
# running it. Trade-off: after a worker is killed, its task is re-delivered only
# when this timeout expires (3900 s + 600 s = 4500 s = 75 min by default).
VISIBILITY_MARGIN_SECONDS = 600

# Stopping a worker (docker stop / redeploy sends SIGTERM, remapped to SIGQUIT
# in docker-compose.yml) must not leave a running task waiting out that 75 min.
# Soft shutdown: running tasks get this long to finish; the rest are cancelled
# and, with acks_late + reject_on_worker_lost, go straight back on the queue
# (same task id, so D6 lets the redelivery take over its own lock).
# docker-compose.yml's stop_grace_period must exceed it.
SOFT_SHUTDOWN_SECONDS = 60.0
# Cycle 5: cancelling a MediaPipe-sized child produced a core dump, which the
# Docker Desktop VM pipes to /wsl-capture-crash (ignoring RLIMIT_CORE=0). That
# took 25-55 s, shutdown overran the grace and SIGKILL lost the requeue (75 min
# wait). docker-compose.yml sets `ulimits: core: 1` on the workers: measured
# 11-12 s and an immediate requeue. A child SIGQUIT handler alone did not help.


def broker_visibility_timeout(time_limit: int | None, soft_time_limit: int | None) -> int:
    """Visibility timeout derived from the hard task time limit.

    Raises ``ValueError`` when the limits cannot give a safe value: no hard
    limit (no task duration bound), or a soft limit that is not below the hard
    one (the soft limit would never fire before the hard kill).
    """
    if not time_limit or time_limit <= 0:
        raise ValueError(
            "HORIZON_CELERY_TIME_LIMIT must be a positive number of seconds; the "
            "Redis visibility timeout is derived from it."
        )
    if soft_time_limit and soft_time_limit >= time_limit:
        raise ValueError(
            f"HORIZON_CELERY_SOFT_TIME_LIMIT ({soft_time_limit}) must be below "
            f"HORIZON_CELERY_TIME_LIMIT ({time_limit})."
        )
    return int(time_limit) + VISIBILITY_MARGIN_SECONDS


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
        worker_soft_shutdown_timeout=SOFT_SHUTDOWN_SECONDS,
        broker_connection_retry_on_startup=False,
        broker_connection_max_retries=0,
        broker_transport_options={
            "visibility_timeout": broker_visibility_timeout(
                cfg.CELERY_TASK_TIME_LIMIT, cfg.CELERY_TASK_SOFT_TIME_LIMIT
            ),
        },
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

    Every queue is bound with its OWN routing key (its name). Bare
    ``Queue(name)`` let Celery bind all of them to the default exchange under
    one shared key, so anything published to that exchange with that key would
    be copied into every stage queue and run once per queue.
    """
    from kombu import Exchange, Queue

    exchange = Exchange(cfg.CELERY_TASK_DEFAULT_QUEUE, type="direct")
    names = [
        cfg.QUEUE_ACQUISITION,
        cfg.QUEUE_NORMALIZATION,
        cfg.QUEUE_TRANSCRIPTION,
        cfg.QUEUE_INTELLIGENCE,
        cfg.QUEUE_CLIP_DETECTION,
        cfg.QUEUE_RENDERING,
        cfg.QUEUE_EXPORT,
        cfg.CELERY_TASK_DEFAULT_QUEUE,
    ]
    if cfg.GPU_WORKER_ENABLED:
        names += [cfg.GPU_QUEUE_TRANSCRIPTION, cfg.GPU_QUEUE_RENDERING, cfg.GPU_QUEUE_INFERENCE]

    return [Queue(name, exchange, routing_key=name) for name in names]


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
        f"orchestration.tasks.intelligence.*": {
            "queue": cfg.QUEUE_INTELLIGENCE,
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


def _structured_celery_logging(logger=None, **_kwargs) -> None:  # noqa: ANN001,ANN003
    """Celery installs its own stderr handlers in the main worker process (the
    forked pool processes inherit them). Switch them to redacted JSON lines for
    Docker; never attach a file handler shared by several processes."""
    import logging

    from infrastructure.observability.log_setup import configure_logging, use_json_format

    target = logger or logging.getLogger()
    if target.handlers:
        use_json_format(target)
    else:
        configure_logging(None)


try:
    from celery.signals import after_setup_logger, after_setup_task_logger

    after_setup_logger.connect(_structured_celery_logging, weak=False)
    after_setup_task_logger.connect(_structured_celery_logging, weak=False)
except Exception:  # pragma: no cover - celery always provides the signals
    pass
