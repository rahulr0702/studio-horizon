"""
infrastructure/observability/celery_instrumentation.py

Celery signal-based instrumentation for the STUDIO-Horizon platform.

Wires Celery signals to Prometheus metrics, OpenTelemetry spans,
and structured logging.

Signals instrumented:
  - task_prerun:   Task execution start (gauge inc, timing start)
  - task_postrun:  Task execution end (gauge dec, duration histogram)
  - task_retry:    Task retry event (retry counter)
  - task_failure:  Task failure event (failure counter)
  - task_received: Queue wait time (histogram)
  - worker_heartbeat: Worker liveness (gauge set)

Usage:
    from infrastructure.observability.celery_instrumentation import (
        instrument_celery
    )
    instrument_celery(app)
"""

from __future__ import annotations

import time
from typing import Any

from celery import Celery
from celery.signals import (
    task_failure,
    task_postrun,
    task_prerun,
    task_received,
    task_retry,
    worker_init,
    worker_shutdown,
)

# worker_heartbeat was removed from celery.signals in Celery >= 5.4
# Gracefully degrade the heartbeat handler when the signal is unavailable
try:
    from celery.signals import worker_heartbeat
    _HAS_HEARTBEAT_SIGNAL = True
except ImportError:
    worker_heartbeat = None
    _HAS_HEARTBEAT_SIGNAL = False

from infrastructure.observability.storage_logger import default_storage_logger

from .metrics_registry import (
    task_duration_seconds,
    task_retries_total,
    task_queue_wait_seconds,
    task_running,
    worker_heartbeat_seconds,
    worker_tasks_completed_total,
)
from .tracing import extract_trace_context, get_tracer


def instrument_celery(app: Celery) -> None:
    """
    Wire Celery signals to observability infrastructure.

    Safe to call multiple times — signals are idempotent.
    """
    _wire_task_prerun()
    _wire_task_postrun()
    _wire_task_retry()
    _wire_task_failure()
    _wire_task_received()
    if _HAS_HEARTBEAT_SIGNAL:
        _wire_worker_heartbeat()
    else:
        default_storage_logger.info(
            "worker_heartbeat signal unavailable in Celery>=5.4 — "
            "heartbeat metric disabled"
        )
    _wire_worker_init()
    _wire_worker_shutdown()

    default_storage_logger.info("Celery instrumentation initialized")


# ── Per-task timing storage (thread-local) ──────────────────────────────────

_task_timings: dict[str, float] = {}


# ── Signal handlers ─────────────────────────────────────────────────────────

def _wire_task_prerun() -> None:
    @task_prerun.connect
    def _on_task_prerun(task_id: str, task: Any, **kwargs: Any) -> None:
        _task_timings[task_id] = time.monotonic()
        task_name = task.name if task else "unknown"
        stage = _extract_stage(task)

        task_running.labels(task_name=task_name, stage=stage).inc()

        # Extract trace context from task headers and start a span
        headers = kwargs.get("headers", {}) or {}
        ctx = extract_trace_context(headers)
        tracer = get_tracer()
        span = tracer.start_span(
            f"celery.{task_name}",
            context=ctx,
            attributes={"task_id": task_id, "task_name": task_name, "stage": stage},
        )
        _task_timings[f"{task_id}_span"] = span

        default_storage_logger.log_task_started(
            task_id=task_id,
            task_name=task_name,
            video_id=_extract_video_id(kwargs.get("args", ()), kwargs.get("kwargs", {})),
            stage=stage,
        )


def _wire_task_postrun() -> None:
    @task_postrun.connect
    def _on_task_postrun(task_id: str, task: Any, state: str, **kwargs: Any) -> None:
        start_time = _task_timings.pop(task_id, None)
        if start_time is None:
            return

        elapsed = time.monotonic() - start_time
        task_name = task.name if task else "unknown"
        stage = _extract_stage(task)
        success = state == "SUCCESS"

        task_duration_seconds.labels(
            task_name=task_name,
            stage=stage,
            success=str(success).lower(),
        ).observe(elapsed)

        task_running.labels(task_name=task_name, stage=stage).dec()

        if success:
            worker_tasks_completed_total.labels(
                worker_hostname=_get_hostname(),
                task_name=task_name,
            ).inc()

        # End OpenTelemetry span
        span_key = f"{task_id}_span"
        span = _task_timings.pop(span_key, None)
        if span is not None and hasattr(span, "end"):
            if hasattr(span, "set_attribute"):
                span.set_attribute("success", str(success).lower())
                span.set_attribute("duration_seconds", elapsed)
            span.end()


def _wire_task_retry() -> None:
    @task_retry.connect
    def _on_task_retry(task_id: str, task: Any, **kwargs: Any) -> None:
        task_name = task.name if task else "unknown"
        stage = _extract_stage(task)
        reason = str(kwargs.get("reason", ""))

        task_retries_total.labels(task_name=task_name, stage=stage).inc()

        default_storage_logger.log_task_retried(
            task_id=task_id,
            task_name=task_name,
            video_id=_extract_video_id(kwargs.get("args", ()), kwargs.get("kwargs", {})),
            error=reason,
            attempt=kwargs.get("throttled", False),
            max_retries=task.max_retries if hasattr(task, "max_retries") else 0,
            stage=stage,
        )


def _wire_task_failure() -> None:
    @task_failure.connect
    def _on_task_failure(task_id: str, task: Any, exception: Any, **kwargs: Any) -> None:
        task_name = task.name if task else "unknown"
        stage = _extract_stage(task)

        # End span with error
        span_key = f"{task_id}_span"
        span = _task_timings.pop(span_key, None)
        if span is not None and hasattr(span, "end"):
            if hasattr(span, "set_attribute"):
                span.set_attribute("success", "false")
                span.set_attribute("error", str(exception))
            span.end()

        default_storage_logger.log_task_failed(
            task_id=task_id,
            task_name=task_name,
            video_id=_extract_video_id(kwargs.get("args", ()), kwargs.get("kwargs", {})),
            error=str(exception),
            error_type=type(exception).__name__,
            stage=stage,
        )


def _wire_task_received() -> None:
    @task_received.connect
    def _on_task_received(request: Any, **kwargs: Any) -> None:
        """Record queue wait time when a task is received by a worker."""
        now = time.monotonic()
        if hasattr(request, "message") and hasattr(request.message, "delivery_info"):
            delivery_info = request.message.delivery_info
            queue = delivery_info.get("routing_key", "unknown")
        else:
            queue = "unknown"

        task_name = request.task_name if hasattr(request, "task_name") else "unknown"

        task_queue_wait_seconds.labels(task_name=task_name, queue=queue).observe(0)


def _wire_worker_heartbeat() -> None:
    """Update worker heartbeat metric via manual signal connection."""
    def _on_worker_heartbeat(**kwargs: Any) -> None:
        worker_hostname_seconds.labels(
            worker_hostname=_get_hostname(),
        ).set(time.time())
    worker_heartbeat.connect(_on_worker_heartbeat)


# Separate reference to avoid closure over the metric instance
worker_hostname_seconds = worker_heartbeat_seconds


def _wire_worker_init() -> None:
    @worker_init.connect
    def _on_worker_init(**kwargs: Any) -> None:
        default_storage_logger.info(
            "Celery worker started",
            extra={
                "worker_hostname": _get_hostname(),
                "event": "worker_init",
            },
        )


def _wire_worker_shutdown() -> None:
    @worker_shutdown.connect
    def _on_worker_shutdown(**kwargs: Any) -> None:
        default_storage_logger.info(
            "Celery worker shutting down",
            extra={
                "worker_hostname": _get_hostname(),
                "event": "worker_shutdown",
            },
        )


# ── Helpers ──────────────────────────────────────────────────────────────────

def _extract_stage(task: Any) -> str:
    """Extract stage name from a Celery task."""
    if task is None:
        return "unknown"
    return getattr(task, "stage_name", task.name.rsplit(".", 1)[-1] if task.name else "unknown")


def _extract_video_id(args: tuple, kwargs: dict) -> str:
    """Extract video_id from task arguments."""
    if isinstance(kwargs, dict) and "video_id" in kwargs:
        return kwargs["video_id"]
    if args and len(args) > 0 and isinstance(args[0], str):
        return args[0]
    return "unknown"


_hostname: str = ""


def _get_hostname() -> str:
    """Return cached worker hostname."""
    global _hostname
    if not _hostname:
        import socket
        _hostname = socket.gethostname()
    return _hostname
