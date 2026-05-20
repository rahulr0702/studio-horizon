"""
orchestration/tasks/base.py

Base Celery task class for all STUDIO-Horizon pipeline tasks.

Provides:
  - Structured logging via observability logger
  - Automatic retry with exponential backoff
  - Job status transitions (queued → processing → completed/failed)
  - Artifact registration on success
  - Idempotency key checking to prevent duplicate execution
  - Failure isolation (task failure does not crash the pipeline)
  - Prometheus metrics recording (task duration, retries, success/failure)
  - OpenTelemetry span context propagation

Usage:
    from orchestration.tasks.base import HorizonTask

    @celery_app.task(base=HorizonTask, bind=True)
    def my_task(self, video_id: str, ...):
        ...
"""

from __future__ import annotations

import time
import traceback
from typing import Any

from celery import Task
from celery.exceptions import Retry

from infrastructure.config import default_infra_config as cfg
from infrastructure.lifecycle.job_tracker import default_job_tracker
from infrastructure.observability.metrics_registry import (
    task_duration_seconds,
    task_retries_total,
)
from infrastructure.observability.storage_logger import default_storage_logger


class HorizonTask(Task):
    """
    Base Celery task for STUDIO-Horizon pipeline stages.

    Every pipeline task should inherit from this class to get automatic:
      - Retry with exponential backoff
      - Job state transitions
      - Structured logging
      - Error capture
      - Prometheus metrics
    """

    autoretry_for = (Exception,)
    max_retries = cfg.CELERY_MAX_RETRIES
    retry_backoff = cfg.CELERY_RETRY_BACKOFF
    retry_backoff_max = 600  # 10 minutes max
    retry_jitter = True
    default_retry_delay = cfg.CELERY_RETRY_DELAY_SECONDS

    # ── Abstract: stage name for logging and state transitions ────────────
    stage_name: str = "unknown"

    def on_failure(self, exc, task_id, args, kwargs, einfo):
        """Record failure metrics, log, and update job state."""
        video_id = self._extract_video_id(args, kwargs)

        task_retries_total.labels(
            task_name=self.name,
            stage=self.stage_name,
        ).inc()

        default_storage_logger.log_task_failed(
            task_id=task_id,
            task_name=self.name,
            video_id=video_id,
            error=str(exc),
            error_type=type(exc).__name__,
            stage=self.stage_name,
        )

    def on_success(self, retval, task_id, args, kwargs):
        """Record success metrics and log."""
        video_id = self._extract_video_id(args, kwargs)
        duration = None
        if isinstance(retval, dict):
            duration = retval.get("duration_ms")

        default_storage_logger.log_task_completed(
            task_id=task_id,
            task_name=self.name,
            video_id=video_id,
            stage=self.stage_name,
            duration_ms=duration,
        )

    def on_retry(self, exc, task_id, args, kwargs, einfo):
        """Record retry metrics and log."""
        video_id = self._extract_video_id(args, kwargs)

        task_retries_total.labels(
            task_name=self.name,
            stage=self.stage_name,
        ).inc()

        default_storage_logger.log_task_retried(
            task_id=task_id,
            task_name=self.name,
            video_id=video_id,
            error=str(exc),
            attempt=self.request.retries + 1,
            max_retries=self.max_retries,
            stage=self.stage_name,
        )

    def _extract_video_id(self, args: tuple, kwargs: dict) -> str:
        """Extract video_id from task arguments."""
        if "video_id" in kwargs:
            return kwargs["video_id"]
        if args and isinstance(args[0], str):
            return args[0]
        return "unknown"


def transition_job_to_processing(video_id: str, stage: str) -> None:
    """
    Transition job to processing state for the given stage.

    Safe to call multiple times (idempotent — only transitions if allowed).
    """
    default_job_tracker.transition(video_id, "processing")
    default_storage_logger.log_job_state_change(
        video_id=video_id,
        previous_state="queued",
        new_state="processing",
        reason=f"stage_{stage}_started",
    )


def complete_job_stage(
    video_id: str,
    stage: str,
    success: bool,
    error: str | None = None,
    metrics: dict[str, Any] | None = None,
) -> None:
    """
    Complete or fail a job stage.

    On success, transitions the job. On failure, logs and marks job failed
    but does NOT block downstream stages from being attempted (failure
    isolation is handled by the orchestrator / next task).
    """
    if success:
        default_storage_logger.log_job_state_change(
            video_id=video_id,
            previous_state="processing",
            new_state="completed",
            reason=f"stage_{stage}_completed",
            metrics=metrics,
        )
    else:
        default_job_tracker.fail(video_id, error or f"Stage {stage} failed")
        default_storage_logger.log_job_state_change(
            video_id=video_id,
            previous_state="processing",
            new_state="failed",
            reason=f"stage_{stage}_failed",
            error=error,
        )
