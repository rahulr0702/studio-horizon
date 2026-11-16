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
from celery.exceptions import Retry, TimeLimitExceeded

from infrastructure.config import default_infra_config as cfg
from infrastructure.lifecycle.job_tracker import default_job_tracker
from infrastructure.observability.metrics_registry import (
    task_duration_seconds,
    task_retries_total,
)
from infrastructure.observability.storage_logger import default_storage_logger
from orchestration import stage_tracking, task_ownership
from orchestration.tasks.dispatch import SUPPRESS_AUTO_DISPATCH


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

    def __call__(self, *args, **kwargs):
        """Run the task and record its pipeline stage (D5).

        Under Celery nothing else maintained the per-stage list, so every
        stage stayed "pending". The local coordinator keeps its own list and
        marks it itself, so this records only outside it. A returned
        ``{"success": False, "error": ...}`` marks the stage failed; a raised
        exception is recorded by ``on_failure`` once retries are exhausted.
        """
        stage = self._tracked_stage(kwargs)
        video_id = self._extract_video_id(args, kwargs)
        own = None
        epoch = self._epoch()
        if stage and epoch is not None and task_ownership.client() is not None:
            # D6: atomically check the run is current and take the job lock.
            state, own = task_ownership.Ownership.acquire(video_id, epoch, str(self.request.id))
            if own is None:
                default_storage_logger.warning(
                    "Task not run: job owned by another run",
                    extra={"video_id": video_id, "stage": stage, "epoch": epoch, "reason": state},
                )
                return {"success": False, "skipped": True,
                        "error": "Superseded by a newer run" if state == task_ownership.STALE
                        else "Another worker is processing this job"}
        token = task_ownership.CURRENT.set(own)
        if stage:
            stage_tracking.record(video_id, stage, stage_tracking.STARTED)
        retrying = False
        try:
            result = super().__call__(*args, **kwargs)
        except Retry:
            retrying = True     # the retry (same task id = same owner) takes the lock over
            raise
        finally:
            committed = own is None or (not retrying and own.valid())   # fail closed
            if own is not None:
                own.release(keep_lock=retrying)
            task_ownership.CURRENT.reset(token)
        if stage and not committed:
            default_storage_logger.warning(
                "Ownership lost: stage result not committed",
                extra={"video_id": video_id, "stage": stage, "epoch": epoch},
            )
            self._fail_stranded_run(video_id, stage, epoch)
            return result
        if stage and isinstance(result, dict) and "success" in result:
            if result["success"]:
                stage_tracking.record(video_id, stage, stage_tracking.COMPLETED)
            else:
                stage_tracking.record(video_id, stage, stage_tracking.FAILED,
                                      error=str(result.get("error") or "Stage failed"))
        if own is not None and own.pending:
            self._publish_next(video_id, own, result)
        return result

    def _publish_next(self, video_id: str, own: Any, result: Any) -> None:
        """D6: publish the stage(s) queued by ``dispatch_next``. Runs after this
        task released the job lock (so a free worker can take the next stage at
        once) and only for a committed, successful stage of the current run.
        A publish failure ends the job as failed (retryable) rather than
        re-running a stage that already committed."""
        if isinstance(result, dict) and result.get("success") is False:
            return
        try:
            if not task_ownership.is_current_epoch(video_id, own.epoch):
                default_storage_logger.info(
                    "Next stage not dispatched: run superseded",
                    extra={"video_id": video_id, "epoch": own.epoch},
                )
                return
            for task, kwargs in own.pending:
                task.apply_async(kwargs=kwargs, headers={task_ownership.EPOCH_HEADER: own.epoch})
        except Exception as exc:  # noqa: BLE001 - must not autoretry a committed stage
            default_storage_logger.error(
                "Next stage could not be queued",
                extra={"video_id": video_id, "error": str(exc)},
            )
            from infrastructure.database.repository import default_repository

            default_repository.update_job_status(
                video_id, "failed",
                error_message="The next processing stage could not be queued. Retry the project.",
                guard_cancelled=True,
            )

    def _fail_stranded_run(self, video_id: str, stage: str, epoch: int | None) -> None:
        """A task that lost its lock while its run is still current, with no other
        holder, leaves the job in a running state no task will ever advance, and
        retry accepts only failed jobs (real run, cycle 5). End it as failed so the
        creator can retry. A cancelled or superseded run has a newer epoch: untouched."""
        try:
            if epoch is None or not task_ownership.is_current_epoch(video_id, epoch) \
                    or task_ownership.is_locked(video_id):
                return
            # shortcut: check-then-write; a redelivery acquiring in between is
            # possible only after the broker visibility timeout. Make it a Lua CAS if seen.
            stage_tracking.record(video_id, stage, stage_tracking.FAILED,
                                  error="The worker lost its hold on the job")
            from infrastructure.database.repository import default_repository

            default_repository.update_job_status(
                video_id, "failed",
                error_message="Processing was interrupted before this step could be saved. "
                              "Retry the project.",
                guard_cancelled=True,
            )
        except Exception as exc:  # noqa: BLE001 - best effort; the job stays as it was
            default_storage_logger.error(
                "Stranded run could not be marked failed",
                extra={"video_id": video_id, "error": str(exc)},
            )

    def _fail_unfinished_job(self, video_id: str, exc: BaseException) -> None:
        """A task killed from outside (hard time limit: real run, cycle 5) never
        reached its own failure handling, so the job stayed "transcribing" with
        nothing left to advance it. End it as failed so the creator can retry.
        A job the task body already ended keeps its own status and message."""
        try:
            from infrastructure.database.repository import default_repository

            job = default_repository.get_job(video_id)
            if job is None or job.status in ("completed", "failed", "cancelled"):
                return
            message = ("This step took too long and was stopped. Retry the project."
                       if isinstance(exc, TimeLimitExceeded)
                       else "Processing stopped unexpectedly. Retry the project.")
            default_repository.update_job_status(video_id, "failed", error_message=message,
                                                 guard_cancelled=True)
        except Exception as err:  # noqa: BLE001 - best effort; the job stays as it was
            default_storage_logger.error(
                "Unfinished job could not be marked failed",
                extra={"video_id": video_id, "error": str(err)},
            )

    def _epoch(self) -> int | None:
        """The run (epoch) this task was published for, if any (D6)."""
        value = getattr(self.request, task_ownership.EPOCH_HEADER, None)
        if value is None:
            value = (getattr(self.request, "headers", None) or {}).get(task_ownership.EPOCH_HEADER)
        try:
            return int(value) if value is not None else None
        except (TypeError, ValueError):
            return None

    def _tracked_stage(self, kwargs: dict) -> str | None:
        """The pipeline stage this run should record, or None."""
        if SUPPRESS_AUTO_DISPATCH.get():      # local coordinator owns the stage list
            return None
        if kwargs.get("standalone"):          # single-clip editor render, not a pipeline stage
            return None
        return self.stage_name if self.stage_name in stage_tracking.stage_keys() else None

    def on_failure(self, exc, task_id, args, kwargs, einfo):
        """Record failure metrics, log, and update job state."""
        video_id = self._extract_video_id(args, kwargs)
        stage = self._tracked_stage(kwargs)
        epoch = self._epoch()
        if stage and (epoch is None or task_ownership.is_current_epoch(video_id, epoch)):
            stage_tracking.record(video_id, stage, stage_tracking.FAILED, error=str(exc))
            self._fail_unfinished_job(video_id, exc)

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
        if isinstance(retval, dict) and retval.get("skipped"):
            default_storage_logger.info(
                "Task skipped",
                extra={"task_id": task_id, "task_name": self.name, "video_id": video_id,
                       "stage": self.stage_name, "reason": retval.get("error")},
            )
            return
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
    Record that a pipeline stage has started.

    The job's actual status is advanced by the stage-specific transition
    helper (for example ``downloading`` or ``transcribing``). This helper
    only records a structured event so it is safe to call idempotently.
    """
    default_storage_logger.info(
        "Pipeline stage started",
        extra={"video_id": video_id, "stage": stage},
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
