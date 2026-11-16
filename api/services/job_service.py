"""
api/services/job_service.py

Product-facing job service.

Reads persisted job, stage, clip, and artifact state. No progress or counts
are fabricated: every value in a response comes from the database or from a
real file on disk.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from api.schemas.jobs import (
    JobAttemptResponse,
    JobQueueResponse,
    JobConfigResponse,
    JobListQuery,
    JobListResponse,
    JobStageResponse,
    JobState,
    JobStatusResponse,
    TranscriptResponse,
    TranscriptSegmentResponse,
)
from infrastructure.config import default_infra_config as cfg
from infrastructure.database.repository import default_repository
from infrastructure.lifecycle.job_tracker import default_job_tracker
from infrastructure.observability.storage_logger import default_storage_logger
from orchestration.job_history import HISTORY_KEY, archive_attempt, history_of
from orchestration.local_pipeline import (
    SUBMIT_ALREADY_QUEUED,
    SUBMIT_ALREADY_RUNNING,
    SUBMIT_BROKER_UNAVAILABLE,
    SUBMIT_NO_EXECUTOR,
    SUBMIT_NOT_LOCAL,
    SUBMIT_PREVIOUS_RUN_STOPPING,
    SUBMIT_SOURCE_UNAVAILABLE,
    fresh_stages,
)


class RetryRejected(RuntimeError):
    """A retry could not start. ``status_code`` is the HTTP status to use and
    ``reason`` a stable code; the message is safe to show to the user."""

    def __init__(self, message: str, *, reason: str, status_code: int = 409) -> None:
        super().__init__(message)
        self.reason = reason
        self.status_code = status_code


def retry_rejection(reason: str | None, job: Any) -> RetryRejected:
    """Accurate, user-facing explanation for why a job cannot start now."""
    if reason == SUBMIT_PREVIOUS_RUN_STOPPING:
        return RetryRejected(
            "The previous run is still stopping. Try again in a few seconds.",
            reason=reason)
    if reason == SUBMIT_ALREADY_QUEUED:
        return RetryRejected("This project is already waiting in the processing queue.",
                             reason=reason)
    if reason == SUBMIT_ALREADY_RUNNING:
        return RetryRejected("This project is already processing.", reason=reason)
    if reason == SUBMIT_SOURCE_UNAVAILABLE:
        if getattr(job, "source_type", None) == "youtube":
            message = ("The saved video link is not a supported URL any more. "
                       "Start a new project with a valid link or upload the file.")
        else:
            message = ("The original file is no longer on the server, so this project "
                       "cannot be processed again. Start a new project by uploading it.")
        return RetryRejected(message, reason=reason, status_code=422)
    if reason in (SUBMIT_BROKER_UNAVAILABLE, SUBMIT_NO_EXECUTOR, SUBMIT_NOT_LOCAL):
        return RetryRejected("The processing queue is not available right now. "
                             "Try again shortly.", reason=reason or "unavailable",
                             status_code=503)
    return RetryRejected("This project could not be queued.", reason=reason or "unknown")

def _cancelled_during_retry() -> RetryRejected:
    return RetryRejected("The project was cancelled while the retry was starting.",
                         reason="cancelled_during_retry")


_RUN_KEY = "run_epoch"


def _run_of(config_json: str | None) -> int:
    """The run (epoch) that last wrote this job's config; 0 if none."""
    try:
        value = json.loads(config_json or "{}").get(_RUN_KEY) or 0
        return int(value)
    except (TypeError, ValueError, AttributeError):
        return 0


def _fenced_write(video_id: str, expected_config: str | None, epoch: int | None,
                  **fields: Any) -> bool:
    """D6 database fence for every retry write. Applies only if the row is
    still exactly ``expected_config`` (one atomic compare-and-set UPDATE) AND
    that row was not written by a newer run than ``epoch``. Together: the row
    at write time belongs to our run or an older one, so a stale run can never
    write over a newer one, whatever snapshot it read."""
    if epoch is not None and _run_of(expected_config) > epoch:
        return False
    return default_repository.update_job_if_config(video_id, expected_config, **fields)


def _superseded() -> RetryRejected:
    return RetryRejected("Another retry of this project started first.",
                         reason="superseded")


def _check_still_current(video_id: str, epoch: int | None, written_config: str) -> None:
    """D6: called right after a retry writes the job row (as ``written_config``).

    Run still current: carry on. Otherwise our 'queued' row will never run,
    so end it: 'cancelled' when a cancel moved the run on (cancel bumps the
    epoch before its own write, so either this sees it or the cancel's write
    lands last), else 'failed' (a newer retry superseded us). Compare-and-set
    on our own write: once a newer retry has written, this changes nothing.
    The config is left as is, so a newer retry that read our row still wins."""
    from orchestration import task_ownership

    if epoch is None or task_ownership.is_current_epoch(video_id, epoch):
        return
    if task_ownership.last_change_was_cancel(video_id):
        _fenced_write(video_id, written_config, epoch,
                      status="cancelled", current_stage="cancelled")
        raise _cancelled_during_retry()
    rejection = _superseded()
    _fenced_write(video_id, written_config, epoch,
                  status="failed", error_message=str(rejection))
    raise rejection


_TERMINAL_STATES = {"completed", "failed", "cancelled"}
_NON_CANCELLABLE_STATES = _TERMINAL_STATES


def _parse_json(raw: str | None, default: Any) -> Any:
    if not raw:
        return default
    try:
        value = json.loads(raw)
        return value
    except (TypeError, ValueError):
        return default


def _format_dt(dt: Any) -> str | None:
    if dt is None:
        return None
    if isinstance(dt, datetime):
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.isoformat()
    return str(dt)


def _job_state(status: str | None) -> JobState:
    if not status:
        return JobState.QUEUED
    try:
        return JobState(status)
    except ValueError:
        return JobState.PROCESSING


def _artifact_path(video_id: str, artifact_type: str) -> Path | None:
    for artifact in default_repository.get_artifacts(video_id, artifact_type):
        path = Path(artifact.file_path)
        if path.is_file():
            return path
    return None


class JobService:
    """Business logic for product job operations."""

    # ------------------------------------------------------------------
    # Reads
    # ------------------------------------------------------------------
    def get_job_status(self, video_id: str) -> JobStatusResponse | None:
        job = default_repository.get_job(video_id)
        if job is None:
            return None
        return self._build_response(job)

    def list_jobs(self, query: JobListQuery, *, owner_id: str) -> JobListResponse:
        """List one owner's jobs. ``owner_id`` is required: no unscoped listing."""
        status_filter = query.status.value if query.status else None
        source_type_filter = query.source_type or None

        jobs = default_repository.list_jobs_for_owner(
            owner_id,
            limit=query.limit,
            offset=query.offset,
            status=status_filter,
            source_type=source_type_filter,
            include_archived=query.include_archived,
        )
        total = default_repository.count_jobs_for_owner(
            owner_id,
            status=status_filter,
            source_type=source_type_filter,
            include_archived=query.include_archived,
        )

        return JobListResponse(
            jobs=[self._build_response(job) for job in jobs],
            total=total,
            limit=query.limit,
            offset=query.offset,
        )

    def get_transcript(self, video_id: str) -> TranscriptResponse | None:
        job = default_repository.get_job(video_id)
        if job is None:
            return None

        path = _artifact_path(video_id, "transcript_json")
        if path is None:
            # The pipeline writes transcripts under a canonical path even if
            # an older database row is missing.
            candidate = (
                cfg.TRANSCRIPT_DIR
                / (video_id[:2] if len(video_id) >= 2 else video_id)
                / video_id
                / f"{video_id}.json"
            )
            if candidate.is_file():
                path = candidate

        if path is None:
            return TranscriptResponse(
                video_id=video_id,
                duration_seconds=job.duration_seconds,
                segments=[],
                segment_count=0,
                was_empty=True,
            )

        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return TranscriptResponse(
                video_id=video_id,
                duration_seconds=job.duration_seconds,
                segments=[],
                segment_count=0,
                was_empty=True,
            )

        raw_segments = data.get("segments") or []
        segments = []
        for segment in raw_segments:
            if not isinstance(segment, dict):
                continue
            try:
                start = float(segment.get("start", 0.0))
                end = float(segment.get("end", 0.0))
            except (TypeError, ValueError):
                continue
            segments.append(
                TranscriptSegmentResponse(
                    start=start,
                    end=end,
                    text=str(segment.get("text") or "").strip(),
                    confidence=(
                        float(segment["confidence"])
                        if isinstance(segment.get("confidence"), (int, float))
                        else None
                    ),
                )
            )

        full_text = str(data.get("full_text") or "").strip()
        if not full_text:
            full_text = " ".join(s.text for s in segments if s.text)

        return TranscriptResponse(
            video_id=video_id,
            language=data.get("language"),
            duration_seconds=(
                float(data["duration_seconds"])
                if isinstance(data.get("duration_seconds"), (int, float))
                else job.duration_seconds
            ),
            full_text=full_text,
            segments=segments,
            segment_count=len(segments),
            was_empty=len(segments) == 0,
        )

    # ------------------------------------------------------------------
    # Mutations
    # ------------------------------------------------------------------
    def cancel_job(self, video_id: str) -> bool | None:
        """Cancel a non-terminal job. Returns None when not found."""
        job = default_repository.get_job(video_id)
        if job is None:
            return None
        if job.status in _NON_CANCELLABLE_STATES:
            return False

        previous = job.status
        outcome = "not_tracked"
        if cfg.TASK_MODE == "celery":
            from orchestration import task_ownership

            # D6: every task of the cancelled run loses the right to commit.
            # Before the database write, so a retry re-checking after its own
            # write always notices this cancel (see _cancelled_meanwhile).
            task_ownership.cancel(video_id)
            outcome = "run_invalidated"
        default_repository.update_job(
            video_id,
            status="cancelled",
            current_stage="cancelled",
        )
        if cfg.TASK_MODE == "local":
            from orchestration.local_pipeline import local_pipeline

            # A job still waiting in the queue is removed and never starts; a
            # running one stops at its next stage checkpoint.
            outcome = local_pipeline.cancel(video_id)

        default_storage_logger.info(
            "Job cancelled via API",
            extra={"video_id": video_id, "previous_state": previous,
                   "queue_outcome": outcome},
        )
        return True

    def retry_job(self, video_id: str) -> JobStatusResponse | None:
        """Requeue a failed or cancelled job.

        Raises ``ValueError`` when the job is not in a retryable state.
        Returns None when the job does not exist.
        """
        job = default_repository.get_job(video_id)
        if job is None:
            return None
        if job.status not in ("failed", "cancelled"):
            raise ValueError(
                "Only failed or cancelled jobs can be retried."
            )

        from api.services.submission_service import default_submission_service

        # Ask first, change nothing on refusal: a run that is still stopping
        # must not have its job row reset underneath it.
        ready = default_submission_service.preflight(video_id)
        if not ready:
            rejection = retry_rejection(ready.reason, job)
            default_storage_logger.info(
                "Retry refused before reset",
                extra={"video_id": video_id, "reason": rejection.reason},
            )
            raise rejection

        epoch = hold = None
        if cfg.TASK_MODE == "celery":
            from orchestration import task_ownership

            # D6: claim the new run atomically BEFORE touching the job row. A
            # refused claim (a task still holds the job) changes nothing.
            epoch = task_ownership.claim(video_id, floor=_run_of(job.config_json))
            if epoch is None:
                raise retry_rejection(SUBMIT_PREVIOUS_RUN_STOPPING, job)
            hold = task_ownership.Ownership.hold(video_id, epoch)

        try:
            retry_config = _parse_json(job.config_json, {})
            if not isinstance(retry_config, dict):
                retry_config = {}
            # Keep why the previous attempt ended; only then clear it.
            retry_config = archive_attempt(job, retry_config, reason="retry")
            if epoch is not None:
                retry_config[_RUN_KEY] = epoch      # stamps every write with its run

            # Compare-and-set against the row we read: if a newer retry has
            # written since, this changes nothing.
            if not _fenced_write(
                video_id,
                job.config_json,
                epoch,
                reset_renders=True,             # same transaction as the reset
                status="queued",
                progress=0.0,
                current_stage="queued",
                stages=fresh_stages(),
                config=retry_config,
                clear_error=True,
            ):
                raise _superseded()
            _check_still_current(video_id, epoch, json.dumps(retry_config))

            result = default_submission_service.dispatch_with_reason(video_id, epoch=epoch)
            if not result:
                rejection = retry_rejection(result.reason, job)
                failed_config = dict(retry_config)
                failed_config["failure_code"] = f"dispatch_{rejection.reason}"
                failed_config["failure_recoverable"] = rejection.status_code == 503
                if not _fenced_write(
                    video_id,
                    json.dumps(retry_config),
                    epoch,
                    status="failed",
                    current_stage="queued",
                    error_message=str(rejection),
                    config=failed_config,
                ):
                    raise _superseded()
                _check_still_current(video_id, epoch, json.dumps(failed_config))
                default_storage_logger.error(
                    "Retry dispatch failed",
                    extra={"video_id": video_id, "reason": rejection.reason},
                )
                raise rejection
            default_storage_logger.info(
                "Retry queued",
                extra={"video_id": video_id,
                       "attempt": len(history_of(retry_config)) + 1},
            )

            refreshed = default_repository.get_job(video_id)
            if refreshed is None:
                return None
            return self._build_response(refreshed)
        finally:
            if hold is not None:
                hold.release()

    def set_archived(
        self, video_id: str, archived: bool
    ) -> JobStatusResponse | None:
        """Hide or restore a finished project without deleting its data."""
        job = default_repository.get_job(video_id)
        if job is None:
            return None
        if archived and job.status not in _TERMINAL_STATES:
            raise ValueError(
                "Only completed, failed, or cancelled projects can be archived."
            )
        updated = default_repository.update_job(
            video_id,
            archived=archived,
        )
        if updated is None:
            return None
        return self._build_response(updated)

    # ------------------------------------------------------------------
    # Response assembly
    # ------------------------------------------------------------------
    def _build_response(self, job: Any) -> JobStatusResponse:
        video_id = job.video_id
        artifacts = default_repository.get_artifacts(video_id)
        clips = default_repository.get_clip_candidates(video_id)
        config = _parse_json(job.config_json, {})
        if not isinstance(config, dict):
            config = {}
        attempts = history_of(config)
        config = {k: v for k, v in config.items() if k != HISTORY_KEY}

        stages = _parse_json(job.stages_json, [])
        if not isinstance(stages, list):
            stages = []
        stage_models = [
            JobStageResponse(**stage)
            for stage in stages
            if isinstance(stage, dict) and stage.get("key")
        ]

        rendered_count = sum(
            1
            for clip in clips
            if clip.render_status == "ready"
            and clip.output_path
            and Path(clip.output_path).is_file()
        )
        failed_render_count = sum(
            1 for clip in clips if clip.render_status == "failed"
        )
        thumbnail = _artifact_path(video_id, "thumbnail")
        normalized = _artifact_path(video_id, "normalized_video")
        transcript = _artifact_path(video_id, "transcript_json")

        status = job.status or "queued"
        queue = _queue_info(video_id, status, stages)
        stopping = queue is not None and queue.state == "stopping"
        progress = float(job.progress or 0.0)
        if status == "completed":
            progress = 100.0

        return JobStatusResponse(
            video_id=video_id,
            title=job.title or _default_title(job),
            status=_job_state(status),
            progress=max(0.0, min(100.0, progress)),
            current_stage=job.current_stage,
            source_type=job.source_type or "unknown",
            source_url=job.source_url,
            error_message=job.error_message,
            error_code=config.get("failure_code"),
            error_recoverable=bool(config.get("failure_recoverable", False)),
            was_normalized=bool(job.was_normalized),
            duration_seconds=job.duration_seconds,
            pipeline_duration_ms=job.pipeline_duration_ms,
            file_size_bytes=job.file_size_bytes,
            created_at=_format_dt(job.created_at),
            updated_at=_format_dt(job.updated_at),
            stages=stage_models,
            config=JobConfigResponse(**config),
            artifact_count=len(artifacts),
            clip_count=len(clips),
            rendered_count=rendered_count,
            failed_render_count=failed_render_count,
            thumbnail_url=(
                f"/api/v1/jobs/{video_id}/thumbnail" if thumbnail else None
            ),
            source_media_url=(
                f"/api/v1/jobs/{video_id}/source" if normalized else None
            ),
            transcript_url=(
                f"/api/v1/jobs/{video_id}/transcript" if transcript else None
            ),
            download_url=(
                f"/api/v1/jobs/{video_id}/download"
                if rendered_count > 0
                else None
            ),
            can_cancel=status not in _NON_CANCELLABLE_STATES,
            can_retry=status in ("failed", "cancelled") and not stopping,
            archived=bool(getattr(job, "archived", False)),
            queue=queue,
            attempts=[JobAttemptResponse(**_attempt_fields(a)) for a in attempts],
        )


def _queue_info(video_id: str, status: str, stages: list | None = None) -> JobQueueResponse | None:
    """Live queue position (local mode). None when not waiting or running.

    A cancelled job whose stage is still finishing reports ``stopping`` so the
    UI can explain why an immediate retry is refused."""
    if cfg.TASK_MODE != "local":
        if status in _TERMINAL_STATES:
            return None
        # Celery: the status names the next stage as soon as it is queued, so a
        # job waiting for the single media worker read "Rendering" for 35-50 min
        # (cycle 5). Only a stage a worker actually started is running.
        running = any(isinstance(s, dict) and s.get("status") == "running" for s in stages or [])
        return JobQueueResponse(state="running" if running else "waiting", position=None, ahead=None,
                                workers=None, running=None, waiting=None)
    from orchestration.local_pipeline import local_pipeline

    state = local_pipeline.queue_state(video_id)
    if state is None:
        return None
    return JobQueueResponse(state=state.state, position=state.position, ahead=state.ahead,
                            workers=state.workers, running=state.running, waiting=state.waiting)


def _attempt_fields(entry: dict) -> dict:
    allowed = JobAttemptResponse.model_fields
    return {k: v for k, v in entry.items() if k in allowed}


def _default_title(job: Any) -> str | None:
    source = job.source_url
    if not source:
        return None
    if job.source_type == "local":
        return Path(str(source)).stem or None
    return str(source)


default_job_service = JobService()
