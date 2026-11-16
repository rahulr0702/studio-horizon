"""
infrastructure/lifecycle/job_tracker.py

Persistent job lifecycle tracking for the STUDIO-Horizon pipeline.

Tracks each processing run through its full lifecycle:

  queued → downloading → normalizing → transcribing →
  clip_detecting → rendering → exporting → completed | failed

This is the foundation for:
  - FastAPI endpoints (GET /jobs/{id}, GET /jobs)
  - Queue workers (Celery task → job status updates)
  - Distributed processing (worker reports status to shared DB)
  - Autoscaling (pending job count → scale workers)

Job state is persisted in the database via the Repository.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

from ..config import InfrastructureConfig, default_infra_config
from ..database.repository import Repository
from ..observability.storage_logger import StorageLogger, default_storage_logger


# ── Valid state transitions ─────────────────────────────────────────────

# All valid job states
JOB_STATE_QUEUED = "queued"
JOB_STATE_DOWNLOADING = "downloading"
JOB_STATE_NORMALIZING = "normalizing"
JOB_STATE_TRANSCRIBING = "transcribing"
JOB_STATE_ANALYZING = "analyzing"
JOB_STATE_CLIP_DETECTING = "clip_detecting"
JOB_STATE_RENDERING = "rendering"
JOB_STATE_EXPORTING = "exporting"
JOB_STATE_COMPLETED = "completed"
JOB_STATE_FAILED = "failed"
JOB_STATE_CANCELLED = "cancelled"

VALID_STATES = {
    JOB_STATE_QUEUED,
    JOB_STATE_DOWNLOADING,
    JOB_STATE_NORMALIZING,
    JOB_STATE_TRANSCRIBING,
    JOB_STATE_ANALYZING,
    JOB_STATE_CLIP_DETECTING,
    JOB_STATE_RENDERING,
    JOB_STATE_EXPORTING,
    JOB_STATE_COMPLETED,
    JOB_STATE_FAILED,
    JOB_STATE_CANCELLED,
}

# Allowed transitions (current → set of next states)
ALLOWED_TRANSITIONS: dict[str, set[str]] = {
    JOB_STATE_QUEUED: {
        JOB_STATE_DOWNLOADING, JOB_STATE_FAILED, JOB_STATE_CANCELLED,
    },
    JOB_STATE_DOWNLOADING: {
        JOB_STATE_NORMALIZING, JOB_STATE_TRANSCRIBING,
        JOB_STATE_FAILED, JOB_STATE_CANCELLED,
    },
    JOB_STATE_NORMALIZING: {
        JOB_STATE_TRANSCRIBING, JOB_STATE_FAILED, JOB_STATE_CANCELLED,
    },
    JOB_STATE_TRANSCRIBING: {
        JOB_STATE_ANALYZING, JOB_STATE_CLIP_DETECTING,
        JOB_STATE_COMPLETED, JOB_STATE_FAILED, JOB_STATE_CANCELLED,
    },
    JOB_STATE_ANALYZING: {
        JOB_STATE_CLIP_DETECTING, JOB_STATE_FAILED, JOB_STATE_CANCELLED,
    },
    JOB_STATE_CLIP_DETECTING: {
        JOB_STATE_RENDERING, JOB_STATE_COMPLETED,
        JOB_STATE_FAILED, JOB_STATE_CANCELLED,
    },
    JOB_STATE_RENDERING: {
        JOB_STATE_EXPORTING, JOB_STATE_FAILED, JOB_STATE_CANCELLED,
    },
    JOB_STATE_EXPORTING: {
        JOB_STATE_COMPLETED, JOB_STATE_FAILED, JOB_STATE_CANCELLED,
    },
    JOB_STATE_COMPLETED: set(),
    JOB_STATE_FAILED: set(),
    JOB_STATE_CANCELLED: set(),
}


class JobTracker:
    """
    Persistent job lifecycle manager.

    Wraps Repository with state-machine validation and structured logging.

    Usage:
        tracker = JobTracker()
        tracker.create("abc123", "youtube", "https://...")
        tracker.transition("abc123", "downloading")
        tracker.transition("abc123", "normalizing")
        ...
        tracker.complete("abc123")
    """

    def __init__(
        self,
        config: InfrastructureConfig = default_infra_config,
        repo: Optional[Repository] = None,
        logger: StorageLogger = default_storage_logger,
    ) -> None:
        self._config = config
        self._repo = repo or Repository(config=config, logger=logger)
        self._logger = logger

    def create(
        self,
        video_id: str,
        source_type: str,
        source_url: Optional[str] = None,
        content_hash: Optional[str] = None,
        title: Optional[str] = None,
        config: Optional[dict[str, Any]] = None,
        stages: Optional[list[dict[str, Any]]] = None,
        owner_id: Optional[str] = None,
    ) -> Any:
        """
        Create a new job in the database.

        Returns the MediaJob ORM instance. If a job with this video_id
        already exists, returns the existing job.
        """
        existing = self._repo.get_job(video_id)
        if existing is not None:
            self._logger.job_reused(video_id=video_id)
            return existing

        return self._repo.create_job(
            video_id=video_id,
            source_type=source_type,
            source_url=source_url,
            content_hash=content_hash,
            status=JOB_STATE_QUEUED,
            title=title,
            config=config,
            stages=stages,
            owner_id=owner_id,
        )

    def update(self, video_id: str, **fields: Any) -> Any:
        """Update persisted job fields without state-machine validation."""
        return self._repo.update_job(video_id, **fields)

    def transition(
        self,
        video_id: str,
        new_status: str,
        error: Optional[str] = None,
        **extra_fields: Any,
    ) -> bool:
        """
        Transition a job to a new state.

        Validates the transition against ALLOWED_TRANSITIONS.
        Returns True on success, False if transition is invalid or job
        doesn't exist.
        """
        job = self._repo.get_job(video_id)
        if job is None:
            self._logger.error(f"Job not found: {video_id}")
            return False

        current = job.status

        # Cancellation is terminal. Retrying a cancelled job is an explicit
        # repository update in the retry endpoint, not a worker transition.
        if current == JOB_STATE_CANCELLED:
            self._logger.warning(
                f"Ignoring transition from cancelled job {video_id[:12]}... "
                f"to {new_status}"
            )
            return False

        # Allow completed/failed to be set from any non-cancelled state.
        # Otherwise validate.
        if new_status not in VALID_STATES:
            self._logger.error(
                f"Invalid state {new_status!r} for job {video_id[:12]}..."
            )
            return False

        allowed = ALLOWED_TRANSITIONS.get(current, set())
        # Re-entering the current state is not an error: the local coordinator
        # marks a stage before the stage task does. The update still applies
        # (progress and other fields), without a misleading ERROR log line.
        if new_status != current and new_status not in allowed and new_status not in (
            JOB_STATE_COMPLETED, JOB_STATE_FAILED
        ):
            self._logger.error(
                f"Invalid transition: {current} → {new_status} "
                f"for job {video_id[:12]}..."
            )
            return False

        updated = self._repo.update_job_status(
            video_id=video_id,
            status=new_status,
            error_message=error,
            guard_cancelled=True,
            **extra_fields,
        )

        return updated is not None

    def complete(
        self,
        video_id: str,
        duration_seconds: Optional[float] = None,
        pipeline_duration_ms: Optional[float] = None,
        was_normalized: Optional[bool] = None,
        file_size_bytes: Optional[int] = None,
    ) -> bool:
        """Transition a job to completed with final metrics."""
        return self.transition(
            video_id,
            JOB_STATE_COMPLETED,
            duration_seconds=duration_seconds,
            pipeline_duration_ms=pipeline_duration_ms,
            was_normalized=was_normalized,
            file_size_bytes=file_size_bytes,
        )

    def fail(
        self,
        video_id: str,
        error: str,
    ) -> bool:
        """Transition a job to failed with an error message."""
        return self.transition(video_id, JOB_STATE_FAILED, error=error)

    def get(self, video_id: str) -> Optional[Any]:
        """Get a job by video_id."""
        return self._repo.get_job(video_id)

    def is_cancelled(self, video_id: str) -> bool:
        """Return whether the persisted job is currently cancelled."""
        job = self.get(video_id)
        return bool(job and job.status == JOB_STATE_CANCELLED)

    def list(
        self,
        status: Optional[str] = None,
        source_type: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
        include_archived: bool = False,
    ) -> list[Any]:
        """List jobs with optional filters."""
        return self._repo.list_jobs(
            status=status,
            source_type=source_type,
            limit=limit,
            offset=offset,
            include_archived=include_archived,
        )

    def delete(self, video_id: str) -> bool:
        """Delete a job and all related records."""
        return self._repo.delete_job(video_id)

    def register_artifact(
        self,
        video_id: str,
        artifact_type: str,
        file_path: str,
        file_size_bytes: Optional[int] = None,
        sha256_hash: Optional[str] = None,
        mime_type: Optional[str] = None,
    ) -> Any:
        """Register a pipeline artifact for the job."""
        return self._repo.register_artifact(
            video_id=video_id,
            artifact_type=artifact_type,
            file_path=file_path,
            file_size_bytes=file_size_bytes,
            sha256_hash=sha256_hash,
            mime_type=mime_type,
        )

    def save_clip_candidates(
        self,
        video_id: str,
        clips: list[dict],
        job_id: Optional[str] = None,
    ) -> int:
        """Persist clip candidates."""
        return self._repo.save_clip_candidates(
            video_id=video_id,
            clips=clips,
            job_id=job_id,
        )

    def replace_clip_candidates(
        self,
        video_id: str,
        clips: list[dict],
        job_id: Optional[str] = None,
    ) -> int:
        """Atomically replace the persisted clip candidate set."""
        return self._repo.replace_clip_candidates(
            video_id=video_id,
            clips=clips,
            job_id=job_id,
        )

    def get_clip_candidates(
        self, video_id: str, limit: int = 50
    ) -> list[Any]:
        """Retrieve clip candidates for a video."""
        return self._repo.get_clip_candidates(video_id=video_id, limit=limit)

    def complete_job_stage(
        self,
        video_id: str,
        stage: str,
        success: bool,
        error: str | None = None,
        metrics: dict[str, Any] | None = None,
    ) -> bool:
        """
        Mark a pipeline stage as completed or failed.

        On success: logs completion with stage metrics.
        On failure: transitions job to failed state.

        This does not automatically advance the job state machine —
        callers should use transition() separately to move to the
        next pipeline stage when appropriate.
        """
        if success:
            self._logger.info(
                f"Pipeline stage completed",
                extra={
                    "video_id": video_id,
                    "stage": stage,
                    "success": True,
                    "metrics": metrics or {},
                },
            )
            return True

        return self.fail(video_id, error or f"Stage {stage} failed")


# Module-level default
default_job_tracker = JobTracker()
