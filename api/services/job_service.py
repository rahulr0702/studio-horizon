"""
api/services/job_service.py

Job service — business logic for job CRUD and status operations.
"""

from __future__ import annotations

from api.schemas.jobs import JobListQuery, JobListResponse, JobState
from api.schemas.jobs import JobStatusResponse
from infrastructure.database.repository import default_repository
from infrastructure.lifecycle.job_tracker import default_job_tracker
from infrastructure.observability.storage_logger import (
    default_storage_logger,
)


class JobService:
    """
    Business logic for job operations.

    Wraps the infrastructure layer with API-specific concerns:
      - Response formatting
      - Error mapping
      - Authorization (future)
    """

    def get_job_status(self, video_id: str) -> JobStatusResponse | None:
        job = default_job_tracker.get(video_id)
        if job is None:
            return None

        artifacts = default_repository.get_artifacts(video_id)
        clips = default_repository.get_clip_candidates(video_id)

        return JobStatusResponse(
            video_id=job.video_id,
            status=JobState(job.status) if job.status else JobState.QUEUED,
            source_type=job.source_type or "unknown",
            source_url=job.source_url,
            error_message=job.error_message,
            was_normalized=job.was_normalized or False,
            duration_seconds=job.duration_seconds,
            pipeline_duration_ms=job.pipeline_duration_ms,
            file_size_bytes=job.file_size_bytes,
            created_at=_format_dt(job.created_at),
            updated_at=_format_dt(job.updated_at),
            artifact_count=len(artifacts),
            clip_count=len(clips),
        )

    def list_jobs(self, query: JobListQuery) -> JobListResponse:
        status_filter = query.status.value if query.status else None
        source_type_filter = query.source_type if query.source_type else None

        jobs = default_repository.list_jobs(
            limit=query.limit,
            offset=query.offset,
            status=status_filter,
            source_type=source_type_filter,
        )

        total = len(jobs)

        return JobListResponse(
            jobs=[JobStatusResponse(
                video_id=j.video_id,
                status=JobState(j.status) if j.status else JobState.QUEUED,
                source_type=j.source_type or "unknown",
                source_url=j.source_url,
                error_message=j.error_message,
                was_normalized=j.was_normalized or False,
                duration_seconds=j.duration_seconds,
                pipeline_duration_ms=j.pipeline_duration_ms,
                file_size_bytes=j.file_size_bytes,
                created_at=_format_dt(j.created_at),
                updated_at=_format_dt(j.updated_at),
                artifact_count=0,
                clip_count=0,
            ) for j in jobs],
            total=total,
            limit=query.limit,
            offset=query.offset,
        )

    def cancel_job(self, video_id: str) -> bool:
        job = default_job_tracker.get(video_id)
        if job is None:
            return False

        if job.status in ("queued", "processing"):
            default_job_tracker.transition(video_id, "cancelled")
            default_storage_logger.info(
                "Job cancelled via API",
                extra={"video_id": video_id, "previous_state": job.status},
            )
            return True

        return False


def _format_dt(dt: Any) -> str | None:
    if dt is None:
        return None
    if hasattr(dt, "isoformat"):
        return dt.isoformat()
    return str(dt)


default_job_service = JobService()
