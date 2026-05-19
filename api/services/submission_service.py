"""
api/services/submission_service.py

Submission service — handles job creation and task dispatch.

Provides:
  - submit_youtube_job: create job + dispatch acquisition task
  - submit_local_job: create job + dispatch acquisition task
  - submit_render_job: create job + dispatch rendering task (future)

All submission methods:
  1. Generate deterministic video_id from URL/fingerprint
  2. Create job record in database
  3. Record Celery task asynchronously
  4. Return job_id immediately (never blocks)
"""

from __future__ import annotations

from api.schemas.jobs import JobCreateResponse, JobState
from infrastructure.config import default_infra_config as cfg
from infrastructure.fingerprint.media_fingerprinter import (
    default_fingerprinter,
)
from infrastructure.lifecycle.job_tracker import default_job_tracker
from infrastructure.observability.storage_logger import (
    default_storage_logger,
)


class SubmissionService:
    """
    Handles job submission workflow.

    This service orchestrates:
      1. URL normalization and fingerprinting
      2. Job creation in database
      3. Celery task dispatch (non-blocking)
      4. Response assembly
    """

    def submit_youtube(
        self,
        url: str,
        extract_audio: bool = True,
    ) -> JobCreateResponse:
        cfg.ensure_directories()

        canonical_url = default_fingerprinter.normalize_url(url)
        if canonical_url is None:
            canonical_url = url

        video_id = default_fingerprinter.canonical_video_id(url)
        if video_id is None:
            video_id = default_fingerprinter.fingerprint_url(canonical_url) or str(hash(canonical_url))

        job = default_job_tracker.create(
            video_id=video_id,
            source_type="youtube",
            source_url=canonical_url,
        )

        default_storage_logger.info(
            "Job submitted via API",
            extra={
                "video_id": video_id,
                "source_type": "youtube",
                "source_url": canonical_url,
            },
        )

        _try_dispatch_task(
            video_id=video_id,
            source_url=canonical_url,
            source_type="youtube",
            extract_audio=extract_audio,
        )

        return JobCreateResponse(
            job_id=video_id,
            status=JobState(job.status) if job.status else JobState.QUEUED,
            message="YouTube job queued successfully",
            api_url=f"/api/v1/jobs/{video_id}",
        )

    def submit_local(
        self,
        file_path: str,
        extract_audio: bool = True,
    ) -> JobCreateResponse:
        cfg.ensure_directories()

        from pathlib import Path
        local_path = Path(file_path)

        if local_path.exists():
            video_id = default_fingerprinter.fingerprint_file(
                local_path, fast=True
            ) or str(hash(file_path))
        else:
            video_id = default_fingerprinter.fingerprint_url(file_path) or str(hash(file_path))

        job = default_job_tracker.create(
            video_id=video_id,
            source_type="local",
            source_url=file_path,
        )

        default_storage_logger.info(
            "Local job submitted via API",
            extra={
                "video_id": video_id,
                "source_type": "local",
                "file_path": file_path,
            },
        )

        _try_dispatch_task(
            video_id=video_id,
            source_type="local",
            local_file_path=file_path,
            extract_audio=extract_audio,
        )

        return JobCreateResponse(
            job_id=video_id,
            status=JobState(job.status) if job.status else JobState.QUEUED,
            message="Local job queued successfully",
            api_url=f"/api/v1/jobs/{video_id}",
        )


def _try_dispatch_task(
    video_id: str,
    source_type: str,
    source_url: str | None = None,
    local_file_path: str | None = None,
    extract_audio: bool = True,
) -> None:
    """
    Attempt to dispatch the acquisition task to Celery.

    This is best-effort — if the broker is unreachable, the job remains
    queued and task dispatch can be retried later via a management command.
    """
    try:
        import kombu
        from orchestration.celery_app import default_celery_app

        broker_url = default_celery_app.conf.broker_url

        # Quick broker check with short socket timeout
        conn = kombu.Connection(
            broker_url,
            connect_timeout=2.0,
            transport_options={"max_retries": 0},
        )
        conn.ensure_connection(max_retries=0, timeout=2.0)

        default_celery_app.send_task(
            "orchestration.tasks.acquisition.acquire",
            args=[video_id],
            kwargs={
                "source_url": source_url,
                "source_type": source_type,
                "local_file_path": local_file_path,
                "extract_audio": extract_audio,
            },
            retry=False,
        )
    except Exception as exc:
        default_storage_logger.info(
            "Task dispatch deferred — broker not available",
            extra={
                "video_id": video_id,
                "error": str(exc)[:100],
                "source_type": source_type,
            },
        )


default_submission_service = SubmissionService()
