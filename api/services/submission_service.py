"""Job submission service.

Creates persisted jobs and dispatches the first pipeline stage. Local mode
uses the in-process coordinator; Celery mode uses the configured broker.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from api.schemas.jobs import JobCreateResponse, JobState
from infrastructure.config import default_infra_config as cfg
from infrastructure.fingerprint.media_fingerprinter import default_fingerprinter
from infrastructure.lifecycle.job_tracker import default_job_tracker
from infrastructure.observability.storage_logger import default_storage_logger
from orchestration.local_pipeline import fresh_stages


DEFAULT_CONFIG: dict[str, Any] = {
    "clip_count": cfg.DEFAULT_CLIP_COUNT,
    "profile": cfg.DEFAULT_EXPORT_PROFILE,
    "caption_style": cfg.DEFAULT_CAPTION_STYLE,
    "direction": "",
    "extract_audio": True,
}

_TERMINAL_JOB_STATES = {"completed", "failed", "cancelled"}
_ACTIVE_JOB_STATES = {
    "processing",
    "downloading",
    "normalizing",
    "transcribing",
    "analyzing",
    "clip_detecting",
    "rendering",
    "exporting",
}
def _epoch_headers(epoch: int | None) -> dict:
    """Celery header carrying the run (D6), when ownership is active."""
    from orchestration import task_ownership

    if epoch is None or task_ownership.client() is None:
        return {}
    return {task_ownership.EPOCH_HEADER: epoch}


_DISPATCH_FAILURE_MESSAGE = (
    "Job saved, but it could not be queued. Check that a worker and broker "
    "are available, then retry."
)


class LocalPathRejected(PermissionError):
    """A server-side path submission was refused by policy."""


def resolve_local_import(file_path: str) -> Path:
    """Return the safe, resolved path for a server-side import, or raise.

    Server-path submission is an arbitrary-file-read primitive, so it is off
    unless ``HORIZON_ALLOW_LOCAL_PATH_SUBMISSION`` is set, and even then the
    *resolved* path (symlinks followed) must live inside ``LOCAL_IMPORT_DIR``
    and carry an allowed video extension.
    """
    if not cfg.ALLOW_LOCAL_PATH_SUBMISSION:
        raise LocalPathRejected(
            "Submitting a server file path is disabled. Upload the video instead."
        )
    raw = (file_path or "").strip()
    if not raw or "\x00" in raw:
        raise LocalPathRejected("A valid file path is required.")

    import_dir = Path(cfg.LOCAL_IMPORT_DIR).resolve()
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = import_dir / candidate
    try:
        resolved = candidate.resolve()
        resolved.relative_to(import_dir)
    except (OSError, ValueError, RuntimeError) as exc:
        raise LocalPathRejected(
            "The file must be inside the configured import directory."
        ) from exc

    if resolved.suffix.lower() not in cfg.ALLOWED_UPLOAD_EXTENSIONS:
        raise LocalPathRejected(
            "Unsupported file type. Allowed: "
            + ", ".join(cfg.ALLOWED_UPLOAD_EXTENSIONS)
        )
    return resolved


class SubmissionService:
    """Create jobs and dispatch the first pipeline stage."""

    def submit_youtube(
        self,
        url: str,
        extract_audio: bool = True,
        *,
        title: str | None = None,
        clip_count: int | None = None,
        profile: str | None = None,
        caption_style: str | None = None,
        direction: str | None = None,
        owner_id: str | None = None,
    ) -> JobCreateResponse:
        cfg.ensure_directories()

        from services.video_acquisition.validators.url_validator import classify_url

        validation = classify_url(url)
        canonical_url = validation.normalised_url or url
        # Every submission is an independent project with a random id, even
        # for the same URL and the same user: nothing is shared or reopened.
        # The source identity is kept for future (row-free) cache reuse.
        video_id = uuid.uuid4().hex
        source_key = (
            default_fingerprinter.canonical_video_id(canonical_url)
            or default_fingerprinter.fingerprint_url(canonical_url)
        )

        config = self._build_config(
            clip_count=clip_count,
            profile=profile,
            caption_style=caption_style,
            direction=direction,
            extract_audio=extract_audio,
        )
        job = self._create_project(
            video_id=video_id,
            source_type="youtube",
            source_url=canonical_url,
            title=title,
            config=config,
            owner_id=owner_id,
            content_hash=source_key,
        )

        if validation.is_valid:
            message = self._queue_job(
                video_id,
                success_message="YouTube video queued for processing",
            )
            job = default_job_tracker.get(video_id) or job
        else:
            message = (
                "Job saved, but the YouTube URL is not valid. "
                f"{validation.error or 'Check the URL and retry.'}"
            )

        return JobCreateResponse(
            job_id=video_id,
            status=JobState(job.status) if job.status else JobState.QUEUED,
            message=message,
            api_url=f"/api/v1/jobs/{video_id}",
        )

    def submit_local(
        self,
        file_path: str,
        extract_audio: bool = True,
        *,
        title: str | None = None,
        clip_count: int | None = None,
        profile: str | None = None,
        caption_style: str | None = None,
        direction: str | None = None,
        owner_id: str | None = None,
    ) -> JobCreateResponse:
        local_path = resolve_local_import(file_path)
        file_path = str(local_path)
        cfg.ensure_directories()

        video_id = uuid.uuid4().hex
        source_key = (
            default_fingerprinter.fingerprint_file(local_path, fast=True)
            if local_path.is_file()
            else None
        )

        config = self._build_config(
            clip_count=clip_count,
            profile=profile,
            caption_style=caption_style,
            direction=direction,
            extract_audio=extract_audio,
        )
        job = self._create_project(
            video_id=video_id,
            source_type="local",
            source_url=file_path,
            title=title or (local_path.stem if local_path.name else None),
            config=config,
            owner_id=owner_id,
            content_hash=source_key,
        )

        if local_path.is_file():
            message = self._queue_job(
                video_id,
                success_message="Video queued for processing",
            )
            job = default_job_tracker.get(video_id) or job
        else:
            message = "Job saved, but the local file does not exist."

        return JobCreateResponse(
            job_id=video_id,
            status=JobState(job.status) if job.status else JobState.QUEUED,
            message=message,
            api_url=f"/api/v1/jobs/{video_id}",
        )

    def submit_upload(
        self,
        file_path: Path,
        *,
        title: str | None = None,
        clip_count: int | None = None,
        profile: str | None = None,
        caption_style: str | None = None,
        direction: str | None = None,
        extract_audio: bool = True,
        owner_id: str | None = None,
    ) -> JobCreateResponse:
        """Register a saved upload as a fresh project.

        Uploads intentionally get a unique job id. Two projects created from
        the same file may use different clip settings, and one should not
        overwrite the other's edits or renders.
        """
        cfg.ensure_directories()
        video_id = uuid.uuid4().hex
        config = self._build_config(
            clip_count=clip_count,
            profile=profile,
            caption_style=caption_style,
            direction=direction,
            extract_audio=extract_audio,
        )
        display_title = (title or file_path.stem).strip()[:200] or file_path.stem
        job = self._create_project(
            video_id=video_id,
            source_type="local",
            source_url=str(file_path.resolve()),
            title=display_title,
            config=config,
            owner_id=owner_id,
        )
        self._record_upload_usage(video_id, file_path)
        message = self._queue_job(
            video_id,
            success_message="Video queued for processing",
        )
        job = default_job_tracker.get(video_id) or job
        return JobCreateResponse(
            job_id=video_id,
            status=JobState(job.status) if job.status else JobState.QUEUED,
            message=message,
            api_url=f"/api/v1/jobs/{video_id}",
        )

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------
    def dispatch(self, video_id: str) -> bool:
        return bool(self.dispatch_with_reason(video_id))

    def dispatch_with_reason(self, video_id: str, *, epoch: int | None = None):
        """Queue a job; the result is truthy on success, else carries a reason.

        Celery: ``epoch`` is the run claimed by a retry; a new submission claims
        its own here. A refused claim (a task still holds the job) changes
        nothing and is reported as "previous run still stopping".
        """
        from orchestration.local_pipeline import (
            SUBMIT_BROKER_UNAVAILABLE,
            SUBMIT_PREVIOUS_RUN_STOPPING,
            SubmitResult,
        )

        if cfg.TASK_MODE == "local":
            from orchestration.local_pipeline import local_pipeline

            return local_pipeline.submit(video_id)
        if epoch is not None:                    # the retry holds (and ends) the claim
            ok = self._dispatch_celery(video_id, epoch=epoch)
        else:
            from orchestration import task_ownership

            epoch = task_ownership.claim(video_id)
            if epoch is None:
                return SubmitResult(False, SUBMIT_PREVIOUS_RUN_STOPPING)
            hold = task_ownership.Ownership.hold(video_id, epoch)
            try:
                ok = self._dispatch_celery(video_id, epoch=epoch)
            finally:
                hold.release()
        return SubmitResult(True) if ok else SubmitResult(False, SUBMIT_BROKER_UNAVAILABLE)

    def preflight(self, video_id: str):
        """Whether a (re)submission can be accepted now, without side effects
        on the job row. Celery mode cannot know queue state, so it says yes."""
        from orchestration.local_pipeline import SubmitResult

        if cfg.TASK_MODE == "local":
            from orchestration.local_pipeline import local_pipeline

            return local_pipeline.preflight(video_id)
        # Celery: the atomic claim (task_ownership.claim) refuses while a task
        # still holds the job, before anything is written.
        return SubmitResult(True)

    def _queue_job(self, video_id: str, *, success_message: str) -> str:
        """Dispatch a job and return a message that reflects the real result."""
        if self.dispatch(video_id):
            return success_message

        # A duplicate local submission can return False while the existing
        # worker is still active. That is not a dispatch failure.
        if cfg.TASK_MODE == "local":
            from orchestration.local_pipeline import local_pipeline

            if local_pipeline.is_active(video_id):
                return "Job is already processing"

        job = default_job_tracker.get(video_id)
        if job is not None and job.status in _ACTIVE_JOB_STATES:
            return "Job is already processing"

        if default_job_tracker.fail(video_id, _DISPATCH_FAILURE_MESSAGE):
            default_job_tracker.update(video_id, current_stage="failed")
        default_storage_logger.error(
            "Job dispatch failed - job not queued",
            extra={"video_id": video_id, "task_mode": cfg.TASK_MODE},
        )
        return _DISPATCH_FAILURE_MESSAGE

    def _dispatch_celery(self, video_id: str, *, epoch: int | None = None) -> bool:
        job = default_job_tracker.get(video_id)
        if job is None:
            return False

        config = _load_job_config(job)
        extract_audio = config.get("extract_audio", True)
        if not isinstance(extract_audio, bool):
            extract_audio = bool(extract_audio)

        try:
            from orchestration.celery_app import default_celery_app

            default_celery_app.send_task(
                "orchestration.tasks.acquisition.acquire",
                args=[video_id],
                kwargs={
                    "source_url": job.source_url,
                    "source_type": job.source_type,
                    "local_file_path": (
                        job.source_url if job.source_type == "local" else None
                    ),
                    "extract_audio": extract_audio,
                },
                headers=_epoch_headers(epoch),
                retry=False,
            )
        except Exception as exc:
            default_storage_logger.info(
                "Celery dispatch failed - broker unavailable",
                extra={
                    "video_id": video_id,
                    "error": str(exc)[:200],
                    "source_type": job.source_type,
                },
            )
            return False

        # Dispatch already succeeded. A metadata write failure must not turn a
        # genuinely queued job into a false failure response.
        config["dispatched"] = True
        try:
            default_job_tracker.update(video_id, config=config)
        except Exception as exc:
            default_storage_logger.warning(
                "Celery dispatch metadata update failed",
                extra={
                    "video_id": video_id,
                    "error": str(exc)[:200],
                },
            )
        return True

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _record_upload_usage(video_id: str, file_path: Path) -> None:
        """Record stored upload size for the job's owner (idempotent).

        A failure here is logged, never surfaced: it may under-count usage,
        but it must not fail an upload that was stored successfully.
        """
        try:
            from infrastructure.database.repository import default_repository
            from infrastructure.usage import UsageRepository

            size = file_path.stat().st_size
            UsageRepository(default_repository.engine).record_upload(video_id, size)
        except Exception as exc:  # noqa: BLE001
            default_storage_logger.error(
                "Upload usage recording failed",
                extra={"video_id": video_id, "error": str(exc)[:200]},
            )

    def _create_project(
        self,
        *,
        video_id: str,
        source_type: str,
        source_url: str,
        title: str | None,
        config: dict[str, Any],
        owner_id: str | None,
        content_hash: str | None = None,
    ) -> Any:
        """Create a brand-new project. Never reopens or overwrites a row."""
        if default_job_tracker.get(video_id) is not None:
            # uuid4 collisions are practically impossible; refuse rather than
            # touch someone else's project.
            raise RuntimeError("Project id collision; please resubmit.")
        return default_job_tracker.create(
            video_id=video_id,
            source_type=source_type,
            source_url=source_url,
            content_hash=content_hash,
            title=title,
            config=config,
            stages=fresh_stages(),
            owner_id=owner_id,
        )

    @staticmethod
    def _build_config(
        *,
        clip_count: int | None,
        profile: str | None,
        caption_style: str | None,
        direction: str | None,
        extract_audio: bool,
    ) -> dict[str, Any]:
        from services.video_rendering_engine.profiles.registry import (
            default_profile_registry,
        )

        allowed_profiles = set(default_profile_registry.list_names())
        allowed_styles = {"default", "tiktok", "youtube_shorts", "instagram", "none"}
        chosen_profile = profile if profile in allowed_profiles else cfg.DEFAULT_EXPORT_PROFILE
        chosen_style = caption_style if caption_style in allowed_styles else cfg.DEFAULT_CAPTION_STYLE
        try:
            chosen_count = int(
                clip_count if clip_count is not None else cfg.DEFAULT_CLIP_COUNT
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("clip_count must be a whole number") from exc
        if not 1 <= chosen_count <= cfg.MAX_CLIP_COUNT:
            raise ValueError(
                f"clip_count must be between 1 and {cfg.MAX_CLIP_COUNT}"
            )
        clean_direction = " ".join(str(direction or "").split())[:500]
        return {
            "clip_count": chosen_count,
            "profile": chosen_profile,
            "caption_style": chosen_style,
            "direction": clean_direction,
            "extract_audio": bool(extract_audio),
        }


default_submission_service = SubmissionService()


def _load_job_config(job: Any) -> dict[str, Any]:
    import json

    raw = getattr(job, "config_json", None)
    if not raw:
        return {}
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}
    except (TypeError, ValueError):
        return {}
