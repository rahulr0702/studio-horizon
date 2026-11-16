"""
api/routers/jobs.py

Job management endpoints for ReelIQ.

Endpoints:
  POST   /api/v1/jobs                    - Submit a YouTube/local job
  POST   /api/v1/jobs/upload             - Upload a video file
  GET    /api/v1/jobs                    - List jobs
  GET    /api/v1/jobs/{video_id}         - Enriched job status
  GET    /api/v1/jobs/{video_id}/source  - Source video preview (Range)
  GET    /api/v1/jobs/{video_id}/thumbnail
  GET    /api/v1/jobs/{video_id}/transcript
  GET    /api/v1/jobs/{video_id}/download - ZIP of ready clips
  POST   /api/v1/jobs/{video_id}/retry
  DELETE /api/v1/jobs/{video_id}         - Cancel
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import uuid
import zipfile
from pathlib import Path

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from api.schemas.jobs import (
    JobCreateRequest,
    JobCreateResponse,
    JobListQuery,
    JobListResponse,
    JobStatusResponse,
    TranscriptResponse,
)
from api.dependencies.auth import get_current_user
from api.dependencies.ownership import get_owned_job
from api.services.job_service import RetryRejected, default_job_service
from api.services.media_service import media_response
from api.services.submission_service import (
    LocalPathRejected,
    default_submission_service,
)
from infrastructure.config import default_infra_config as cfg
from infrastructure.database.models import MediaJob, User
from infrastructure.database.repository import default_repository

from ..versioning import v1_router

jobs_router = v1_router(tags=["Jobs"])


# ---------------------------------------------------------------------------
# Submission
# ---------------------------------------------------------------------------
@jobs_router.post(
    "/jobs",
    response_model=JobCreateResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Submit a new processing job",
)
async def submit_job(
    request: JobCreateRequest, user: User = Depends(get_current_user)
) -> JobCreateResponse:
    """Submit a media processing job from a YouTube URL or local path."""
    if request.source_type == "youtube":
        return default_submission_service.submit_youtube(
            owner_id=user.id,
            url=request.source_url or "",
            extract_audio=request.extract_audio,
            title=request.title,
            clip_count=request.clip_count,
            profile=request.profile,
            caption_style=request.caption_style,
            direction=request.direction,
        )
    # Server-path imports read the host filesystem: administrators only, and
    # still subject to HORIZON_ALLOW_LOCAL_PATH_SUBMISSION + LOCAL_IMPORT_DIR.
    if not user.is_admin:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Submitting a server file path requires an administrator. "
            "Upload the video instead.",
        )
    try:
        return default_submission_service.submit_local(
            owner_id=user.id,
            file_path=request.local_file_path or "",
            extract_audio=request.extract_audio,
            title=request.title,
            clip_count=request.clip_count,
            profile=request.profile,
            caption_style=request.caption_style,
            direction=request.direction,
        )
    except LocalPathRejected as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)
        ) from exc


@jobs_router.post(
    "/jobs/upload",
    response_model=JobCreateResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a video file and start processing",
)
async def upload_job(
    file: UploadFile = File(...),
    title: str | None = Form(None),
    clip_count: int | None = Form(None),
    profile: str | None = Form(None),
    caption_style: str | None = Form(None),
    direction: str | None = Form(None),
    extract_audio: bool = Form(True),
    user: User = Depends(get_current_user),
) -> JobCreateResponse:
    """Stream an upload to disk, then queue it through the real pipeline.

    The extension is validated up front; FFprobe performs the real media
    validation in the acquisition stage.
    """
    if clip_count is not None and not (
        1 <= clip_count <= cfg.MAX_CLIP_COUNT
    ):
        raise HTTPException(
            status_code=422,
            detail=(
                f"clip_count must be between 1 and {cfg.MAX_CLIP_COUNT}; "
                "the detector does not silently reduce a larger request."
            ),
        )

    original_name = file.filename or "video"
    extension = Path(original_name).suffix.lower()
    if extension not in cfg.ALLOWED_UPLOAD_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(
                "Unsupported file type. Allowed: "
                + ", ".join(cfg.ALLOWED_UPLOAD_EXTENSIONS)
            ),
        )

    content_type = (file.content_type or "").lower()
    if content_type and not (
        content_type.startswith("video/")
        or content_type == "application/octet-stream"
    ):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Upload a video file, not this content type.",
        )

    cfg.ensure_directories()
    upload_dir = cfg.RAW_MEDIA_DIR / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    destination = upload_dir / f"{uuid.uuid4().hex}{extension}"
    max_bytes = max(1, cfg.API_MAX_UPLOAD_SIZE_MB) * 1024 * 1024

    total = 0
    try:
        with destination.open("wb") as handle:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=(
                            "Upload exceeds the configured "
                            f"{cfg.API_MAX_UPLOAD_SIZE_MB} MB limit."
                        ),
                    )
                handle.write(chunk)
    except HTTPException:
        _unlink_quiet(destination)
        raise
    except Exception:
        _unlink_quiet(destination)
        raise
    finally:
        await file.close()

    if total == 0:
        _unlink_quiet(destination)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded file is empty.",
        )

    display_title = (title or Path(original_name).stem or "Untitled video").strip()
    try:
        return default_submission_service.submit_upload(
            destination,
            title=display_title[:200],
            clip_count=clip_count,
            profile=profile,
            caption_style=caption_style,
            direction=direction,
            extract_audio=extract_audio,
            owner_id=user.id,
        )
    except Exception:
        _unlink_quiet(destination)
        raise


# ---------------------------------------------------------------------------
# Reads
# ---------------------------------------------------------------------------
@jobs_router.get(
    "/jobs",
    response_model=JobListResponse,
    summary="List all jobs",
)
async def list_jobs(
    status: str | None = None,
    source_type: str | None = None,
    limit: int = 50,
    offset: int = 0,
    include_archived: bool = False,
    user: User = Depends(get_current_user),
) -> JobListResponse:
    """List the signed-in user's jobs with optional filters, newest first."""
    query = JobListQuery(
        status=status,
        source_type=source_type,
        limit=limit,
        offset=offset,
        include_archived=include_archived,
    )
    return default_job_service.list_jobs(query, owner_id=user.id)


@jobs_router.get(
    "/jobs/{video_id}",
    response_model=JobStatusResponse,
    summary="Get enriched job status",
)
async def get_job_status(
    video_id: str, job: MediaJob = Depends(get_owned_job)
) -> JobStatusResponse:
    result = default_job_service.get_job_status(video_id)
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job {video_id} not found",
        )
    return result


@jobs_router.get(
    "/jobs/{video_id}/thumbnail",
    summary="Source thumbnail",
)
async def get_job_thumbnail(
    video_id: str, job: MediaJob = Depends(get_owned_job)
) -> FileResponse:

    candidates = []
    if job.thumbnail_path:
        candidates.append(Path(job.thumbnail_path))
    for artifact in default_repository.get_artifacts(video_id, "thumbnail"):
        candidates.append(Path(artifact.file_path))

    for path in candidates:
        if path.is_file():
            return FileResponse(
                path,
                media_type="image/jpeg",
                headers={"Cache-Control": "private, max-age=3600"},
            )
    raise HTTPException(status_code=404, detail="Thumbnail not available")


@jobs_router.get(
    "/jobs/{video_id}/source",
    summary="Source video preview with Range support",
)
async def get_job_source(
    video_id: str, request: Request, job: MediaJob = Depends(get_owned_job)
):

    for artifact in default_repository.get_artifacts(video_id, "normalized_video"):
        path = Path(artifact.file_path)
        if path.is_file():
            return media_response(
                path,
                request,
                filename=f"{video_id}.mp4",
                media_type="video/mp4",
            )
    raise HTTPException(status_code=404, detail="Source video not available")


@jobs_router.get(
    "/jobs/{video_id}/transcript",
    response_model=TranscriptResponse,
    summary="Full persisted transcript",
)
async def get_job_transcript(
    video_id: str, job: MediaJob = Depends(get_owned_job)
) -> TranscriptResponse:
    result = default_job_service.get_transcript(video_id)
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job {video_id} not found",
        )
    return result


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------
@jobs_router.get(
    "/jobs/{video_id}/download",
    summary="Download all ready clips as a ZIP",
)
async def download_job_clips(
    video_id: str, job: MediaJob = Depends(get_owned_job)
) -> FileResponse:

    ready = [
        clip
        for clip in default_repository.get_clip_candidates(video_id)
        if clip.render_status == "ready"
        and clip.output_path
        and Path(clip.output_path).is_file()
        and _is_within(Path(clip.output_path), cfg.RENDERED_DIR)
    ]
    if not ready:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="No rendered clips are ready to download yet.",
        )

    cfg.ensure_directories()
    fd, temp_name = tempfile.mkstemp(
        prefix="reeliq-export-",
        suffix=".zip",
        dir=str(cfg.TEMP_DIR),
    )
    os.close(fd)
    temp_path = Path(temp_name)
    title = (job.title or "reeliq-project").strip()
    slug = _slug(title)

    manifest_clips = []
    try:
        with zipfile.ZipFile(
            temp_path, "w", compression=zipfile.ZIP_DEFLATED
        ) as archive:
            for index, clip in enumerate(ready, start=1):
                source = Path(clip.output_path)
                filename = f"{index:02d}-{slug}-{clip.clip_id[:8]}.mp4"
                archive.write(source, arcname=filename)
                manifest_clips.append(
                    {
                        "clip_id": clip.clip_id,
                        "rank": clip.rank,
                        "start_time": clip.start_time,
                        "end_time": clip.end_time,
                        "duration_seconds": clip.duration_seconds,
                        "engagement_score": clip.engagement_score,
                        "caption_text": clip.caption_text,
                        "caption_style": clip.caption_style,
                        "profile": clip.profile,
                        "file_name": filename,
                        "file_size_bytes": source.stat().st_size,
                    }
                )
            manifest = {
                "product": "ReelIQ by Studio Horizon",
                "video_id": video_id,
                "title": title,
                "clip_count": len(manifest_clips),
                "clips": manifest_clips,
            }
            archive.writestr(
                "manifest.json",
                json.dumps(manifest, indent=2, ensure_ascii=False),
            )
    except Exception:
        _unlink_quiet(temp_path)
        raise

    return FileResponse(
        temp_path,
        media_type="application/zip",
        filename=f"{slug}-reeliq.zip",
        background=BackgroundTask(_unlink_quiet, temp_path),
    )


# ---------------------------------------------------------------------------
# Mutations
# ---------------------------------------------------------------------------
@jobs_router.post(
    "/jobs/{video_id}/retry",
    response_model=JobStatusResponse,
    summary="Retry a failed or cancelled job",
)
async def retry_job(
    video_id: str, job: MediaJob = Depends(get_owned_job)
) -> JobStatusResponse:
    try:
        result = default_job_service.retry_job(video_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=str(exc)
        ) from exc
    except RetryRejected as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=str(exc)
        ) from exc
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job {video_id} not found",
        )
    return result


@jobs_router.post(
    "/jobs/{video_id}/archive",
    response_model=JobStatusResponse,
    summary="Hide a finished project from the dashboard",
)
async def archive_job(
    video_id: str, job: MediaJob = Depends(get_owned_job)
) -> JobStatusResponse:
    try:
        result = default_job_service.set_archived(video_id, True)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=str(exc)
        ) from exc
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job {video_id} not found",
        )
    return result


@jobs_router.post(
    "/jobs/{video_id}/unarchive",
    response_model=JobStatusResponse,
    summary="Restore a hidden project to the dashboard",
)
async def unarchive_job(
    video_id: str, job: MediaJob = Depends(get_owned_job)
) -> JobStatusResponse:
    result = default_job_service.set_archived(video_id, False)
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job {video_id} not found",
        )
    return result


@jobs_router.delete(
    "/jobs/{video_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Cancel a queued/processing job",
)
async def cancel_job(video_id: str, job: MediaJob = Depends(get_owned_job)) -> None:
    cancelled = default_job_service.cancel_job(video_id)
    if cancelled is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job {video_id} not found",
        )
    if not cancelled:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"Job {video_id} cannot be cancelled because it is already "
                "completed, failed, or cancelled."
            ),
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _is_within(path: Path, directory: Path) -> bool:
    try:
        path.resolve().relative_to(directory.resolve())
        return True
    except (OSError, ValueError):
        return False


def _slug(value: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return (cleaned or "reeliq-project")[:60]


def _unlink_quiet(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass
