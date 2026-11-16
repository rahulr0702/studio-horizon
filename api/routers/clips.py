"""
api/routers/clips.py

Editable clip endpoints.

Endpoints:
  GET   /api/v1/jobs/{video_id}/clips   - List persisted clips
  GET   /api/v1/clips/{clip_id}         - Get one clip
  PATCH /api/v1/clips/{clip_id}         - Save edits and mark render stale
  POST  /api/v1/clips/{clip_id}/render  - Re-render one clip
  GET   /api/v1/clips/{clip_id}/media   - Inline preview (Range)
  GET   /api/v1/clips/{clip_id}/download
"""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    HTTPException,
    Request,
    status,
)

from api.dependencies.ownership import get_owned_clip, get_owned_job
from infrastructure.database.models import ClipCandidateRecord, MediaJob

from api.schemas.clips import (
    ClipCandidateResponse,
    ClipEditRequest,
    ClipListQuery,
    ClipListResponse,
    ClipRenderResponse,
)
from api.services.media_service import media_response
from services.video_rendering_engine.quality import read_report
from infrastructure.config import default_infra_config as cfg
from infrastructure.database.repository import default_repository
from services.video_rendering_engine.profiles.registry import (
    default_profile_registry,
)
from services.video_rendering_engine.subtitle.styler import get_theme

from ..versioning import v1_router

clips_router = v1_router(tags=["Clips"])

_render_guard = threading.Lock()
_rendering: set[str] = set()

_ALLOWED_CAPTION_STYLES = {"default", "tiktok", "youtube_shorts", "instagram", "none"}


# ---------------------------------------------------------------------------
# Reads
# ---------------------------------------------------------------------------
@clips_router.get(
    "/jobs/{video_id}/clips",
    response_model=ClipListResponse,
    summary="List editable clips for a job",
)
async def list_clips(
    video_id: str,
    min_score: float | None = None,
    max_results: int = 50,
    job: MediaJob = Depends(get_owned_job),
) -> ClipListResponse:

    query = ClipListQuery(min_score=min_score, max_results=max_results)
    records = default_repository.get_clip_candidates(video_id)

    ready_count = sum(1 for record in records if _is_ready(record))
    stale_count = sum(1 for record in records if record.render_status == "stale")
    failed_count = sum(1 for record in records if record.render_status == "failed")

    clips = [_clip_response(record) for record in records]
    if query.min_score is not None:
        clips = [clip for clip in clips if clip.engagement_score >= query.min_score]
    clips.sort(key=lambda clip: clip.engagement_score, reverse=True)
    clips = clips[: query.max_results]
    top_score = clips[0].engagement_score if clips else 0.0

    return ClipListResponse(
        video_id=video_id,
        clips=clips,
        total=len(records),
        ready_count=ready_count,
        stale_count=stale_count,
        failed_count=failed_count,
        top_score=top_score,
    )


@clips_router.get(
    "/clips/{clip_id}",
    response_model=ClipCandidateResponse,
    summary="Get one clip",
)
async def get_clip(
    clip_id: str, record: ClipCandidateRecord = Depends(get_owned_clip)
) -> ClipCandidateResponse:
    return _clip_response(record)


# ---------------------------------------------------------------------------
# Editing
# ---------------------------------------------------------------------------
@clips_router.patch(
    "/clips/{clip_id}",
    response_model=ClipCandidateResponse,
    summary="Save clip edits",
)
async def update_clip(
    clip_id: str,
    payload: ClipEditRequest,
    record: ClipCandidateRecord = Depends(get_owned_clip),
) -> ClipCandidateResponse:
    # Parent job comes from the clip row itself (already owner-checked).
    job = default_repository.get_job(record.video_id)
    if job is None:
        raise HTTPException(
            status_code=404, detail=f"Job {record.video_id} not found"
        )

    start = float(payload.start_time) if payload.start_time is not None else float(record.start_time)
    end = float(payload.end_time) if payload.end_time is not None else float(record.end_time)
    _validate_timing(start, end, job.duration_seconds)

    caption_style = payload.caption_style
    if caption_style == "instagram_reels":
        caption_style = "instagram"
    if caption_style is not None and caption_style not in _ALLOWED_CAPTION_STYLES:
        raise HTTPException(status_code=422, detail="Unknown caption style")

    profile = payload.profile
    if profile is not None and default_profile_registry.get(profile) is None:
        raise HTTPException(status_code=422, detail="Unknown export profile")

    edits = _parse_json(record.edits_json, {})
    if not isinstance(edits, dict):
        edits = {}

    if payload.subtitle_offset is not None:
        edits["subtitle_offset"] = int(payload.subtitle_offset)
    if payload.font_size is not None:
        edits["font_size"] = int(payload.font_size)
    if payload.layout is not None:
        edits["layout"] = payload.layout
    if payload.reset_crop:
        edits.pop("crop", None)
    if payload.crop is not None:
        _validate_crop(payload.crop, job)
        edits["crop"] = payload.crop.model_dump()

    edits["edited"] = True
    edits["edit_count"] = int(edits.get("edit_count", 0)) + 1
    edits["last_edited_at"] = datetime.now(timezone.utc).isoformat()

    updated = default_repository.update_clip(
        clip_id,
        start_time=start,
        end_time=end,
        caption_text=payload.caption_text,
        caption_style=caption_style,
        profile=profile,
        edits=edits,
        render_status="stale",
        clear_output=True,
        clear_render_error=True,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Clip {clip_id} not found")
    return _clip_response(updated)


@clips_router.post(
    "/clips/{clip_id}/render",
    response_model=ClipRenderResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Re-render one edited clip",
)
async def render_clip(
    clip_id: str,
    background_tasks: BackgroundTasks,
    record: ClipCandidateRecord = Depends(get_owned_clip),
) -> ClipRenderResponse:
    job = default_repository.get_job(record.video_id)
    if job is None:
        raise HTTPException(
            status_code=404, detail=f"Job {record.video_id} not found"
        )

    with _render_guard:
        if clip_id in _rendering or record.render_status == "rendering":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="This clip is already rendering.",
            )
        _rendering.add(clip_id)

    profile = record.profile or _job_profile(job)
    default_repository.update_clip(
        clip_id,
        render_status="rendering",
        clear_render_error=True,
    )
    background_tasks.add_task(
        _render_one_clip,
        record.video_id,
        clip_id,
        profile,
    )
    return ClipRenderResponse(
        clip_id=clip_id,
        render_status="rendering",
        message="Render started. Poll the clip until its status is ready.",
    )


# ---------------------------------------------------------------------------
# Media
# ---------------------------------------------------------------------------
@clips_router.get(
    "/clips/{clip_id}/media",
    summary="Inline clip preview with Range support",
)
async def clip_media(
    clip_id: str, request: Request, owned: ClipCandidateRecord = Depends(get_owned_clip)
):
    path, record = _clip_output(owned)
    return media_response(
        path,
        request,
        filename=f"{record.clip_id}.mp4",
        media_type="video/mp4",
    )


@clips_router.get(
    "/clips/{clip_id}/download",
    summary="Download a rendered clip",
)
async def clip_download(
    clip_id: str, request: Request, owned: ClipCandidateRecord = Depends(get_owned_clip)
):
    path, record = _clip_output(owned)
    return media_response(
        path,
        request,
        filename=f"reeliq-clip-{record.rank}-{record.clip_id[:8]}.mp4",
        download=True,
        media_type="video/mp4",
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _clip_response(record: Any) -> ClipCandidateResponse:
    reasons = _parse_json(record.reasons, [])
    if not isinstance(reasons, list):
        reasons = []
    metadata = _parse_json(record.ranking_metadata, {})
    if not isinstance(metadata, dict):
        metadata = {}
    edits = _parse_json(record.edits_json, {})
    if not isinstance(edits, dict):
        edits = {}

    ready = _is_ready(record)
    media_url = f"/api/v1/clips/{record.clip_id}/media" if ready else None
    download_url = f"/api/v1/clips/{record.clip_id}/download" if ready else None

    has_edits = bool(edits.get("edited")) or (
        record.caption_text is not None
        and record.caption_text != (record.transcript_excerpt or "")
    )

    return ClipCandidateResponse(
        clip_id=record.clip_id,
        video_id=record.video_id,
        rank=record.rank,
        start_time=record.start_time,
        end_time=record.end_time,
        duration_seconds=record.duration_seconds
        or max(0.0, record.end_time - record.start_time),
        engagement_score=record.engagement_score,
        transcript_excerpt=record.transcript_excerpt,
        caption_text=record.caption_text,
        caption_style=record.caption_style,
        profile=record.profile,
        reasons=[str(reason) for reason in reasons],
        ranking_metadata=metadata,
        edits=edits,
        has_edits=has_edits,
        render_status=record.render_status or "pending",
        render_error=record.render_error,
        rendered_at=_format_dt(record.rendered_at),
        updated_at=_format_dt(record.updated_at),
        media_url=media_url,
        download_url=download_url,
        quality=read_report(record.output_path) if ready else None,
    )


def _is_ready(record: Any) -> bool:
    return bool(
        record.render_status == "ready"
        and record.output_path
        and Path(record.output_path).is_file()
    )


def _validate_timing(start: float, end: float, job_duration: float | None) -> None:
    if start < 0:
        raise HTTPException(status_code=422, detail="Start time cannot be negative.")
    if end <= start:
        raise HTTPException(status_code=422, detail="End time must be after start time.")
    duration = end - start
    if duration < 1.0:
        raise HTTPException(
            status_code=422,
            detail="Clips must be at least 1 second long.",
        )
    if duration > cfg.MAX_CLIP_DURATION_SECONDS:
        raise HTTPException(
            status_code=422,
            detail=(
                "Clips cannot be longer than "
                f"{cfg.MAX_CLIP_DURATION_SECONDS:.0f} seconds."
            ),
        )
    if job_duration and end > float(job_duration) + 0.05:
        raise HTTPException(
            status_code=422,
            detail="End time is beyond the source video duration.",
        )


def _validate_crop(crop: Any, job: Any) -> None:
    config = _parse_json(getattr(job, "config_json", None), {})
    if not isinstance(config, dict):
        config = {}
    source_width = config.get("source_width")
    source_height = config.get("source_height")
    if isinstance(source_width, (int, float)) and crop.x + crop.width > int(source_width):
        raise HTTPException(status_code=422, detail="Crop exceeds the source width.")
    if isinstance(source_height, (int, float)) and crop.y + crop.height > int(source_height):
        raise HTTPException(status_code=422, detail="Crop exceeds the source height.")


def _clip_output(record: Any) -> tuple[Path, Any]:
    """Resolve an already owner-checked clip's rendered file (inside RENDERED_DIR)."""
    if not record.output_path:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This clip has not been rendered yet.",
        )

    path = Path(record.output_path)
    try:
        resolved = path.resolve(strict=True)
        resolved.relative_to(cfg.RENDERED_DIR.resolve())
    except (OSError, ValueError):
        raise HTTPException(status_code=404, detail="Rendered clip file not found")
    if not resolved.is_file():
        raise HTTPException(status_code=404, detail="Rendered clip file not found")
    return resolved, record


def _render_one_clip(video_id: str, clip_id: str, profile: str) -> None:
    """Render one clip without changing the parent job's lifecycle."""
    from orchestration.tasks.dispatch import SUPPRESS_AUTO_DISPATCH
    from orchestration.tasks.rendering import render_clips

    token = SUPPRESS_AUTO_DISPATCH.set(True)
    try:
        result = render_clips.apply(
            kwargs={
                "video_id": video_id,
                "clip_ids": [clip_id],
                "export_profile_name": profile,
                "standalone": True,
            },
            throw=False,
        )
        payload = result.result
        if not isinstance(payload, dict) or not payload.get("success"):
            error = (
                payload.get("error")
                if isinstance(payload, dict)
                else "Unknown render error"
            )
            default_repository.update_clip(
                clip_id,
                render_status="failed",
                render_error=str(error or "Unknown render error")[:2000],
            )
    except Exception as exc:
        default_repository.update_clip(
            clip_id,
            render_status="failed",
            render_error=str(exc)[:2000],
        )
    finally:
        SUPPRESS_AUTO_DISPATCH.reset(token)
        with _render_guard:
            _rendering.discard(clip_id)


def _job_profile(job: Any) -> str:
    config = _parse_json(getattr(job, "config_json", None), {})
    if isinstance(config, dict):
        profile = config.get("profile")
        if isinstance(profile, str) and default_profile_registry.get(profile):
            return profile
    return cfg.DEFAULT_EXPORT_PROFILE


def _parse_json(raw: str | None, default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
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
