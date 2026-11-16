"""Runtime capabilities endpoint.

Only options that are actually implemented are advertised here. The UI reads
this response instead of hard-coding product claims.
"""

from __future__ import annotations

import importlib.util
import shutil

from fastapi import APIRouter

from api.schemas.jobs import (
    CapabilitiesResponse,
    CaptionStyleResponse,
    ProfileResponse,
)
from infrastructure.config import default_infra_config as cfg
from services.video_acquisition.config import default_config as acquisition_config
from services.video_rendering_engine.profiles.registry import (
    default_profile_registry,
)
from services.video_rendering_engine.subtitle.styler import theme_registry

from ..versioning import v1_router

capabilities_router = v1_router(tags=["System"])

_CAPTION_LABELS = {
    "default": "Clean",
    # Names of the caption-editor presets these map to (caption_engine LEGACY_STYLE_PRESETS).
    "tiktok": "Creator bold",
    "youtube_shorts": "Karaoke",
    "instagram": "Karaoke (Reels)",
}

_PROFILE_LABELS = {
    "tiktok": "TikTok",
    "youtube_shorts": "YouTube Shorts",
    "instagram_reels": "Instagram Reels",
    "master": "Master",
}


def _youtube_runtime_missing() -> list[str]:
    """Return the parts of the YouTube runtime that are not available."""
    missing = []
    if importlib.util.find_spec("yt_dlp") is None:
        missing.append("yt-dlp")
    if importlib.util.find_spec("yt_dlp_ejs") is None:
        missing.append("yt-dlp-ejs")
    runtimes = [
        name.strip().lower()
        for name in str(acquisition_config.YTDLP_JS_RUNTIMES or "").split(",")
        if name.strip()
    ]
    if not any(shutil.which(name) for name in runtimes):
        missing.append("Node.js 22+ or Deno")
    return missing


@capabilities_router.get(
    "/capabilities",
    response_model=CapabilitiesResponse,
    summary="Implemented runtime capabilities",
)
async def capabilities() -> CapabilitiesResponse:
    profiles = [
        ProfileResponse(
            name=profile.name,
            label=_PROFILE_LABELS.get(profile.name, profile.label),
            width=profile.width,
            height=profile.height,
            fps=profile.fps,
            description=profile.description,
        )
        for profile in default_profile_registry.list()
    ]

    caption_styles = [
        CaptionStyleResponse(
            name=name,
            label=_CAPTION_LABELS.get(name, name.replace("_", " ").title()),
            description=theme.description,
        )
        for name, theme in theme_registry.items()
    ]
    caption_styles.append(
        CaptionStyleResponse(
            name="none",
            label="No captions",
            description="Render the clip without burned-in captions.",
        )
    )

    notes = [
        "Focus instructions use deterministic transcript keyword matching. "
        "No LLM is configured for semantic understanding.",
        "Rendered clips are real H.264/AAC MP4 files created by FFmpeg.",
        "Projects belong to the account that created them. Email verification "
        "and password reset are not available yet.",
        "Uploads and renders are stored on this machine.",
    ]
    if cfg.TASK_MODE == "local":
        notes.append(
            "Local task mode runs the pipeline in a single-process worker pool. "
            "Jobs resume after a server restart if their source is still available."
        )
    else:
        notes.append(
            "Celery task mode dispatches stages to the configured Redis workers."
        )

    youtube_missing = _youtube_runtime_missing()
    if youtube_missing:
        notes.append(
            "YouTube ingest is unavailable in this runtime. Missing: "
            + ", ".join(youtube_missing)
            + ". Upload a local file instead."
        )

    return CapabilitiesResponse(
        app_name=cfg.APP_NAME,
        tagline=cfg.APP_TAGLINE,
        version=cfg.APP_VERSION,
        task_mode=cfg.TASK_MODE,
        ffmpeg_available=shutil.which("ffmpeg") is not None,
        youtube_available=not youtube_missing,
        transcription_engine="faster-whisper",
        llm_configured=bool(
            cfg.LLM_API_KEY and cfg.LLM_BASE_URL and cfg.LLM_MODEL
        ),
        direction_mode="keyword",
        max_upload_size_mb=cfg.API_MAX_UPLOAD_SIZE_MB,
        allowed_extensions=list(cfg.ALLOWED_UPLOAD_EXTENSIONS),
        default_clip_count=cfg.DEFAULT_CLIP_COUNT,
        max_clip_count=cfg.MAX_CLIP_COUNT,
        min_clip_seconds=cfg.MIN_CLIP_DURATION_SECONDS,
        max_clip_seconds=cfg.MAX_CLIP_DURATION_SECONDS,
        profiles=profiles,
        caption_styles=caption_styles,
        notes=notes,
    )
