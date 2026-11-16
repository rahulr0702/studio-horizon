"""Build the canonical MediaObject for downstream pipeline tasks.

Acquisition produces a fully-populated MediaObject, but later stages run as
separate tasks and only receive file paths. Reconstructing a *minimal* stand-in
loses the real duration and resolution, which silently truncates transcription
and breaks clip detection. This helper reads the persisted job record and
rebuilds a valid MediaObject from real values.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from infrastructure.database.repository import default_repository
from services.video_acquisition.contracts.media_contracts import (
    AudioInfo,
    MediaObject,
    MediaStatus,
    Resolution,
    SourceType,
    VideoInfo,
)


def build_job_media(
    video_id: str,
    video_path: str,
    audio_path: str | None = None,
) -> MediaObject:
    """Return a valid MediaObject for an already-ingested job.

    Duration comes from the persisted job (set by acquisition). If it is
    missing, ffprobe is used as a fallback rather than inventing a duration.
    """
    job = default_repository.get_job(video_id)
    path = Path(video_path)
    if not path.is_file():
        raise RuntimeError(f"Prepared video is missing: {video_path}")

    duration = float(getattr(job, "duration_seconds", 0.0) or 0.0)
    if duration <= 0:
        duration = _probe_duration(path)
    if duration <= 0:
        raise RuntimeError(
            "Could not determine the duration of the prepared video."
        )

    config = _job_config(job)
    width = _positive_int(config.get("source_width"), 1920)
    height = _positive_int(config.get("source_height"), 1080)

    job_source_type = getattr(job, "source_type", "local") or "local"
    source_type = (
        SourceType.YOUTUBE
        if job_source_type == SourceType.YOUTUBE.value
        else SourceType.LOCAL
    )

    title = (
        getattr(job, "title", None)
        or getattr(job, "source_url", None)
        or path.stem
        or "Untitled video"
    )

    audio = Path(audio_path) if audio_path else None
    return MediaObject(
        video_id=video_id,
        source_type=source_type,
        source_url=getattr(job, "source_url", None),
        title=str(title),
        duration_seconds=duration,
        video=VideoInfo(
            codec="h264",
            fps=30.0,
            resolution=Resolution(width=width, height=height),
        ),
        audio=AudioInfo(codec="aac", sample_rate=44100, channels=2),
        local_video_path=str(path),
        local_audio_path=str(audio) if audio and audio.is_file() else None,
        thumbnail_path=getattr(job, "thumbnail_path", None),
        status=MediaStatus.READY,
        original_resolution=Resolution(width=width, height=height),
        was_normalized=bool(getattr(job, "was_normalized", False)),
        download_duration_seconds=0.0,
    )


def _job_config(job: Any) -> dict[str, Any]:
    raw = getattr(job, "config_json", None)
    if not raw:
        return {}
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}
    except (TypeError, ValueError):
        return {}


def _positive_int(value: Any, fallback: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return fallback
    return parsed if parsed > 0 else fallback


def _probe_duration(path: Path) -> float:
    try:
        from services.video_acquisition.metadata.extractor import probe_media

        probe = probe_media(path)
        return float((probe.get("format") or {}).get("duration") or 0.0)
    except Exception:
        return 0.0
