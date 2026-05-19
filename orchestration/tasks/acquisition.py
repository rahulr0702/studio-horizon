"""
orchestration/tasks/acquisition.py

Media acquisition task — downloads YouTube videos or ingests local files.

This is the entrypoint task for the pipeline. It:
  1. Downloads/ingests the source media
  2. Validates media integrity
  3. Extracts metadata
  4. Normalises the media
  5. Extracts audio track
  6. Generates thumbnail
  7. Registers all artifacts
  8. Triggers the next pipeline stage

Retry-safe: On retry, checks if artifacts already exist via cache/fingerprint.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from celery import shared_task

from infrastructure.config import default_infra_config as cfg
from infrastructure.fingerprint.media_fingerprinter import default_fingerprinter
from infrastructure.lifecycle.job_tracker import default_job_tracker
from infrastructure.storage.artifact_manager import default_artifact_manager
from services.video_acquisition.entrypoint import acquire_from_youtube, acquire_from_local

from .base import HorizonTask, transition_job_to_processing


@shared_task(
    base=HorizonTask,
    bind=True,
    name="orchestration.tasks.acquisition.acquire",
    stage_name="acquisition",
)
def acquire_media(
    self,
    video_id: str,
    source_url: str | None = None,
    source_type: str = "youtube",
    local_file_path: str | None = None,
    extract_audio: bool = True,
) -> dict[str, Any]:
    """
    Celery task: Acquire media from YouTube URL or local file.

    Args:
        video_id: Deterministic video identifier.
        source_url: YouTube URL (required for source_type="youtube").
        source_type: "youtube" or "local".
        local_file_path: Path to local file (required for source_type="local").
        extract_audio: If True, extract WAV audio track.

    Returns:
        dict with:
          - success: bool
          - video_id: str
          - artifact_paths: dict of registered artifact types to paths
          - duration_ms: float
          - error: str | None
    """
    from orchestration.tasks.normalization import normalise_media as next_task

    start = time.monotonic()
    transition_job_to_processing(video_id, "acquisition")

    default_job_tracker.transition(video_id, "downloading")

    try:
        if source_type == "youtube" and source_url:
            media = acquire_from_youtube(
                url=source_url,
                extract_audio=extract_audio,
            )
        elif source_type == "local" and local_file_path:
            media = acquire_from_local(
                file_path=Path(local_file_path),
                extract_audio=extract_audio,
            )
        else:
            raise ValueError(
                f"Invalid source: type={source_type}, "
                f"url={source_url}, file={local_file_path}"
            )

        if media.status == "failed":
            raise RuntimeError(f"Acquisition failed: {media.error_message}")

        artifact_paths: dict[str, str] = {}

        video_path = Path(media.local_video_path)
        default_job_tracker.register_artifact(
            video_id=video_id,
            artifact_type="normalized_video",
            file_path=str(video_path),
            file_size_bytes=video_path.stat().st_size,
            mime_type="video/mp4",
        )
        artifact_paths["normalized_video"] = str(video_path)

        if media.local_audio_path:
            audio_path = Path(media.local_audio_path)
            default_job_tracker.register_artifact(
                video_id=video_id,
                artifact_type="audio",
                file_path=str(audio_path),
                file_size_bytes=audio_path.stat().st_size,
                mime_type="audio/wav",
            )
            artifact_paths["audio"] = str(audio_path)

        if media.thumbnail_path:
            thumb_path = Path(media.thumbnail_path)
            default_job_tracker.register_artifact(
                video_id=video_id,
                artifact_type="thumbnail",
                file_path=str(thumb_path),
                file_size_bytes=thumb_path.stat().st_size,
                mime_type="image/jpeg",
            )
            artifact_paths["thumbnail"] = str(thumb_path)

        default_job_tracker.transition(video_id, "normalizing")

        duration_ms = (time.monotonic() - start) * 1000

        result: dict[str, Any] = {
            "success": True,
            "video_id": video_id,
            "artifact_paths": artifact_paths,
            "duration_ms": duration_ms,
            "error": None,
        }

        # Trigger next stage asynchronously
        next_task.delay(
            video_id=video_id,
            video_path=str(video_path),
            audio_path=str(media.local_audio_path) if media.local_audio_path else None,
        )

        return result

    except Exception as exc:
        duration_ms = (time.monotonic() - start) * 1000
        default_job_tracker.fail(video_id, f"Acquisition failed: {exc}")

        return {
            "success": False,
            "video_id": video_id,
            "artifact_paths": {},
            "duration_ms": duration_ms,
            "error": str(exc),
        }
