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

Retry-safe: a YouTube job that already downloaded and registered its media
reuses those files instead of downloading again (``_reuse_download``).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from celery import shared_task

from infrastructure.config import default_infra_config as cfg
from infrastructure.fingerprint.media_fingerprinter import default_fingerprinter
from infrastructure.lifecycle.job_tracker import default_job_tracker
from infrastructure.observability.storage_logger import default_storage_logger
from infrastructure.storage.artifact_manager import default_artifact_manager
from services.video_acquisition.entrypoint import acquire_from_youtube, acquire_from_local

from .base import HorizonTask, transition_job_to_processing
from .dispatch import dispatch_next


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
        reused = _reuse_download(video_id, extract_audio) if source_type == "youtube" else None
        if reused is not None:
            media = reused
        elif source_type == "youtube" and source_url:
            media = acquire_from_youtube(
                url=source_url,
                extract_audio=extract_audio,
                video_id=video_id,
            )
        elif source_type == "local" and local_file_path:
            media = acquire_from_local(
                file_path=Path(local_file_path),
                extract_audio=extract_audio,
                video_id=video_id,
            )
        else:
            raise ValueError(
                f"Invalid source: type={source_type}, "
                f"url={source_url}, file={local_file_path}"
            )

        if media.status == "failed":
            failure = RuntimeError(media.error_message or "Acquisition failed")
            # Carry the stable classification through to the persisted job.
            failure.error_code = getattr(media, "error_code", None) or "acquisition_failed"
            failure.recoverable = bool(
                getattr(media, "error_recoverable", False)
            )
            raise failure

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

        source_width, source_height = _source_dimensions(media)
        config = _job_config(video_id)
        config["source_width"] = source_width
        config["source_height"] = source_height
        for failure_key in ("failure_code", "failure_recoverable"):
            config.pop(failure_key, None)
        existing = default_job_tracker.get(video_id)
        # Preserve the title the user chose at submission time. Acquisition's
        # own title is the file name (a UUID for uploads) or the remote title.
        display_title = (
            (getattr(existing, "title", None) or "").strip()
            or media.title
            or "Untitled video"
        )
        default_job_tracker.update(
            video_id,
            title=display_title,
            duration_seconds=media.duration_seconds,
            thumbnail_path=media.thumbnail_path,
            was_normalized=bool(media.was_normalized),
            progress=15.0,
            current_stage="acquisition",
            config=config,
        )
        default_job_tracker.transition(video_id, "normalizing")

        duration_ms = (time.monotonic() - start) * 1000

        result: dict[str, Any] = {
            "success": True,
            "video_id": video_id,
            "artifact_paths": artifact_paths,
            "duration_ms": duration_ms,
            "error": None,
        }

        # Trigger next stage asynchronously (suppressed by the local coordinator)
        dispatch_next(
            next_task,
            video_id=video_id,
            video_path=str(video_path),
            audio_path=str(media.local_audio_path) if media.local_audio_path else None,
        )

        return result

    except Exception as exc:
        duration_ms = (time.monotonic() - start) * 1000
        error_code = getattr(exc, "error_code", None) or "acquisition_failed"
        recoverable = bool(getattr(exc, "recoverable", False))
        _persist_failure(video_id, error_code, recoverable, str(exc))
        default_job_tracker.fail(video_id, f"Acquisition failed: {exc}")

        return {
            "success": False,
            "video_id": video_id,
            "artifact_paths": {},
            "duration_ms": duration_ms,
            "error": str(exc),
            "error_code": error_code,
            "recoverable": recoverable,
        }


def _persist_failure(
    video_id: str, error_code: str, recoverable: bool, message: str
) -> None:
    """Persist a stable failure code alongside the existing job config."""
    config = _job_config(video_id)
    config["failure_code"] = error_code
    config["failure_recoverable"] = bool(recoverable)
    if message:
        config["failure_detail"] = message[:500]
    default_job_tracker.update(video_id, config=config)


def _job_config(video_id: str) -> dict[str, Any]:
    job = default_job_tracker.get(video_id)
    raw = getattr(job, "config_json", None) if job is not None else None
    if not raw:
        return {}
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}
    except (TypeError, ValueError):
        return {}


def _reuse_download(video_id: str, extract_audio: bool) -> Any | None:
    """The media this job already downloaded, if it is still intact.

    Cycle 5: a retry after a worker died downloaded the YouTube video again and
    failed on HTTP 403 with the file on disk. Artifacts are registered only after
    a successful acquisition, so a registered file whose size still matches is a
    complete download. normalization's master.mp4 is excluded: normalising it
    again would read and write the same file.
    """
    from infrastructure.database.repository import default_repository
    from infrastructure.storage.path_resolver import default_resolver
    from orchestration.tasks.media_context import build_job_media

    job = default_repository.get_job(video_id)
    if job is None or not float(job.duration_seconds or 0) > 0:
        return None
    normalised_output = default_resolver.resolve("normalized_video", video_id, "master.mp4")
    files: dict[str, Path] = {}
    for record in default_repository.get_artifacts(video_id):
        path = Path(record.file_path)
        if record.artifact_type == "normalized_video" and path == normalised_output:
            continue
        if path.is_file() and path.stat().st_size == record.file_size_bytes:
            files[record.artifact_type] = path
    if "normalized_video" not in files or (extract_audio and "audio" not in files):
        return None
    audio = files.get("audio")
    media = build_job_media(video_id, str(files["normalized_video"]), str(audio) if audio else None)
    default_storage_logger.info(
        "Reusing downloaded media; not downloading again",
        video_id=video_id,
        video_path=str(files["normalized_video"]),
        stage="acquisition",
    )
    return media


def _source_dimensions(media: Any) -> tuple[int | None, int | None]:
    resolution = getattr(getattr(media, "video", None), "resolution", None)
    width = getattr(resolution, "width", None)
    height = getattr(resolution, "height", None)
    try:
        width_int = int(width) if width else None
        height_int = int(height) if height else None
    except (TypeError, ValueError):
        return None, None
    return width_int, height_int
