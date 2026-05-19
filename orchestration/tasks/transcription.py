"""
orchestration/tasks/transcription.py

Transcription task — converts audio to text via faster-whisper.

This task:
  1. Receives normalized video path and optional audio path
  2. Runs transcription via transcription_engine
  3. Registers transcript artifacts (JSON, SRT, VTT)
  4. Triggers clip detection
  5. Checks cache first to avoid re-transcription (idempotency)

The transcription task is compatible with GPU workers (faster-whisper
leverages CUDA automatically when available).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from celery import shared_task

from infrastructure.config import default_infra_config as cfg
from infrastructure.lifecycle.job_tracker import default_job_tracker
from infrastructure.storage.artifact_manager import default_artifact_manager
from infrastructure.storage.path_resolver import default_resolver as default_path_resolver
from services.transcription_engine.entrypoint import transcribe
from services.video_acquisition.contracts.media_contracts import MediaObject

from .base import HorizonTask


@shared_task(
    base=HorizonTask,
    bind=True,
    name="orchestration.tasks.transcription.transcribe",
    stage_name="transcription",
)
def transcribe_media(
    self,
    video_id: str,
    video_path: str,
    audio_path: str | None = None,
) -> dict[str, Any]:
    """
    Celery task: Transcribe audio to text.

    Args:
        video_id: Deterministic video identifier.
        video_path: Path to normalized video file.
        audio_path: Path to audio file (optional, falls back to video).

    Returns:
        dict with success, video_id, transcript_paths, duration_ms, error.
    """
    from orchestration.tasks.clip_detection import detect_clips as next_task

    start = time.monotonic()

    try:
        # Build a lightweight MediaObject for the transcription engine
        media = _build_media_object(video_id, video_path, audio_path)

        # Check cache: transcript exists in artifact store
        transcript_json_path = default_path_resolver.resolve(
            "transcript_json", video_id, f"{video_id}.json"
        )
        if transcript_json_path.exists():
            cached_result = _reuse_transcript(video_id, transcript_json_path)
            if cached_result is not None:
                duration_ms = (time.monotonic() - start) * 1000
                cached_result["duration_ms"] = duration_ms
                next_task.delay(
                    video_id=video_id,
                    transcript_path=str(transcript_json_path),
                )
                return cached_result

        # Run transcription
        result = transcribe(
            media_obj=media,
            save_srt_file=True,
            save_vtt_file=True,
            save_json_file=True,
        )

        if not result.success:
            raise RuntimeError(f"Transcription failed: {result.error}")

        transcript = result.result

        # Register transcript artifacts
        transcript_dir = cfg.TRANSCRIPT_DIR
        base_path = transcript_dir / video_id

        for suffix, mime in [
            (".json", "application/json"),
            (".srt", "text/plain"),
            (".vtt", "text/vtt"),
        ]:
            path = base_path.with_suffix(suffix)
            if path.exists():
                # Copy to artifact-managed location
                artifact_path = default_path_resolver.resolve(
                    "transcript_json" if suffix == ".json"
                    else "transcript_srt" if suffix == ".srt"
                    else "transcript_vtt",
                    video_id,
                    path.name,
                )
                artifact_path.parent.mkdir(parents=True, exist_ok=True)
                import shutil
                shutil.copy2(str(path), str(artifact_path))

                default_job_tracker.register_artifact(
                    video_id=video_id,
                    artifact_type=f"transcript_{suffix.lstrip('.')}",
                    file_path=str(artifact_path),
                    file_size_bytes=artifact_path.stat().st_size,
                    mime_type=mime,
                )

        default_job_tracker.transition(video_id, "clip_detecting")

        duration_ms = (time.monotonic() - start) * 1000

        result_dict: dict[str, Any] = {
            "success": True,
            "video_id": video_id,
            "segment_count": len(transcript.segments),
            "full_text_length": len(transcript.full_text) if transcript.full_text else 0,
            "duration_ms": duration_ms,
            "error": None,
        }

        next_task.delay(
            video_id=video_id,
            transcript_path=str(transcript_json_path),
        )

        return result_dict

    except Exception as exc:
        duration_ms = (time.monotonic() - start) * 1000
        default_job_tracker.fail(video_id, f"Transcription failed: {exc}")

        return {
            "success": False,
            "video_id": video_id,
            "segment_count": 0,
            "full_text_length": 0,
            "duration_ms": duration_ms,
            "error": str(exc),
        }


def _build_media_object(
    video_id: str, video_path: str, audio_path: str | None
) -> MediaObject:
    """
    Build a minimal MediaObject from stored artifact paths.

    The transcription engine only needs video_id, local_video_path,
    and local_audio_path from the MediaObject.
    """
    from services.video_acquisition.contracts.media_contracts import (
        AudioInfo,
        MediaStatus,
        Resolution,
        SourceType,
        VideoInfo,
    )

    return MediaObject(
        video_id=video_id,
        source_type=SourceType.YOUTUBE,
        source_url=None,
        title="reconstructed",
        duration_seconds=1.0,
        video=VideoInfo(codec="h264", fps=30.0, resolution=Resolution(width=1920, height=1080)),
        audio=AudioInfo(codec="aac", sample_rate=44100, channels=2, language="en"),
        local_video_path=video_path,
        local_audio_path=audio_path,
        status=MediaStatus.READY,
    )


def _reuse_transcript(
    video_id: str, json_path: Path
) -> dict[str, Any] | None:
    """
    Attempt to reuse a previously-transcribed transcript from cache.

    Returns the result dict if successful, None if reuse not possible.
    """
    try:
        data = json.loads(json_path.read_text())
        segment_count = len(data.get("segments", []))
        full_text = data.get("full_text", "")

        from infrastructure.observability.storage_logger import (
            default_storage_logger,
        )

        default_storage_logger.info(
            "Transcription skipped — transcript artifact exists",
            extra={
                "video_id": video_id,
                "artifact_path": str(json_path),
                "stage": "transcription",
                "reason": "idempotent_reuse",
                "segment_count": segment_count,
            },
        )

        default_job_tracker.transition(video_id, "clip_detecting")

        return {
            "success": True,
            "video_id": video_id,
            "segment_count": segment_count,
            "full_text_length": len(full_text),
            "duration_ms": 0.0,
            "error": None,
        }
    except Exception:
        return None
