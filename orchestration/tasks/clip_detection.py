"""
orchestration/tasks/clip_detection.py

Clip detection task — identifies high-engagement clip candidates from transcripts.

This task:
  1. Receives video_id and transcript artifact path
  2. Builds a lightweight MediaObject from stored artifacts
  3. Runs clip detection engine
  4. Saves clip candidates to persistent database
  5. Triggers rendering (future stage)

Retry-safe: Re-detects clips on retry — deterministic scoring ensures
identical results for identical inputs.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from celery import shared_task

from infrastructure.config import default_infra_config as cfg
from infrastructure.lifecycle.job_tracker import default_job_tracker
from services.clip_detection_engine.entrypoint import detect_clips

from .base import HorizonTask


@shared_task(
    base=HorizonTask,
    bind=True,
    name="orchestration.tasks.clip_detection.detect",
    stage_name="clip_detection",
)
def detect_clips_task(
    self,
    video_id: str,
    transcript_path: str,
) -> dict[str, Any]:
    """
    Celery task: Detect high-engagement clip candidates.

    Args:
        video_id: Deterministic video identifier.
        transcript_path: Path to JSON transcript artifact.

    Returns:
        dict with success, video_id, clip_count, duration_ms, error.
    """
    start = time.monotonic()

    try:
        # Build MediaObject and TranscriptResult from stored artifacts
        media = _reconstruct_media(video_id)
        transcript = _load_transcript(transcript_path)

        if transcript is None:
            raise RuntimeError(
                f"Cannot load transcript from {transcript_path}"
            )

        result = detect_clips(
            media_obj=media,
            transcript_result=transcript,
        )

        if not result.success:
            raise RuntimeError(f"Clip detection failed: {result.error}")

        collection = result.result

        # Save clip candidates to database
        clip_dicts = []
        for clip in collection.clips:
            clip_dicts.append({
                "clip_id": clip.clip_id,
                "rank": clip.rank,
                "start_time": clip.start_time,
                "end_time": clip.end_time,
                "engagement_score": clip.engagement_score,
                "transcript_excerpt": clip.transcript_excerpt,
                "reasons": clip.reasons,
                "segment_indices": clip.segment_indices,
                "ranking_metadata": clip.ranking_metadata,
            })

        saved = default_job_tracker.save_clip_candidates(
            video_id=video_id,
            clips=clip_dicts,
        )

        duration_ms = (time.monotonic() - start) * 1000

        default_storage_logger.info(
            "Clip detection complete — dispatching rendering",
            extra={
                "video_id": video_id,
                "clip_count": len(collection.clips),
                "candidates_saved": saved,
                "top_score": collection.clips[0].engagement_score if collection.clips else 0.0,
                "duration_ms": round(duration_ms, 1),
                "next_stage": "rendering",
            },
        )

        # Dispatch rendering via artifact reference (clip IDs persisted in DB)
        from orchestration.tasks.rendering import render_clips as _next

        default_job_tracker.transition(video_id, "rendering")
        _next.delay(video_id=video_id)

        return {
            "success": True,
            "video_id": video_id,
            "clip_count": len(collection.clips),
            "candidates_saved": saved,
            "top_score": collection.clips[0].engagement_score if collection.clips else 0.0,
            "duration_ms": duration_ms,
            "error": None,
        }

    except Exception as exc:
        duration_ms = (time.monotonic() - start) * 1000
        default_job_tracker.fail(video_id, f"Clip detection failed: {exc}")

        return {
            "success": False,
            "video_id": video_id,
            "clip_count": 0,
            "candidates_saved": 0,
            "top_score": 0.0,
            "duration_ms": duration_ms,
            "error": str(exc),
        }


def _reconstruct_media(video_id: str) -> object:
    """
    Reconstruct a minimal MediaObject from stored artifacts.

    Uses only the fields required by clip_detection_engine:
      - video_id
      - local_video_path
      - duration_seconds
    """
    from infrastructure.storage.path_resolver import default_resolver as default_path_resolver
    from services.video_acquisition.contracts.media_contracts import (
        AudioInfo,
        MediaStatus,
        Resolution,
        SourceType,
        VideoInfo,
    )

    video_artifact = default_path_resolver.resolve(
        "normalized_video", video_id, "master.mp4"
    )

    media_path = str(video_artifact) if video_artifact.exists() else "unknown"

    return type("ReconstructedMedia", (), {
        "video_id": video_id,
        "local_video_path": media_path,
        "local_audio_path": None,
        "duration_seconds": 0.0,
        "status": MediaStatus.READY.value if hasattr(MediaStatus, "value") else "ready",
        "source_type": SourceType.YOUTUBE,
        "title": "reconstructed",
        "source_url": None,
        "video": VideoInfo(codec="h264", fps=30.0, resolution=Resolution(width=1920, height=1080)),
        "audio": AudioInfo(codec="aac", sample_rate=44100, channels=2, language="en"),
        "thumbnail_path": None,
        "original_resolution": Resolution(width=1920, height=1080),
        "was_normalized": True,
        "download_duration_seconds": 0.0,
        "error_message": None,
    })


def _load_transcript(transcript_path: str) -> object | None:
    """
    Load a TranscriptResult from a JSON artifact file.

    Parses the stored JSON and reconstructs the TranscriptResult object
    with its segments.
    """
    import json

    path = Path(transcript_path)
    if not path.exists():
        return None

    try:
        data = json.loads(path.read_text(encoding="utf-8"))

        from services.transcription_engine.contracts.transcript_contracts import (
            TranscriptResult,
            TranscriptSegment,
        )

        segments_data = data.pop("segments", [])
        result = TranscriptResult(**data)
        result.segments = [TranscriptSegment(**s) for s in segments_data]
        return result
    except Exception:
        return None
