"""
orchestration/tasks/normalization.py

Media normalization task — ensures consistent media format for downstream stages.

This task:
  1. Receives media from acquisition (or raw media path)
  2. Runs normalization pipeline (profile detection → decide → build → execute)
  3. Registers normalized artifact
  4. Triggers transcription

Retry-safe: Checks if normalized artifact already exists via path resolver.
If artifact exists and is valid, skips re-normalization.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from celery import shared_task

from infrastructure.config import default_infra_config as cfg
from infrastructure.lifecycle.job_tracker import default_job_tracker
from infrastructure.storage.artifact_manager import default_artifact_manager
from infrastructure.storage.path_resolver import default_resolver as default_path_resolver
from services.video_acquisition.entrypoint import _safe_unlink
from services.video_acquisition.normalizers.normalization_pipeline import (
    NormalizationPipeline,
)

from .base import HorizonTask
from .dispatch import dispatch_next


@shared_task(
    base=HorizonTask,
    bind=True,
    name="orchestration.tasks.normalization.normalise",
    stage_name="normalization",
)
def normalise_media(
    self,
    video_id: str,
    video_path: str,
    audio_path: str | None = None,
) -> dict[str, Any]:
    """
    Celery task: Normalize media to consistent format.

    Args:
        video_id: Deterministic video identifier.
        video_path: Path to the video file to normalize.
        audio_path: Path to already-extracted audio (if available).

    Returns:
        dict with success, video_id, paths, duration_ms, error.
    """
    from orchestration.tasks.transcription import transcribe_media as next_task

    start = time.monotonic()
    input_path = Path(video_path)

    try:
        # Check if artifact already exists (idempotency)
        artifact_path = default_path_resolver.resolve(
            "normalized_video", video_id, "master.mp4"
        )

        if artifact_path.exists():
            _log_idempotent_skip(video_id, artifact_path)
            # Same status step as a real normalisation: without it a reused
            # artifact (retry after a crash) leaves the job "normalizing" and
            # rendering's normalizing->exporting transition never dispatches export.
            default_job_tracker.transition(video_id, "transcribing")
            duration_ms = (time.monotonic() - start) * 1000

            result = {
                "success": True,
                "video_id": video_id,
                "normalized_path": str(artifact_path),
                "audio_path": audio_path,
                "duration_ms": duration_ms,
                "was_normalized": False,
                "error": None,
            }

            dispatch_next(
                next_task,
                video_id=video_id,
                video_path=str(artifact_path),
                audio_path=audio_path,
            )
            return result

        # Run normalization pipeline
        pipeline = NormalizationPipeline()
        norm_result = pipeline.run(
            input_path=input_path,
            output_path=artifact_path,
        )

        # Register normalized artifact
        default_job_tracker.register_artifact(
            video_id=video_id,
            artifact_type="normalized_video",
            file_path=str(norm_result.output_path),
            file_size_bytes=norm_result.output_path.stat().st_size,
            mime_type="video/mp4",
        )

        default_job_tracker.transition(video_id, "transcribing")

        duration_ms = (time.monotonic() - start) * 1000

        result = {
            "success": True,
            "video_id": video_id,
            "normalized_path": str(norm_result.output_path),
            "audio_path": audio_path,
            "duration_ms": duration_ms,
            "was_normalized": norm_result.was_required,
            "error": None,
        }

        dispatch_next(
            next_task,
            video_id=video_id,
            video_path=str(norm_result.output_path),
            audio_path=audio_path,
        )

        return result

    except Exception as exc:
        duration_ms = (time.monotonic() - start) * 1000
        default_job_tracker.fail(video_id, f"Normalization failed: {exc}")

        return {
            "success": False,
            "video_id": video_id,
            "normalized_path": None,
            "audio_path": audio_path,
            "duration_ms": duration_ms,
            "was_normalized": False,
            "error": str(exc),
        }


def _log_idempotent_skip(video_id: str, path: Path) -> None:
    """Log that normalization was skipped due to existing artifact."""
    from infrastructure.observability.storage_logger import (
        default_storage_logger,
    )

    default_storage_logger.info(
        "Normalization skipped — artifact exists",
        extra={
            "video_id": video_id,
            "artifact_path": str(path),
            "stage": "normalization",
            "reason": "idempotent_reuse",
        },
    )
