"""
Rendering task — renders AI-detected or user-edited clips.

This task is called by Celery after clip detection completes.
It uses the video_rendering_engine to produce export-ready clips.

Queue: horizon.rendering (or horizon.gpu.rendering when GPU enabled)
"""

from __future__ import annotations

import time
from typing import Any

from celery import shared_task

from infrastructure.database.repository import default_repository
from infrastructure.lifecycle.job_tracker import default_job_tracker
from infrastructure.observability.storage_logger import (
    default_storage_logger,
)
from orchestration.tasks.base import HorizonTask
from services.video_rendering_engine.contracts.editable_clip import (
    EditableClip,
)
from services.video_rendering_engine.contracts.render_job import (
    RenderJobResult,
    RenderJobState,
)
from services.video_rendering_engine.observability.metrics import (
    ClipRenderTelemetry,
    default_render_metrics,
    RenderTelemetry,
)
from services.video_rendering_engine.profiles.registry import (
    default_profile_registry,
)
from services.video_rendering_engine.rendering.orchestrator import (
    default_render_orchestrator,
)
from services.video_rendering_engine.storage.integration import (
    default_render_storage,
)


@shared_task(
    base=HorizonTask,
    bind=True,
    name="orchestration.tasks.rendering.render_clips",
    stage_name="rendering",
)
def render_clips(
    self,
    video_id: str,
    clip_ids: list[str] | None = None,
    export_profile_name: str = "tiktok",
) -> dict[str, Any]:
    """
    Render detected or specified clips to the target export profile.

    Args:
        video_id: Source video identifier.
        clip_ids: Specific clip IDs to render (None = all detected clips).
        export_profile_name: Target export profile name.

    Returns:
        dict with success, video_id, rendered_count, duration_ms, error.
    """
    start_time = time.monotonic()
    logger = default_storage_logger

    logger.info(
        "Render task started",
        extra={
            "video_id": video_id,
            "clip_count": len(clip_ids) if clip_ids else "all",
            "export_profile": export_profile_name,
        },
    )

    try:
        profile = default_profile_registry.get(export_profile_name)
        if profile is None:
            raise ValueError(f"Unknown export profile: {export_profile_name}")

        # Get source artifact path
        artifacts = default_repository.get_artifacts(video_id)
        source_path = _find_source_artifact(artifacts)
        if source_path is None:
            raise FileNotFoundError(f"No source artifact found for video_id={video_id}")

        # Get clip candidates (as editable clips for future override support)
        clip_records = default_repository.get_clip_candidates(video_id)
        if not clip_records:
            logger.info("No clip candidates to render", extra={"video_id": video_id})
            return {
                "success": True,
                "video_id": video_id,
                "rendered_count": 0,
                "duration_ms": 0.0,
                "error": None,
            }

        # Filter to specified clips if provided
        if clip_ids:
            clip_records = [c for c in clip_records if c.clip_id in clip_ids]

        rendered_count = 0
        failed_count = 0
        errors: list[str] = []

        for clip_record in clip_records:
            editable = EditableClip.from_clip_candidate(
                clip_id=clip_record.clip_id,
                video_id=video_id,
                start_time=clip_record.start_time,
                end_time=clip_record.end_time,
                transcript_excerpt=clip_record.transcript_excerpt or "",
                engagement_score=clip_record.engagement_score or 0.0,
                rank=clip_record.rank or 0,
            )

            with RenderTelemetry(
                clip_id=clip_record.clip_id,
                video_id=video_id,
                profile_name=export_profile_name,
            ) as tele:
                result = default_render_orchestrator.render_clip(
                    source_path=source_path,
                    clip=editable,
                    export_profile=profile,
                )
                tele.success = result.success
                tele.ffmpeg_duration_ms = result.duration_ms
                tele.output_size_bytes = result.output_size_bytes

                if result.success:
                    rendered_count += 1
                    # Register clip as rendered artifact
                    if result.output_path:
                        default_render_storage.register_output(
                            video_id=video_id,
                            clip_id=clip_record.clip_id,
                            file_path=result.output_path,
                            profile_name=export_profile_name,
                            file_size_bytes=result.output_size_bytes,
                        )
                else:
                    failed_count += 1
                    errors.append(
                        f"clip={clip_record.clip_id}: {result.error}"
                    )

        total_duration = (time.monotonic() - start_time) * 1000
        success = failed_count == 0
        rendered_clip_ids = [c.clip_id for c in clip_records
                             if all(e not in errors for e in [f"clip={c.clip_id}"])]
        has_outputs = rendered_count > 0

        # Mark job stage complete
        if success:
            default_job_tracker.complete_job_stage(
                video_id, "rendering", success=True,
                metrics={"rendered_count": rendered_count, "duration_ms": total_duration},
            )
        else:
            default_job_tracker.complete_job_stage(
                video_id, "rendering", success=False,
                metrics={"rendered_count": rendered_count, "failed_count": failed_count},
            )

        logger.info(
            "Render task completed",
            extra={
                "video_id": video_id,
                "stage": "rendering",
                "rendered_count": rendered_count,
                "failed_count": failed_count,
                "total_clips": len(clip_records),
                "duration_ms": round(total_duration, 1),
                "has_outputs": has_outputs,
                "export_profile": export_profile_name,
                "artifact_type": "rendered_clip",
            },
        )

        # Dispatch export via artifact reference (rendered files on disk)
        if has_outputs:
            from orchestration.tasks.export import export_clips as _next

            default_job_tracker.transition(video_id, "exporting")
            _next.delay(
                video_id=video_id,
                export_profile_name=export_profile_name,
                clip_ids=rendered_clip_ids if rendered_clip_ids else None,
            )

        return {
            "success": success,
            "video_id": video_id,
            "rendered_count": rendered_count,
            "failed_count": failed_count,
            "rendered_clip_ids": rendered_clip_ids,
            "duration_ms": total_duration,
            "error": "; ".join(errors) if errors else None,
        }

    except Exception as exc:
        duration = (time.monotonic() - start_time) * 1000
        default_job_tracker.fail(video_id, f"Render task failed: {exc}")

        default_storage_logger.error(
            "Render task failed",
            extra={"video_id": video_id, "error": str(exc), "duration_ms": round(duration, 1)},
        )

        return {
            "success": False,
            "video_id": video_id,
            "rendered_count": 0,
            "duration_ms": duration,
            "error": str(exc),
        }


def _find_source_artifact(artifacts: list[Any]) -> str | None:
    """Find the source video artifact path from a list of artifacts."""
    # Priority: normalized_video > raw acquisition artifact
    for priority in ["normalized_video", "acquisition"]:
        for art in artifacts:
            art_type = getattr(art, "artifact_type", None) or getattr(art, "artifact_type_", "")
            if priority in art_type:
                return getattr(art, "file_path", None) or str(art)
    return None
