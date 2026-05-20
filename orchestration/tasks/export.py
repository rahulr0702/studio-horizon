"""
Export task — produces final deliverable formats from rendered clips.

This task is the final stage in the pipeline. It can:
  - Package rendered clips into platform-specific formats
  - Generate thumbnail previews
  - Create metadata JSON sidecars
  - Prepare files for upload
  - Register final artifacts for CDN/object-storage compatibility

Queue: horizon.export
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from celery import shared_task

from infrastructure.config import default_infra_config as cfg
from infrastructure.lifecycle.job_tracker import default_job_tracker
from infrastructure.observability.storage_logger import (
    default_storage_logger,
)
from orchestration.tasks.base import HorizonTask
from services.video_rendering_engine.profiles.registry import (
    default_profile_registry,
)
from services.video_rendering_engine.storage.integration import (
    default_render_storage,
)


def _build_export_manifest(
    video_id: str,
    export_dir: Path,
    rendered_files: list[Path],
    export_profile_name: str,
    clip_ids: list[str] | None,
) -> dict[str, Any]:
    """Build a persistent export manifest with artifact references."""
    clip_entries = []
    for f in rendered_files:
        stat = f.stat()
        clip_entries.append({
            "file_path": str(f),
            "file_name": f.name,
            "file_size_bytes": stat.st_size,
            "mime_type": "video/mp4",
            "profile": export_profile_name,
        })

    manifest: dict[str, Any] = {
        "video_id": video_id,
        "export_profile": export_profile_name,
        "export_count": len(rendered_files),
        "clip_ids": clip_ids,
        "clips": clip_entries,
        "export_dir": str(export_dir),
    }
    return manifest


def _persist_export_manifest(
    video_id: str,
    manifest: dict[str, Any],
) -> Path:
    """Write export manifest JSON for future CDN/object-storage ingestion."""
    manifest_dir = cfg.METADATA_DIR / "exports" / video_id
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifest_dir / "export_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str))
    return manifest_path


@shared_task(
    base=HorizonTask,
    bind=True,
    name="orchestration.tasks.export.export_clips",
    stage_name="export",
)
def export_clips(
    self,
    video_id: str,
    export_format: str = "mp4",
    clip_ids: list[str] | None = None,
    export_profile_name: str = "tiktok",
) -> dict[str, Any]:
    """
    Produce final deliverable formats from rendered clips.

    This task wraps rendered outputs into the final export package
    expected by the target platform. It persists an export manifest
    for future CDN/object-storage ingestion.

    Args:
        video_id: Source video identifier.
        export_format: Container format (mp4, mov, etc.).
        clip_ids: Specific clip IDs to export (None = all).
        export_profile_name: Target export profile for metadata.

    Returns:
        dict with success, video_id, export_count, duration_ms,
        manifest_path, error.
    """
    start_time = time.monotonic()
    logger = default_storage_logger

    logger.info(
        "Export task started",
        extra={
            "video_id": video_id,
            "stage": "export",
            "export_format": export_format,
            "export_profile": export_profile_name,
            "clip_ids": clip_ids,
        },
    )

    try:
        profile = default_profile_registry.get(export_profile_name)
        if profile is None:
            profile = default_profile_registry.get("master")

        # Rendered clips are already produced by the rendering task.
        # This task verifies outputs exist and prepares them for delivery.
        export_dir = default_render_storage.get_clip_output_path(
            clip_id="", profile_name=export_profile_name,
        ).parent

        if not export_dir.exists():
            logger.warning(
                "No rendered clips found for export",
                extra={
                    "video_id": video_id,
                    "stage": "export",
                    "export_dir": str(export_dir),
                },
            )
            return {
                "success": True,
                "video_id": video_id,
                "export_count": 0,
                "duration_ms": 0.0,
                "error": None,
            }

        rendered_files = sorted(export_dir.glob(f"*_{export_profile_name}.mp4"))
        if clip_ids:
            rendered_files = [
                f for f in rendered_files
                if any(cid in f.name for cid in clip_ids)
            ]

        export_count = len(rendered_files)

        # Build and persist export manifest
        manifest = _build_export_manifest(
            video_id=video_id,
            export_dir=export_dir,
            rendered_files=rendered_files,
            export_profile_name=export_profile_name,
            clip_ids=clip_ids,
        )
        manifest_path = _persist_export_manifest(video_id, manifest)

        # Register each exported file as a persistent artifact
        for entry in manifest["clips"]:
            default_job_tracker.register_artifact(
                video_id=video_id,
                artifact_type=f"exported_{export_profile_name}",
                file_path=entry["file_path"],
                file_size_bytes=entry["file_size_bytes"],
                mime_type=entry["mime_type"],
            )

        # Register manifest as artifact
        default_job_tracker.register_artifact(
            video_id=video_id,
            artifact_type="export_manifest",
            file_path=str(manifest_path),
            file_size_bytes=manifest_path.stat().st_size,
            mime_type="application/json",
        )

        total_duration = (time.monotonic() - start_time) * 1000

        # Complete the export stage
        default_job_tracker.complete_job_stage(
            video_id, "export", success=True,
            metrics={
                "export_count": export_count,
                "duration_ms": total_duration,
                "manifest_size_bytes": manifest_path.stat().st_size,
            },
        )

        # Transition job to completed (pipeline terminal state)
        default_job_tracker.transition(video_id, "completed")

        logger.info(
            "Export task completed — pipeline finished",
            extra={
                "video_id": video_id,
                "stage": "export",
                "export_count": export_count,
                "export_format": export_format,
                "duration_ms": round(total_duration, 1),
                "manifest_path": str(manifest_path),
                "pipeline_status": "completed",
            },
        )

        return {
            "success": True,
            "video_id": video_id,
            "export_count": export_count,
            "manifest_path": str(manifest_path),
            "duration_ms": total_duration,
            "error": None,
        }

    except Exception as exc:
        duration = (time.monotonic() - start_time) * 1000
        default_job_tracker.fail(video_id, f"Export task failed: {exc}")

        logger.error(
            "Export task failed",
            extra={
                "video_id": video_id,
                "stage": "export",
                "error": str(exc),
                "error_type": type(exc).__name__,
                "duration_ms": round(duration, 1),
            },
        )

        return {
            "success": False,
            "video_id": video_id,
            "export_count": 0,
            "manifest_path": None,
            "duration_ms": duration,
            "error": str(exc),
        }
