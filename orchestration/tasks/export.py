"""Export task — verifies rendered deliverables and writes an export manifest.

Exports are real, playable MP4 files produced by the rendering stage. This
stage records their exact paths, clip metadata, and a manifest, then completes
the job. There is no cross-job globbing: only clip records belonging to the
requested video are considered.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from celery import shared_task

from infrastructure.config import default_infra_config as cfg
from infrastructure.database.repository import default_repository
from infrastructure.lifecycle.job_tracker import default_job_tracker
from infrastructure.observability.storage_logger import (
    default_storage_logger,
)
from orchestration.tasks.base import HorizonTask


def _build_export_manifest(
    video_id: str,
    export_dir: Path,
    clip_records: list[Any],
    export_profile_name: str,
) -> dict[str, Any]:
    clip_entries = []
    for record in clip_records:
        path = Path(record.output_path)
        stat = path.stat()
        clip_entries.append(
            {
                "clip_id": record.clip_id,
                "rank": record.rank,
                "start_time": record.start_time,
                "end_time": record.end_time,
                "duration_seconds": record.duration_seconds,
                "engagement_score": record.engagement_score,
                "caption_text": record.caption_text,
                "caption_style": record.caption_style,
                "profile": record.profile or export_profile_name,
                "file_path": str(path),
                "file_name": path.name,
                "file_size_bytes": stat.st_size,
                "mime_type": "video/mp4",
            }
        )

    return {
        "video_id": video_id,
        "export_profile": export_profile_name,
        "export_count": len(clip_entries),
        "clip_ids": [entry["clip_id"] for entry in clip_entries],
        "clips": clip_entries,
        "export_dir": str(export_dir),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def _persist_export_manifest(
    video_id: str,
    manifest: dict[str, Any],
) -> Path:
    manifest_dir = cfg.METADATA_DIR / "exports" / video_id
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifest_dir / "export_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8"
    )
    return manifest_path


def _cancelled_result(
    video_id: str,
    duration_ms: float = 0.0,
) -> dict[str, Any]:
    return {
        "success": False,
        "video_id": video_id,
        "export_count": 0,
        "manifest_path": None,
        "duration_ms": duration_ms,
        "error": "Job cancelled",
    }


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
    """Verify rendered outputs, persist a manifest, and complete the job."""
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
        job = default_repository.get_job(video_id)
        if job is not None and job.status == "cancelled":
            return _cancelled_result(video_id)

        records = default_repository.get_clip_candidates(video_id)
        if clip_ids:
            wanted = set(clip_ids)
            records = [
                record for record in records if record.clip_id in wanted
            ]
        records = [
            record
            for record in records
            if record.render_status == "ready"
            and record.output_path
            and Path(record.output_path).is_file()
        ]

        if not records:
            raise RuntimeError(
                "No rendered clip files are available for export."
            )

        shard = video_id[:2] if len(video_id) >= 2 else video_id
        export_dir = cfg.RENDERED_DIR / shard / video_id

        manifest = _build_export_manifest(
            video_id=video_id,
            export_dir=export_dir,
            clip_records=records,
            export_profile_name=export_profile_name,
        )
        manifest_path = _persist_export_manifest(video_id, manifest)

        total_size = 0
        for entry in manifest["clips"]:
            total_size += int(entry["file_size_bytes"] or 0)
            default_job_tracker.register_artifact(
                video_id=video_id,
                artifact_type=f"exported_{export_profile_name}",
                file_path=entry["file_path"],
                file_size_bytes=entry["file_size_bytes"],
                mime_type=entry["mime_type"],
            )

        default_job_tracker.register_artifact(
            video_id=video_id,
            artifact_type="export_manifest",
            file_path=str(manifest_path),
            file_size_bytes=manifest_path.stat().st_size,
            mime_type="application/json",
        )

        total_duration = (time.monotonic() - start_time) * 1000

        # Cancellation can arrive while the export is running. The transition
        # itself is atomic, but check first so a cancelled job returns a
        # cancelled result instead of reporting a completed export.
        if default_job_tracker.is_cancelled(video_id):
            return _cancelled_result(video_id, total_duration)

        if not default_job_tracker.transition(
            video_id,
            "completed",
            file_size_bytes=total_size,
        ):
            if default_job_tracker.is_cancelled(video_id):
                return _cancelled_result(video_id, total_duration)
            raise RuntimeError("Job could not be marked completed")

        default_job_tracker.complete_job_stage(
            video_id,
            "export",
            success=True,
            metrics={
                "export_count": len(records),
                "duration_ms": total_duration,
                "manifest_size_bytes": manifest_path.stat().st_size,
            },
        )
        default_job_tracker.update(
            video_id,
            progress=100.0,
            current_stage="completed",
        )

        logger.info(
            "Export task completed — pipeline finished",
            extra={
                "video_id": video_id,
                "stage": "export",
                "export_count": len(records),
                "export_format": export_format,
                "duration_ms": round(total_duration, 1),
                "manifest_path": str(manifest_path),
                "pipeline_status": "completed",
            },
        )

        return {
            "success": True,
            "video_id": video_id,
            "export_count": len(records),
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
