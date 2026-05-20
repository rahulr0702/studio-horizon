"""
Render storage integration — persistent artifact management for rendered outputs.

Ensures all render outputs, subtitle files, thumbnails, and metadata
are persisted via the existing infrastructure storage layer with proper
artifact registration.

Avoids temporary-only outputs: every render result is registered
as an artifact in the database.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from infrastructure.config import default_infra_config as cfg
from infrastructure.database.repository import default_repository
from infrastructure.observability.storage_logger import (
    default_storage_logger,
)
from services.video_rendering_engine.contracts.export_profile import (
    ExportProfile,
)


class RenderStorage:
    """
    Manages persistent storage for rendered outputs.

    Each render output is:
      1. Written to a canonical directory (rendered_clips/)
      2. Registered as an ArtifactRecord in the database
      3. Tracked in the job's artifact list

    Future:
      - S3/GCS cloud storage integration
      - CDN-friendly output paths
      - Output lifecycle management (TTL, archival)
      - Thumbnail generation and storage
    """

    def __init__(self) -> None:
        self._rendered_dir = cfg.RENDERED_DIR
        self._export_dir = cfg.EXPORT_DIR
        self._subtitle_dir = self._rendered_dir / "subtitles"
        self._thumbnail_dir = self._rendered_dir / "thumbnails"

    def ensure_dirs(self) -> None:
        """Create all render storage directories."""
        for d in [self._rendered_dir, self._export_dir, self._subtitle_dir, self._thumbnail_dir]:
            d.mkdir(parents=True, exist_ok=True)

    def get_clip_output_path(
        self,
        clip_id: str,
        profile_name: str,
        container: str = "mp4",
    ) -> Path:
        """Get the canonical output path for a rendered clip."""
        self.ensure_dirs()
        return self._rendered_dir / f"{clip_id}_{profile_name}.{container}"

    def get_subtitle_path(
        self,
        clip_id: str,
        profile_name: str,
    ) -> Path:
        """Get the canonical subtitle path for a clip render."""
        self.ensure_dirs()
        return self._subtitle_dir / f"{clip_id}_{profile_name}.ass"

    def get_thumbnail_path(
        self,
        clip_id: str,
        profile_name: str,
    ) -> Path:
        """Get the canonical thumbnail path for a clip render."""
        self.ensure_dirs()
        return self._thumbnail_dir / f"{clip_id}_{profile_name}.jpg"

    def register_output(
        self,
        video_id: str,
        clip_id: str,
        file_path: str,
        profile_name: str,
        file_size_bytes: int = 0,
        mime_type: str = "video/mp4",
    ) -> bool:
        """
        Register a rendered output as an artifact.

        Returns True if registration succeeded.
        """
        try:
            artifact_type = f"rendered_clip/{profile_name}"
            default_repository.register_artifact(
                video_id=video_id,
                artifact_type=artifact_type,
                file_path=file_path,
                file_size_bytes=file_size_bytes,
                mime_type=mime_type,
            )
            return True
        except Exception as exc:
            default_storage_logger.error(
                "Failed to register render artifact",
                extra={
                    "clip_id": clip_id,
                    "video_id": video_id,
                    "profile_name": profile_name,
                    "error": str(exc),
                },
            )
            return False

    def register_subtitle_output(
        self,
        video_id: str,
        clip_id: str,
        file_path: str,
        profile_name: str,
    ) -> bool:
        """Register a subtitle file as a render artifact."""
        try:
            path = Path(file_path)
            size = path.stat().st_size if path.exists() else 0
            default_repository.register_artifact(
                video_id=video_id,
                artifact_type=f"subtitle/{profile_name}",
                file_path=file_path,
                file_size_bytes=size,
                mime_type="text/ass",
            )
            return True
        except Exception as exc:
            default_storage_logger.error(
                "Failed to register subtitle artifact",
                extra={
                    "clip_id": clip_id,
                    "video_id": video_id,
                    "error": str(exc),
                },
            )
            return False

    def to_dict(self) -> dict[str, Any]:
        return {
            "rendered_dir": str(self._rendered_dir),
            "export_dir": str(self._export_dir),
            "subtitle_dir": str(self._subtitle_dir),
            "thumbnail_dir": str(self._thumbnail_dir),
        }


default_render_storage = RenderStorage()
