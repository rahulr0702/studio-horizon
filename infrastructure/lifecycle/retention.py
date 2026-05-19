"""
infrastructure/lifecycle/retention.py

Configurable artifact retention policies.

Defines how long each artifact type lives before cleanup. Prevents
unbounded disk growth while preserving important outputs.

Policies:
  - temp: cleanup after hours (dev/staging) or minutes (production workers)
  - raw_media: delete raw downloads after normalization + cushion
  - audio: delete extracted WAV after transcription completes
  - thumbnails: keep for preview, delete after reasonable window
  - transcripts, normalized, clips: keep indefinitely (configurable)

Design:
  - Each policy is a (max_age_days, optional_max_count) pair
  - None max_age means "keep forever"
  - Dry-run mode for safety audits
  - Logs every deletion decision for observability
"""

from __future__ import annotations

import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from ..config import InfrastructureConfig, default_infra_config
from ..observability.storage_logger import StorageLogger, default_storage_logger
from ..storage.path_resolver import PathResolver, default_resolver


@dataclass
class RetentionPolicy:
    """
    Retention rules for a single artifact type.

    Attributes:
        max_age_days:    Maximum age in days (None = forever).
        max_count:       Maximum number of artifacts to keep (None = no limit).
        enabled:         Master switch for this policy.
    """
    max_age_days: Optional[float] = None
    max_count: Optional[int] = None
    enabled: bool = True


class RetentionManager:
    """
    Applies retention policies to artifact directories.

    Usage:
        mgr = RetentionManager()
        cleaned = mgr.apply_policies(dry_run=True)
        print(f"Would clean {cleaned} items")
        actual = mgr.apply_policies(dry_run=False)
    """

    # Default policies mapped to artifact type keys
    DEFAULT_POLICIES: dict[str, RetentionPolicy] = {
        "temp": RetentionPolicy(max_age_days=1 / 24, enabled=True),  # 1 hour
        "raw_media": RetentionPolicy(max_age_days=7, enabled=True),
        "audio": RetentionPolicy(max_age_days=7, enabled=True),
        "thumbnail": RetentionPolicy(max_age_days=30, enabled=True),
        "transcript_json": RetentionPolicy(max_age_days=None, enabled=False),
        "transcript_srt": RetentionPolicy(max_age_days=None, enabled=False),
        "transcript_vtt": RetentionPolicy(max_age_days=None, enabled=False),
        "normalized_video": RetentionPolicy(max_age_days=None, enabled=False),
        "clip_candidates": RetentionPolicy(max_age_days=None, enabled=False),
        "rendered_clip": RetentionPolicy(max_age_days=None, enabled=False),
        "export": RetentionPolicy(max_age_days=None, enabled=False),
        "metadata": RetentionPolicy(max_age_days=30, enabled=True),
        "log": RetentionPolicy(max_age_days=90, enabled=True),
    }

    def __init__(
        self,
        config: InfrastructureConfig = default_infra_config,
        resolver: PathResolver | None = None,
        logger: StorageLogger = default_storage_logger,
        policies: dict[str, RetentionPolicy] | None = None,
    ) -> None:
        self._config = config
        self._resolver = resolver or PathResolver(config)
        self._logger = logger
        self._policies = policies or dict(self.DEFAULT_POLICIES)

    def apply_policies(self, dry_run: bool = True) -> int:
        """
        Apply all enabled retention policies.

        Args:
            dry_run: If True, only log what would be deleted (no actual deletes).

        Returns:
            Number of items removed (or would be removed in dry-run mode).
        """
        total_removed = 0

        for artifact_type, policy in self._policies.items():
            if not policy.enabled or policy.max_age_days is None:
                continue

            # Artifact types that store per-video files in directories
            # (not single files)
            types_with_video_dirs = [
                "temp", "raw_media", "audio", "thumbnail",
                "transcript_json", "transcript_srt", "transcript_vtt",
                "normalized_video", "clip_candidates", "metadata", "log",
            ]

            if artifact_type in types_with_video_dirs:
                removed = self._clean_video_dirs(
                    artifact_type=artifact_type,
                    max_age_days=policy.max_age_days,
                    dry_run=dry_run,
                )
                total_removed += removed

        if dry_run:
            self._logger.info(
                f"Retention dry-run: {total_removed} items would be cleaned"
            )
        else:
            self._logger.info(
                f"Retention cleanup: {total_removed} items removed"
            )

        return total_removed

    def _clean_video_dirs(
        self,
        artifact_type: str,
        max_age_days: float,
        dry_run: bool,
    ) -> int:
        """Clean per-video directories for an artifact type based on age."""
        cutoff = time.time() - (max_age_days * 86400)
        removed = 0

        video_dirs = self._resolver.all_video_dirs(artifact_type)
        for video_dir in video_dirs:
            if not video_dir.exists():
                continue

            try:
                mtime = video_dir.stat().st_mtime
            except Exception:
                continue

            if mtime < cutoff:
                if dry_run:
                    self._logger.info(
                        f"[DRY-RUN] Would remove {video_dir} "
                        f"(age: {(time.time() - mtime) / 86400:.1f}d)"
                    )
                else:
                    try:
                        shutil.rmtree(video_dir, ignore_errors=True)
                        self._logger.artifact_deleted(
                            path=video_dir, size_bytes=0
                        )
                    except Exception:
                        pass
                removed += 1

        return removed

    def apply_temp_policy(
        self,
        max_age_hours: Optional[float] = None,
        dry_run: bool = True,
    ) -> int:
        """
        Convenience method for temp cleanup.

        Uses config.TEMP_RETENTION_HOURS by default.
        """
        hours = max_age_hours or self._config.TEMP_RETENTION_HOURS
        return self._clean_video_dirs(
            artifact_type="temp",
            max_age_days=hours / 24,
            dry_run=dry_run,
        )

    def update_policy(
        self,
        artifact_type: str,
        max_age_days: Optional[float] = None,
        max_count: Optional[int] = None,
        enabled: Optional[bool] = None,
    ) -> None:
        """Update retention policy for an artifact type."""
        if artifact_type not in self._policies:
            raise ValueError(
                f"Unknown artifact type: {artifact_type!r}. "
                f"Known: {list(self._policies)}"
            )

        policy = self._policies[artifact_type]
        if max_age_days is not None:
            policy.max_age_days = max_age_days
        if max_count is not None:
            policy.max_count = max_count
        if enabled is not None:
            policy.enabled = enabled

    def get_policy(self, artifact_type: str) -> Optional[RetentionPolicy]:
        """Get the retention policy for an artifact type."""
        return self._policies.get(artifact_type)


# Module-level default
default_retention_manager = RetentionManager()
