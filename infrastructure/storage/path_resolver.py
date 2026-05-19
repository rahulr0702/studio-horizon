"""
infrastructure/storage/path_resolver.py

Deterministic artifact path generation.

Maps artifact types to canonical filesystem paths using a consistent
naming scheme. All paths are deterministic given (artifact_type, video_id).

Layout:
  {STORAGE_BASE}/{artifact_type}/{video_id[:2]}/{video_id}.{suffix}

For per-video directories (e.g. clip_candidates which may have many files):
  {STORAGE_BASE}/{artifact_type}/{video_id[:2]}/{video_id}/{filename}

This sharding prevents any single directory from accumulating thousands
of entries, which degrades filesystem performance on some platforms.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from ..config import InfrastructureConfig, default_infra_config


class PathResolver:
    """
    Deterministic path generation for all pipeline artifact types.

    Usage:
        resolver = PathResolver(config)
        path = resolver.resolve("media", video_id, "original.mp4")
        # → {STORAGE_BASE}/media/ab/cdef1234.mp4
    """

    # Mapping of artifact type → base directory
    # Subclasses can override by passing a custom mapping
    DEFAULT_DIR_MAP: dict[str, Path] = {}

    def __init__(
        self, config: InfrastructureConfig = default_infra_config
    ) -> None:
        self._config = config
        self._dir_map: dict[str, Path] = {
            "raw_media": config.RAW_MEDIA_DIR,
            "normalized_video": config.NORMALIZED_DIR,
            "audio": config.AUDIO_DIR,
            "transcript_json": config.TRANSCRIPT_DIR,
            "transcript_srt": config.TRANSCRIPT_DIR,
            "transcript_vtt": config.TRANSCRIPT_DIR,
            "clip_candidates": config.CLIP_DIR,
            "rendered_clip": config.RENDERED_DIR,
            "export": config.EXPORT_DIR,
            "thumbnail": config.THUMBNAIL_DIR,
            "temp": config.TEMP_DIR,
            "metadata": config.METADATA_DIR,
            "log": config.LOG_DIR,
        }

    def resolve(
        self,
        artifact_type: str,
        video_id: str,
        filename: str,
        *subdir_parts: str,
    ) -> Path:
        """
        Generate the canonical path for an artifact.

        Args:
            artifact_type: Key into dir_map (e.g. "normalized_video").
            video_id: Canonical video identifier (UUID or content hash).
            filename: e.g. "master.mp4", "transcript.json".
            *subdir_parts: Optional additional subdirectory levels
                           (e.g. for per-clip files).

        Returns:
            Absolute Path.
        """
        base = self._dir_map.get(artifact_type)
        if base is None:
            raise ValueError(
                f"Unknown artifact type: {artifact_type!r}. "
                f"Known: {list(self._dir_map)}"
            )

        shard = video_id[:2] if len(video_id) >= 2 else video_id
        path = base / shard / video_id

        if subdir_parts:
            path = path.joinpath(*subdir_parts)

        path = path / filename
        return path

    def resolve_dir(
        self,
        artifact_type: str,
        video_id: str,
        *subdir_parts: str,
    ) -> Path:
        """
        Generate the canonical *directory* for an artifact (no filename).

        Creates the directory if it doesn't exist.
        Useful for directory-level operations (listing, cleaning).
        """
        base = self._dir_map.get(artifact_type)
        if base is None:
            raise ValueError(
                f"Unknown artifact type: {artifact_type!r}. "
                f"Known: {list(self._dir_map)}"
            )

        shard = video_id[:2] if len(video_id) >= 2 else video_id
        path = base / shard / video_id

        if subdir_parts:
            path = path.joinpath(*subdir_parts)

        path.mkdir(parents=True, exist_ok=True)
        return path

    def all_video_dirs(
        self, artifact_type: str
    ) -> list[Path]:
        """
        List all per-video directories for a given artifact type.
        Useful for retention scans and inventory.
        """
        base = self._dir_map.get(artifact_type)
        if base is None:
            raise ValueError(f"Unknown artifact type: {artifact_type!r}")

        if not base.exists():
            return []

        dirs: list[Path] = []
        # Shard level
        for shard_dir in base.iterdir():
            if not shard_dir.is_dir():
                continue
            # Video level
            for video_dir in shard_dir.iterdir():
                if video_dir.is_dir():
                    dirs.append(video_dir)
        return dirs

    def known_types(self) -> list[str]:
        """Return all registered artifact type keys."""
        return list(self._dir_map)

    @property
    def config(self) -> InfrastructureConfig:
        return self._config


# Module-level default
default_resolver = PathResolver()
