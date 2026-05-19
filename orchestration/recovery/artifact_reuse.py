"""
orchestration/recovery/artifact_reuse.py

Artifact reuse after retry or partial pipeline failure.

Prevents re-running expensive pipeline stages when artifacts already
exist from a previous (possibly failed) run.

Design:
  - On task start, check if required artifacts exist via path resolver
  - If all required artifacts exist, skip the stage entirely
  - If some artifacts exist, reuse them and only redo missing ones
  - This enables partial pipeline recovery: if normalization succeeded
    but transcription failed, re-run only transcription
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from infrastructure.config import default_infra_config as cfg
from infrastructure.storage.artifact_manager import default_artifact_manager
from infrastructure.storage.path_resolver import default_resolver as default_path_resolver


# Mapping: stage → list of (artifact_type, filename) tuples
STAGE_REQUIRED_ARTIFACTS: dict[str, list[tuple[str, str]]] = {
    "acquisition": [
        ("normalized_video", "master.mp4"),
    ],
    "normalization": [
        ("normalized_video", "master.mp4"),
    ],
    "transcription": [
        ("transcript_json", "transcript.json"),
    ],
    "clip_detection": [
        ("clip_candidates", "candidates.json"),
    ],
}


class ArtifactReuseManager:
    """
    Determines whether pipeline artifacts can be reused from a prior run.

    Usage:
        reuse_mgr = ArtifactReuseManager()
        existing = reuse_mgr.find_existing("transcription", "abc123")
        if existing:
            skip_transcription()
    """

    def find_existing(
        self, stage: str, video_id: str
    ) -> dict[str, str]:
        """
        Find existing artifacts for a stage that can be reused.

        Args:
            stage: Pipeline stage name.
            video_id: Deterministic video identifier.

        Returns:
            Dict mapping artifact_type to file_path for existing artifacts.
            Empty dict if none found.
        """
        required = STAGE_REQUIRED_ARTIFACTS.get(stage, [])
        found: dict[str, str] = {}

        for artifact_type, filename in required:
            try:
                path = default_path_resolver.resolve(
                    artifact_type, video_id, filename
                )
                if path.exists():
                    found[artifact_type] = str(path)
            except Exception:
                pass

        return found

    def all_artifacts_exist(self, stage: str, video_id: str) -> bool:
        """
        Check if ALL required artifacts for a stage exist.

        Returns True only if every required artifact type has a file.
        """
        required = STAGE_REQUIRED_ARTIFACTS.get(stage, [])
        if not required:
            return False

        for artifact_type, filename in required:
            try:
                path = default_path_resolver.resolve(
                    artifact_type, video_id, filename
                )
                if not path.exists():
                    return False
            except Exception:
                return False

        return True


# Module-level default instance
default_artifact_reuse = ArtifactReuseManager()


def find_existing_artifacts(stage: str, video_id: str) -> dict[str, str]:
    """Convenience: find existing artifacts for reuse."""
    return default_artifact_reuse.find_existing(stage, video_id)


def reuse_or_create(
    stage: str,
    video_id: str,
    create_func: Any,
    *args: Any,
    **kwargs: Any,
) -> tuple[bool, Any]:
    """
    Try to reuse existing artifacts, falling back to creating new ones.

    Args:
        stage: Pipeline stage name.
        video_id: Deterministic video identifier.
        create_func: Function to call if artifacts don't exist.
        *args, **kwargs: Passed to create_func.

    Returns:
        Tuple of (reused: bool, result: Any).
        reused=True if existing artifacts were found.
    """
    existing = find_existing_artifacts(stage, video_id)
    if existing:
        return True, existing

    result = create_func(*args, **kwargs)
    return False, result
