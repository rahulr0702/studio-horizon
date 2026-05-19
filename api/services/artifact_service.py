"""
api/services/artifact_service.py

Artifact service — handles artifact retrieval and listing.

Provides:
  - list_artifacts: get all artifacts for a job
  - get_artifact: get specific artifact by ID
  - get_artifact_download_url: generate download URL (future: signed URLs)
"""

from __future__ import annotations

from api.schemas.artifacts import ArtifactListResponse, ArtifactResponse
from infrastructure.database.repository import default_repository


class ArtifactService:
    """
    Business logic for artifact operations.

    Retrieves artifact metadata from the database and formats
    responses for the API layer.
    """

    def list_artifacts(self, video_id: str) -> ArtifactListResponse | None:
        """
        List all artifacts for a given video ID.

        Args:
            video_id: Deterministic video identifier.

        Returns:
            ArtifactListResponse if artifacts found, None if job doesn't exist.
        """
        # Verify job exists
        job = default_repository.get_job(video_id)
        if job is None:
            return None

        records = default_repository.get_artifacts(video_id)

        artifacts = [
            ArtifactResponse(
                artifact_id=r.artifact_id,
                video_id=r.video_id,
                artifact_type=r.artifact_type,
                file_path=r.file_path,
                file_size_bytes=r.file_size_bytes,
                mime_type=r.mime_type,
                sha256_hash=r.sha256_hash,
                created_at=_format_dt(r.created_at),
            )
            for r in records
        ]

        total_size = sum(
            r.file_size_bytes for r in records if r.file_size_bytes is not None
        )

        return ArtifactListResponse(
            video_id=video_id,
            artifacts=artifacts,
            total=len(artifacts),
            total_size_bytes=total_size,
        )


def _format_dt(dt) -> str | None:
    if dt is None:
        return None
    if hasattr(dt, "isoformat"):
        return dt.isoformat()
    return str(dt)


# Module-level default instance
default_artifact_service = ArtifactService()
