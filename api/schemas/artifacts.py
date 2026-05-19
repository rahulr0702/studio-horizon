"""
api/schemas/artifacts.py

Artifact response schemas.

Provides response models for:
  - GET /api/v1/jobs/{id}/artifacts  — list artifacts for a job
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ArtifactResponse(BaseModel):
    """A single file artifact from the pipeline."""

    artifact_id: str = Field(..., description="Unique artifact identifier")
    video_id: str = Field(..., description="Associated video ID")
    artifact_type: str = Field(..., description="Type of artifact (normalized_video, audio, etc.)")
    file_path: str = Field(..., description="Path to artifact file")
    file_size_bytes: int | None = Field(None, description="File size")
    mime_type: str | None = Field(None, description="MIME type")
    sha256_hash: str | None = Field(None, description="SHA-256 content hash")
    created_at: str | None = Field(None, description="Creation timestamp")


class ArtifactListResponse(BaseModel):
    """Response containing a list of artifacts for a job."""

    video_id: str = Field(..., description="Video identifier")
    artifacts: list[ArtifactResponse] = Field(default_factory=list)
    total: int = Field(0, description="Total artifacts")
    total_size_bytes: int = Field(0, description="Sum of all artifact sizes")
