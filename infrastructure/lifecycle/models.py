from __future__ import annotations

from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field


class AssetType(str, Enum):
    RAW_MEDIA = "raw_media"
    NORMALIZED_VIDEO = "normalized_video"
    AUDIO = "audio"
    TRANSCRIPT_JSON = "transcript_json"
    TRANSCRIPT_SRT = "transcript_srt"
    TRANSCRIPT_VTT = "transcript_vtt"
    CLIP_CANDIDATES = "clip_candidates"
    RENDERED_CLIP = "rendered_clip"
    EXPORT = "export"
    THUMBNAIL = "thumbnail"
    TEMP = "temp"
    METADATA = "metadata"
    LOG = "log"


class AssetDescriptor(BaseModel):
    artifact_type: AssetType
    video_id: str
    filename: str
    path: Path
    size_bytes: int = 0
    sha256: Optional[str] = None
    created_at: Optional[datetime] = None
    modified_at: Optional[datetime] = None


class AssetRelationship(BaseModel):
    dependent: AssetType
    dependency: AssetType


ALL_ASSET_RELATIONSHIPS: list[AssetRelationship] = [
    AssetRelationship(dependent=AssetType.RENDERED_CLIP, dependency=AssetType.NORMALIZED_VIDEO),
    AssetRelationship(dependent=AssetType.RENDERED_CLIP, dependency=AssetType.CLIP_CANDIDATES),
    AssetRelationship(dependent=AssetType.EXPORT, dependency=AssetType.RENDERED_CLIP),
    AssetRelationship(dependent=AssetType.TRANSCRIPT_JSON, dependency=AssetType.AUDIO),
    AssetRelationship(dependent=AssetType.TRANSCRIPT_SRT, dependency=AssetType.AUDIO),
    AssetRelationship(dependent=AssetType.TRANSCRIPT_VTT, dependency=AssetType.AUDIO),
    AssetRelationship(dependent=AssetType.AUDIO, dependency=AssetType.NORMALIZED_VIDEO),
    AssetRelationship(dependent=AssetType.NORMALIZED_VIDEO, dependency=AssetType.RAW_MEDIA),
    AssetRelationship(dependent=AssetType.CLIP_CANDIDATES, dependency=AssetType.NORMALIZED_VIDEO),
    AssetRelationship(dependent=AssetType.CLIP_CANDIDATES, dependency=AssetType.TRANSCRIPT_JSON),
    AssetRelationship(dependent=AssetType.THUMBNAIL, dependency=AssetType.NORMALIZED_VIDEO),
]


class CleanupAction(BaseModel):
    asset: AssetDescriptor
    reason: str = ""
    dry_run: bool = True


class CleanupResult(BaseModel):
    total_found: int = 0
    total_removed: int = 0
    total_errors: int = 0
    actions: list[CleanupAction] = Field(default_factory=list)
    dry_run: bool = True


class StorageSummary(BaseModel):
    artifact_type: AssetType
    file_count: int = 0
    total_size_bytes: int = 0
    video_count: int = 0


class DependencyValidationResult(BaseModel):
    asset_type: AssetType
    video_id: str
    has_dependents: bool = False
    dependent_types: list[AssetType] = Field(default_factory=list)
    dependent_assets: list[AssetDescriptor] = Field(default_factory=list)
    is_valid: bool = True
    message: str = ""
