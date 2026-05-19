"""
contracts/clip_contracts.py

Canonical output contracts for clip_detection_engine.

Downstream modules (subtitle_engine, upload_automation, analytics)
consume ClipCandidate and RankedClipCollection.

Design decisions:
1. DETERMINISTIC clip_id — sha256(video_id + start_time + end_time)[:16]
2. engagement_score is the canonical ranking signal (0.0–1.0)
3. reasons[] is human-readable — for debugging, UI display, and analytics
4. ranking_metadata carries component scores so callers can re-weight
5. All timestamps are float seconds from video start
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

SCHEMA_VERSION = "1.0"


def make_clip_id(video_id: str, start_time: float, end_time: float) -> str:
    """Deterministic clip ID. Same inputs always produce the same ID."""
    key = f"{video_id}:clip:{start_time:.3f}:{end_time:.3f}"
    return hashlib.sha256(key.encode()).hexdigest()[:16]


class RankingMetadata(BaseModel):
    """Component scores that feed into engagement_score. Useful for analytics and UI breakdowns."""
    density_score: float = Field(default=0.0, ge=0.0, le=1.0)
    pacing_score: float = Field(default=0.0, ge=0.0, le=1.0)
    keyword_score: float = Field(default=0.0, ge=0.0, le=1.0)
    silence_penalty: float = Field(default=0.0, ge=0.0, le=1.0)
    energy_score: float = Field(default=0.0, ge=0.0, le=1.0)
    viral_score: float = Field(default=0.0, ge=0.0, le=1.0)


class ClipCandidate(BaseModel):
    """A single detected clip candidate with engagement scoring."""
    clip_id: str
    video_id: str
    start_time: float = Field(..., ge=0.0)
    end_time: float = Field(..., ge=0.0)
    transcript_excerpt: str
    engagement_score: float = Field(..., ge=0.0, le=1.0)
    reasons: List[str] = Field(default_factory=list)
    rank: int = Field(default=0, ge=0)
    segment_indices: List[int] = Field(default_factory=list)
    ranking_metadata: RankingMetadata = Field(default_factory=RankingMetadata)

    @model_validator(mode="after")
    def end_after_start(self) -> ClipCandidate:
        if self.end_time <= self.start_time:
            raise ValueError(
                f"clip {self.clip_id}: end ({self.end_time}) <= start ({self.start_time})"
            )
        return self

    @property
    def duration(self) -> float:
        return self.end_time - self.start_time

    @field_validator("clip_id")
    @classmethod
    def clip_id_not_empty(cls, v: str) -> str:
        if not v:
            raise ValueError("clip_id must not be empty")
        return v

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump(mode="json")


class RankedClipCollection(BaseModel):
    """The canonical output of clip_detection_engine."""
    video_id: str
    schema_version: str = Field(default=SCHEMA_VERSION)
    clips: List[ClipCandidate] = Field(default_factory=list)
    total_clips: int = 0
    total_duration_seconds: float = 0.0
    pipeline_version: str = "1.0"
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    elapsed_seconds: Optional[float] = None

    @model_validator(mode="after")
    def sync_total_clips(self) -> RankedClipCollection:
        self.total_clips = len(self.clips)
        self.total_duration_seconds = sum(c.duration for c in self.clips)
        return self

    def top_clips(self, n: int = 10) -> List[ClipCandidate]:
        return sorted(self.clips, key=lambda c: c.engagement_score, reverse=True)[:n]

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump(mode="json")


class ClipDetectionStatus(BaseModel):
    """
    Returned by the entrypoint for both success and failure.
    Downstream modules check .success before consuming .result.
    """
    success: bool
    result: Optional[RankedClipCollection] = None
    error: Optional[str] = None
    error_type: Optional[str] = None
    video_id: str
    session_id: Optional[str] = None
    job_id: Optional[str] = None
