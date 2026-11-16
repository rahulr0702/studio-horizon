"""
services/speaker_intelligence/models.py

Pydantic v2 models for the Speaker Intelligence Engine.

Defines speaker roles, speaking turns, per-speaker profiles, and the
SpeakerLayer stored in the Video Intelligence Graph.

Design:
  - SpeakerTurn represents one contiguous speaking turn, referencing
    transcript segment IDs rather than duplicating transcript data.
  - SpeakerProfile aggregates all turns for a single speaker with
    separate identification_confidence and role_confidence.
  - metadata dict on SpeakerProfile is extensible for future analytics
    and presentation without schema changes.
  - SpeakerLayer follows the same forward-reference pattern as
    TopicLayer and SegmentLayer for the TimeRange import.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import TYPE_CHECKING, Any, Optional

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from services.video_intelligence_graph.models import TimeRange


class SpeakerRole(str, Enum):
    HOST = "host"
    GUEST = "guest"
    NARRATOR = "narrator"
    INTERVIEWER = "interviewer"
    INTERVIEWEE = "interviewee"
    MONOLOGUE = "monologue"
    UNKNOWN = "unknown"


class SpeakerTurn(BaseModel):
    turn_id: str
    speaker_id: str
    start: float = Field(..., ge=0.0)
    end: float = Field(..., ge=0.0)
    identification_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    transcript_segment_ids: list[str] = Field(default_factory=list)
    transcript_excerpt: str = ""

    @property
    def duration(self) -> float:
        return self.end - self.start


class SpeakerProfile(BaseModel):
    speaker_id: str
    canonical_id: str
    label: str = ""
    role: SpeakerRole = SpeakerRole.UNKNOWN
    identification_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    role_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    turns: list[SpeakerTurn] = Field(default_factory=list)
    total_duration: float = 0.0
    turn_count: int = 0
    speaking_percentage: float = Field(default=0.0, ge=0.0, le=100.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class SpeakerLayer(BaseModel):
    schema_version: int = Field(default=1, ge=1)
    video_id: str
    speakers: list[SpeakerProfile] = Field(default_factory=list)
    total_speakers: int = 0
    all_turns: list[SpeakerTurn] = Field(default_factory=list)
    total_turns: int = 0
    signal_weights: dict[str, float] = Field(default_factory=dict)
    engine_version: str = "1.0"
    elapsed_seconds: Optional[float] = Field(default=None, ge=0.0)
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class SpeakerConfig(BaseModel):
    enabled: bool = True
    min_turn_duration: float = Field(default=0.3, ge=0.0)
    max_speakers: int = Field(default=20, ge=1)
    min_confidence: float = Field(default=0.0, ge=0.0, le=1.0)


# Resolve forward references
from services.video_intelligence_graph.models import TimeRange  # noqa: E402

SpeakerTurn.model_rebuild()
SpeakerProfile.model_rebuild()
SpeakerLayer.model_rebuild()
