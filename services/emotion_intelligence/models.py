"""
services/emotion_intelligence/models.py

Pydantic v2 models for the Emotion Intelligence Engine.

Describes how emotional energy evolves throughout a video per semantic
segment. Answers "how emotionally intense is each segment?" — not
"What emotion label is this?"

Design:
  - EnergyState is an open enum describing observable communication
    dynamics (energy levels, not subjective emotions).
  - EmotionSegment references segment / speaker IDs rather than
    duplicating their data (prefer references over duplication).
  - emotional_intensity is the primary output (0.0-1.0 normalized).
  - dominant_energy_state is a descriptive label derived from
    intensity + signal context.
  - supporting_evidence dict allows future ML models to attach
    per-signal contributions without schema changes.
  - EmotionLayer follows the same forward-reference pattern as
    TopicLayer, SpeakerLayer, SceneLayer, and SegmentLayer.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import TYPE_CHECKING, Any, Optional

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from services.video_intelligence_graph.models import TimeRange


class EnergyState(str, Enum):
    """Observable communication dynamics describing emotional energy.

    These describe WHERE on the energy/arousal spectrum a segment falls,
    NOT subjective emotional labels. New states can be added without
    breaking consumers (handlers must treat unknown gracefully).

    Energy spectrum (low → high):
      CALM, NEUTRAL, REFLECTIVE, ENGAGED, EXCITED,
      SUSPENSEFUL, INTENSE, DRAMATIC, HUMOROUS, CELEBRATORY
    """
    CALM = "calm"
    NEUTRAL = "neutral"
    REFLECTIVE = "reflective"
    ENGAGED = "engaged"
    EXCITED = "excited"
    SUSPENSEFUL = "suspenseful"
    INTENSE = "intense"
    DRAMATIC = "dramatic"
    HUMOROUS = "humorous"
    CELEBRATORY = "celebratory"
    UNKNOWN = "unknown"


class EmotionSegment(BaseModel):
    """Emotional energy for one semantic segment.

    Each EmotionSegment answers "how intense is the emotional energy
    during this time window?" It references the semantic segment,
    speaker IDs, and topic IDs rather than duplicating their data.
    """
    emotion_segment_id: str
    video_id: str
    segment_index: int = Field(..., ge=0)
    segment_id: str = ""
    speaker_ids: list[str] = Field(default_factory=list)
    topic_ids: list[str] = Field(default_factory=list)
    start: float = Field(..., ge=0.0)
    end: float = Field(..., ge=0.0)
    emotional_intensity: float = Field(default=0.0, ge=0.0, le=1.0)
    dominant_energy_state: EnergyState = EnergyState.UNKNOWN
    energy_state_progression: list[EnergyState] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    supporting_evidence: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def duration(self) -> float:
        return self.end - self.start


class EmotionProfile(BaseModel):
    """Aggregated emotional energy profile for the entire video.

    Summarises the overall emotional dynamics without per-segment
    detail — useful for analytics, thumbnails, and recommendations.
    """
    video_id: str
    overall_intensity: float = Field(default=0.0, ge=0.0, le=1.0)
    peak_intensity: float = Field(default=0.0, ge=0.0, le=1.0)
    average_intensity: float = Field(default=0.0, ge=0.0, le=1.0)
    intensity_std: float = Field(default=0.0, ge=0.0, le=1.0)
    peak_segment_ids: list[str] = Field(default_factory=list)
    intensity_range_min: float = Field(default=0.0, ge=0.0, le=1.0)
    intensity_range_max: float = Field(default=0.0, ge=0.0, le=1.0)
    dominant_energy_distribution: dict[str, float] = Field(default_factory=dict)
    segment_count: int = 0
    has_intensity_variation: bool = False


class EmotionLayer(BaseModel):
    """Complete emotional energy layer for one video.

    Stores per-segment emotional intensity, aggregated profile, energy
    state classification, and processing metadata. This is the layer
    stored in the Video Intelligence Graph.

    Populated by EmotionIntelligenceEngine after segmentation and scene
    classification. Consumers: Story Intelligence, clip generation,
    rendering engine, analytics.
    """
    schema_version: int = Field(default=1, ge=1)
    video_id: str
    segments: list[EmotionSegment] = Field(default_factory=list)
    profile: EmotionProfile = Field(default_factory=lambda: EmotionProfile(video_id=""))
    timeline: list[EmotionSegment] = Field(default_factory=list)
    total_segments: int = 0
    signal_weights: dict[str, float] = Field(default_factory=dict)
    engine_version: str = "1.0"
    elapsed_seconds: Optional[float] = Field(default=None, ge=0.0)
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class EmotionConfig(BaseModel):
    """Configuration for the Emotion Intelligence Engine.

    Controls sensitivity, limits, and behaviour. Signal weights are
    derived from the ContentProcessingProfile at runtime — this config
    only controls hard limits and default thresholds.
    """
    enabled: bool = True
    min_segment_duration: float = Field(default=0.5, ge=0.0)
    max_segments: int = Field(default=200, ge=1)
    intensity_boost_multiplier: float = Field(default=1.0, ge=0.0, le=2.0)
    prosody_weight: float = Field(default=0.4, ge=0.0, le=1.0)
    audio_event_weight: float = Field(default=0.3, ge=0.0, le=1.0)
    content_baseline_weight: float = Field(default=0.3, ge=0.0, le=1.0)


# Resolve forward references
from services.video_intelligence_graph.models import TimeRange  # noqa: E402

EmotionSegment.model_rebuild()
EmotionProfile.model_rebuild()
EmotionLayer.model_rebuild()
