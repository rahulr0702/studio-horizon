"""
services/segment_intelligence/models.py

Pydantic v2 models for the Segment Intelligence Engine.

Defines the semantic segment data model, boundary types, and the
SegmentLayer that is stored in the Video Intelligence Graph.

Design:
  - SemanticSegment has hierarchical parent/child references for tree assembly.
  - BoundaryType classifies the nature of each segment boundary (HARD, SOFT, etc.).
  - Signal weights are derived from ContentProcessingProfile at runtime.
  - Every segment includes signals dict for explainability and future ML training.
  - Partial population is natural — all collections default to empty.
  - No inference logic — pure data containers.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import TYPE_CHECKING, Optional

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from services.video_intelligence_graph.models import TimeRange


class SegmentType(str, Enum):
    """Hierarchical segment types that the engine can produce."""
    TOPIC = "topic"
    SPEAKER = "speaker"
    SCENE = "scene"
    EMOTION = "emotion"
    STORY_BEAT = "story_beat"
    STRUCTURAL = "structural"


class BoundaryType(str, Enum):
    """Taxonomy of segment boundary characteristics.

    Each boundary type indicates what signals contributed to the split.
    A single boundary can have multiple types (e.g., HARD + VISUAL).
    """
    HARD = "hard"
    SOFT = "soft"
    STRUCTURAL = "structural"
    VISUAL = "visual"
    EMOTIONAL = "emotional"
    SPEAKER = "speaker"
    TIME = "time"


class SegmentBoundary(BaseModel):
    """A detected boundary between semantic segments.

    Records the time, strength, contributing signals, and boundary types
    for explainability and future ML training.
    """
    time: float = Field(..., ge=0.0, description="Boundary time in seconds")
    boundary_types: list[BoundaryType] = Field(default_factory=list)
    strength: float = Field(default=0.0, ge=0.0, le=1.0)
    signals: dict[str, float] = Field(default_factory=dict)
    label: Optional[str] = None


class SemanticSegment(BaseModel):
    """A single semantic segment within a video.

    Segments form a hierarchy: a TOPIC may contain SCENE segments,
    which may contain STORY_BEAT segments. The hierarchy is expressed
    via parent/child segment ID references.
    """
    segment_id: str
    video_id: str
    segment_index: int = Field(..., ge=0)
    time_range: TimeRange
    segment_type: SegmentType = SegmentType.STRUCTURAL
    boundary_types: list[BoundaryType] = Field(default_factory=list)
    description: str = ""
    embedding: Optional[list[float]] = None
    parent_segment_id: Optional[str] = None
    child_segment_ids: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    signals: dict[str, float] = Field(default_factory=dict)
    transcript_excerpt: str = ""
    speaker: Optional[str] = None

    @property
    def duration(self) -> float:
        return self.time_range.duration


class SegmentLayer(BaseModel):
    """Complete segment intelligence output for one video.

    Stores all detected semantic segments, their boundaries, signal
    weights used during computation, and processing metadata. This is
    the layer stored in the Video Intelligence Graph.

    Populated by SegmentIntelligenceEngine after content routing and
    feature extraction. Consumers: TopicEngine, SpeakerEngine, SceneEngine,
    EmotionEngine, StoryEngine, CandidateGeneration, RankingEngine.
    """
    schema_version: int = Field(default=1, ge=1)
    video_id: str
    segments: list[SemanticSegment] = Field(default_factory=list)
    boundaries: list[SegmentBoundary] = Field(default_factory=list)
    total_segments: int = 0
    has_hierarchy: bool = False
    signal_weights: dict[str, float] = Field(default_factory=dict)
    engine_version: str = "1.0"
    elapsed_seconds: Optional[float] = Field(default=None, ge=0.0)
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class SegmentConfig(BaseModel):
    """Configuration for the Segment Intelligence Engine.

    Controls thresholds for boundary detection and segment assembly.
    Signal weights are derived from the ContentProcessingProfile at
    runtime — this config only controls sensitivity and limits.
    """
    enabled: bool = True
    min_boundary_strength: float = Field(default=0.15, ge=0.0, le=1.0)
    min_segment_duration: float = Field(default=1.0, ge=0.0)
    max_segment_duration: float = Field(default=600.0, ge=1.0)
    max_segments_per_video: int = Field(default=500, ge=1)
    semantic_similarity_threshold: float = Field(default=0.7, ge=0.0, le=1.0)
    pause_boundary_threshold_seconds: float = Field(default=2.0, ge=0.0)
    enable_hierarchy: bool = True


# Resolve forward references for TimeRange
from services.video_intelligence_graph.models import TimeRange  # noqa: E402

SemanticSegment.model_rebuild()
SegmentLayer.model_rebuild()
