"""
services/scene_intelligence/models.py

Pydantic v2 models for the Scene Intelligence Engine.

Defines an extensible scene type taxonomy, per-scene segments, aggregated
profiles, and the SceneLayer stored in the Video Intelligence Graph.

Design:
  - SceneType is an open enum — new types can be added without breaking
    consumers (unknown is the safe fallback).
  - SceneSegment references segment / topic / speaker IDs rather than
    duplicating their data (prefer references over duplication).
  - SceneProfile aggregates count / duration / confidence by scene type.
  - metadata dict on SceneSegment is extensible for future CV model
    attributes (dominant colour, motion magnitude, text regions, etc.).
  - SceneLayer follows the same forward-reference pattern as TopicLayer,
    SpeakerLayer, and SegmentLayer for the TimeRange import.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import TYPE_CHECKING, Any, Optional

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from services.video_intelligence_graph.models import TimeRange


class SceneType(str, Enum):
    """Extensible scene classification taxonomy.

    V1 covers the most common video scene types. New types can be added
    by appending to this enum — consumers must handle unknown gracefully.
    """
    TALKING_HEAD = "talking_head"
    INTERVIEW = "interview"
    ZOOM_CALL = "zoom_call"
    PRESENTATION = "presentation"
    SLIDES = "slides"
    SCREEN_RECORDING = "screen_recording"
    CODE_EDITOR = "code_editor"
    GAMEPLAY = "gameplay"
    PRODUCT_DEMO = "product_demo"
    WHITEBOARD = "whiteboard"
    ANIMATION = "animation"
    DOCUMENTARY_FOOTAGE = "documentary_footage"
    OUTDOOR = "outdoor"
    INDOOR = "indoor"
    B_ROLL = "b_roll"
    REACTION = "reaction"
    SPLIT_SCREEN = "split_screen"
    MULTI_CAMERA = "multi_camera"
    PICTURE_IN_PICTURE = "picture_in_picture"
    TITLE_CARD = "title_card"
    TRANSITION = "transition"
    UNKNOWN = "unknown"


class SceneTransition(BaseModel):
    """A detected visual transition at a scene boundary."""
    time: float = Field(..., ge=0.0)
    transition_type: str = "cut"
    strength: float = Field(default=0.5, ge=0.0, le=1.0)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)


class SceneSegment(BaseModel):
    """A single scene segment describing the visual environment.

    Each SceneSegment answers "what visual environment exists during
    this time window?" It references (rather than duplicates) the
    semantic segments, topics, and speakers active during the scene.
    """
    scene_id: str
    video_id: str
    scene_index: int = Field(..., ge=0)
    scene_type: SceneType = SceneType.UNKNOWN
    start: float = Field(..., ge=0.0)
    end: float = Field(..., ge=0.0)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    dominant_visual_context: str = ""
    visual_complexity: float = Field(default=0.5, ge=0.0, le=1.0)
    detected_transitions: list[SceneTransition] = Field(default_factory=list)
    segment_ids: list[str] = Field(default_factory=list)
    topic_ids: list[str] = Field(default_factory=list)
    speaker_ids: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def duration(self) -> float:
        return self.end - self.start


class SceneProfile(BaseModel):
    """Aggregated statistics for one scene type across the video."""
    scene_type: SceneType
    count: int = 0
    total_duration: float = 0.0
    average_confidence: float = 0.0
    scene_ids: list[str] = Field(default_factory=list)


class SceneLayer(BaseModel):
    """Complete scene intelligence output for one video.

    Stores all detected scene segments, their classification, aggregated
    profiles by type, and processing metadata. This is the layer stored
    in the Video Intelligence Graph.

    Populated by SceneIntelligenceEngine after segmentation and topic
    clustering. Consumers: rendering engine, candidate generation,
    thumbnail selection, downstream analytics.
    """
    schema_version: int = Field(default=1, ge=1)
    video_id: str
    scenes: list[SceneSegment] = Field(default_factory=list)
    timeline: list[SceneSegment] = Field(default_factory=list)
    profiles: list[SceneProfile] = Field(default_factory=list)
    total_scenes: int = 0
    has_scene_changes: bool = False
    signal_weights: dict[str, float] = Field(default_factory=dict)
    engine_version: str = "1.0"
    elapsed_seconds: Optional[float] = Field(default=None, ge=0.0)
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class SceneConfig(BaseModel):
    """Configuration for the Scene Intelligence Engine.

    Controls sensitivity, limits, and behaviour. Signal weights are
    derived from the ContentProcessingProfile at runtime — this config
    only controls hard limits.
    """
    enabled: bool = True
    min_scene_duration: float = Field(default=1.0, ge=0.0)
    max_scenes: int = Field(default=100, ge=1)
    enable_transition_detection: bool = True


# Resolve forward references
from services.video_intelligence_graph.models import TimeRange  # noqa: E402

SceneSegment.model_rebuild()
SceneProfile.model_rebuild()
SceneLayer.model_rebuild()
