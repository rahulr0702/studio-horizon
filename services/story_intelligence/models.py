"""
services/story_intelligence/models.py

Pydantic v2 models for the Story Intelligence Engine.

Defines narrative structure concepts: story phases, beats, transitions,
arcs, and the StoryLayer stored in the Video Intelligence Graph.

Design:
  - StoryPhase is an open enum — new phases can be added without
    breaking consumers (unknown is the safe fallback).
  - StoryBeat references segment / topic / speaker / emotion IDs
    rather than duplicating their data (prefer references over
    duplication).
  - NarrativeTransition captures the relationship between consecutive
    beats — not just "what" but "why" (signal-driven).
  - StoryArc groups beats into high-level narrative arcs detected
    from emotional resets and signal patterns.
  - evidence dict on StoryBeat is extensible for future ML model
    outputs without schema changes.
  - StoryLayer follows the same forward-reference pattern as all
    other intelligence modules.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import TYPE_CHECKING, Any, Optional

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from services.video_intelligence_graph.models import TimeRange


class StoryPhase(str, Enum):
    """Narrative phase labels for story beats.

    V1 covers the most common narrative phases. New phases can be
    added by appending to this enum — consumers must handle unknown
    gracefully.

    These describe WHAT narrative function a beat serves, not how
    good or engaging it is.
    """
    HOOK = "hook"
    INTRODUCTION = "introduction"
    CONTEXT = "context"
    PROBLEM = "problem"
    CONFLICT = "conflict"
    DISCOVERY = "discovery"
    REVELATION = "revelation"
    BUILD_UP = "build_up"
    ESCALATION = "escalation"
    DEMONSTRATION = "demonstration"
    REACTION = "reaction"
    CLIMAX = "climax"
    RESOLUTION = "resolution"
    CONCLUSION = "conclusion"
    CALL_TO_ACTION = "call_to_action"
    UNKNOWN = "unknown"


class NarrativeTransitionType(str, Enum):
    """Types of narrative transitions between consecutive story beats.

    Each transition type captures WHAT changed between beats and is
    derived from the combined signal signature. Multiple types may
    apply simultaneously (e.g., TOPIC_SHIFT + EMOTION_ESCALATION).
    """
    TOPIC_SHIFT = "topic_shift"
    EMOTION_ESCALATION = "emotion_escalation"
    EMOTION_DECELERATION = "emotion_deceleration"
    SCENE_SHIFT = "scene_shift"
    SPEAKER_TRANSITION = "speaker_transition"
    REVELATION = "revelation"
    CONTINUATION = "continuation"
    PAUSE = "pause"


class StoryBeat(BaseModel):
    """A single narrative moment within the video.

    Each StoryBeat answers "why is this moment important in the
    overall story?" It references (rather than duplicates) the
    semantic segments, topics, speakers, scenes, and emotions that
    compose it.

    V1 maps one StoryBeat per semantic segment. Future ML models
    may merge or split segments into beats — the segment_ids list
    supports both cases.
    """
    story_beat_id: str
    video_id: str
    beat_index: int = Field(..., ge=0)
    segment_ids: list[str] = Field(default_factory=list)
    topic_ids: list[str] = Field(default_factory=list)
    speaker_ids: list[str] = Field(default_factory=list)
    scene_ids: list[str] = Field(default_factory=list)
    emotion_segment_ids: list[str] = Field(default_factory=list)
    start: float = Field(..., ge=0.0)
    end: float = Field(..., ge=0.0)
    narrative_phase: StoryPhase = StoryPhase.UNKNOWN
    importance: float = Field(default=0.0, ge=0.0, le=1.0)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    signals: dict[str, float] = Field(default_factory=dict)
    evidence: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def duration(self) -> float:
        return self.end - self.start


class NarrativeTransition(BaseModel):
    """A narrative transition between consecutive story beats.

    Captures the nature of change, its strength, and the signals
    that drove the transition. Multiple transition_types may apply
    to a single beat-pair.
    """
    from_beat_index: int = Field(..., ge=0)
    to_beat_index: int = Field(..., ge=0)
    transition_types: list[NarrativeTransitionType] = Field(default_factory=list)
    transition_strength: float = Field(default=0.0, ge=0.0, le=1.0)
    signals: dict[str, float] = Field(default_factory=dict)
    evidence: dict[str, Any] = Field(default_factory=dict)


class StoryArc(BaseModel):
    """A high-level narrative arc within the video.

    Arcs are detected from the emotional energy landscape: a reset
    in emotional intensity (return to near-baseline) marks a new
    arc boundary. Short videos typically have one arc; longer videos
    may have multiple arcs (e.g., Setup → Confrontation → Resolution).

    References beat indices rather than duplicating beat data.
    """
    arc_index: int = Field(..., ge=0)
    label: str = ""
    arc_type: str = "default"
    start_beat_index: int = Field(..., ge=0)
    end_beat_index: int = Field(..., ge=0)
    peak_beat_index: Optional[int] = None
    beat_count: int = 0
    importance: float = Field(default=0.0, ge=0.0, le=1.0)
    intensity_trend: str = "steady"
    dominant_phase: StoryPhase = StoryPhase.UNKNOWN
    signals: dict[str, float] = Field(default_factory=dict)


class StoryProfile(BaseModel):
    """Aggregated narrative profile for a video.

    Summarises the overall narrative structure without per-beat
    detail — useful for analytics, recommendations, and downstream
    module configuration.
    """
    video_id: str
    total_beats: int = 0
    total_arcs: int = 0
    overall_importance: float = Field(default=0.0, ge=0.0, le=1.0)
    peak_importance: float = Field(default=0.0, ge=0.0, le=1.0)
    average_importance: float = Field(default=0.0, ge=0.0, le=1.0)
    peak_beat_ids: list[str] = Field(default_factory=list)
    phase_distribution: dict[str, float] = Field(default_factory=dict)
    dominant_phase: StoryPhase = StoryPhase.UNKNOWN
    has_narrative_arc: bool = False
    has_climax: bool = False
    narrative_complexity: float = Field(default=0.0, ge=0.0, le=1.0)
    has_intensity_variation: bool = False


class StoryLayer(BaseModel):
    """Complete narrative understanding for one video.

    Stores detected story beats, transitions between beats,
    high-level arcs, aggregated profile, and processing metadata.
    This is the layer stored in the Video Intelligence Graph.

    Populated by StoryIntelligenceEngine after all other intelligence
    modules have run. Consumers: Candidate Generation (narrative-aware
    clip selection), Ranking Engine (story-aware scoring), API layer
    (narrative analytics), export infrastructure (story descriptions).

    This is the FIRST reasoning layer of Studio Horizon — it combines
    every previous intelligence layer into a coherent narrative
    understanding.
    """
    schema_version: int = Field(default=1, ge=1)
    video_id: str
    beats: list[StoryBeat] = Field(default_factory=list)
    arcs: list[StoryArc] = Field(default_factory=list)
    transitions: list[NarrativeTransition] = Field(default_factory=list)
    profile: StoryProfile = Field(default_factory=lambda: StoryProfile(video_id=""))
    total_beats: int = 0
    total_arcs: int = 0
    total_transitions: int = 0
    signal_weights: dict[str, float] = Field(default_factory=dict)
    engine_version: str = "1.0"
    elapsed_seconds: Optional[float] = Field(default=None, ge=0.0)
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class StoryConfig(BaseModel):
    """Configuration for the Story Intelligence Engine.

    Controls thresholds, limits, and behaviour. Signal weights are
    derived from the ContentProcessingProfile at runtime — this
    config only controls hard limits and default thresholds.
    """
    enabled: bool = True
    min_beat_duration: float = Field(default=0.5, ge=0.0)
    max_beats: int = Field(default=200, ge=1)
    importance_prosody_weight: float = Field(default=0.15, ge=0.0, le=1.0)
    importance_audio_event_weight: float = Field(default=0.15, ge=0.0, le=1.0)
    importance_speaker_weight: float = Field(default=0.10, ge=0.0, le=1.0)
    importance_scene_weight: float = Field(default=0.10, ge=0.0, le=1.0)
    importance_emotion_weight: float = Field(default=0.25, ge=0.0, le=1.0)
    importance_topic_change_weight: float = Field(default=0.15, ge=0.0, le=1.0)
    importance_position_weight: float = Field(default=0.10, ge=0.0, le=1.0)
    enable_arc_detection: bool = True
    arc_emotion_reset_threshold: float = Field(default=0.15, ge=0.0, le=1.0)


# Resolve forward references
from services.video_intelligence_graph.models import TimeRange  # noqa: E402

StoryBeat.model_rebuild()
NarrativeTransition.model_rebuild()
StoryArc.model_rebuild()
StoryProfile.model_rebuild()
StoryLayer.model_rebuild()
