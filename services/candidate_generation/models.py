"""
services/candidate_generation/models.py

Pydantic v2 models for the Candidate Generation Engine.

Defines the generation strategy taxonomy, candidate clip model, strategy
outputs, aggregated profile, and the CandidateGenerationLayer stored in
the Video Intelligence Graph.

Design:
  - GenerationStrategyType is an open enum — new strategies can be added
    without breaking consumers.
  - CandidateClip references segment / story-beat / topic / speaker /
    scene / emotion IDs rather than duplicating their data.
  - generation_confidence reflects confidence in the GENERATION strategy,
    NOT a ranking or quality score.
  - No ranking, engagement, virality, or quality fields exist here.
  - CandidateGenerationLayer is the NEW reasoning output — the legacy
    CandidateLayer (ClipCandidateV2) remains untouched for backward
    compatibility.
  - All models follow the same forward-reference pattern as other layers.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import TYPE_CHECKING, Any, Optional

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from services.video_intelligence_graph.models import TimeRange


class GenerationStrategyType(str, Enum):
    """Independent generation strategies for candidate discovery.

    Each strategy answers "what moments should be candidates?" from a
    different reasoning perspective. New strategies can be added by
    appending to this enum.
    """
    STORY_HOOK = "story_hook"
    STORY_CLIMAX = "story_climax"
    STORY_REVELATION = "story_revelation"
    STORY_RESOLUTION = "story_resolution"
    STORY_TURNING_POINT = "story_turning_point"
    EMOTION_PEAK = "emotion_peak"
    EMOTION_RAPID_CHANGE = "emotion_rapid_change"
    EMOTION_CELEBRATION = "emotion_celebration"
    EMOTION_LAUGHTER = "emotion_laughter"
    EMOTION_SUSPENSE = "emotion_suspense"
    TOPIC_CHANGE = "topic_change"
    TOPIC_HIGH_VALUE_EXPLANATION = "topic_high_value_explanation"
    TOPIC_LONG_EXPLANATION = "topic_long_explanation"
    TOPIC_QA_PAIR = "topic_qa_pair"
    SPEAKER_GUEST_RESPONSE = "speaker_guest_response"
    SPEAKER_EXCHANGE = "speaker_exchange"
    SPEAKER_INTERRUPTION = "speaker_interruption"
    SPEAKER_MONOLOGUE = "speaker_monologue"
    SPEAKER_DEBATE = "speaker_debate"
    SCENE_VISUAL_CHANGE = "scene_visual_change"
    SCENE_PRODUCT_DEMO = "scene_product_demo"
    SCENE_GAMEPLAY_HIGHLIGHT = "scene_gameplay_highlight"
    SCENE_PRESENTATION_SLIDE = "scene_presentation_slide"
    SCENE_CODE_DEMONSTRATION = "scene_code_demonstration"
    HYBRID_STORY_EMOTION_SPEAKER = "hybrid_story_emotion_speaker"
    HYBRID_TOPIC_SCENE = "hybrid_topic_scene"
    HYBRID_CLIMAX_MULTI_SPEAKER = "hybrid_climax_multi_speaker"


class CandidateClip(BaseModel):
    """A moment that deserves consideration as a potential clip.

    This is NOT a ranked or scored clip. It is a candidate that may
    survive or be eliminated during Ranking. generation_confidence
    reflects the confidence of the GENERATION STRATEGY, not the
    clip's quality.

    References existing intelligence graph entities rather than
    duplicating their data.
    """
    candidate_id: str
    video_id: str
    start_time: float = Field(..., ge=0.0)
    end_time: float = Field(..., ge=0.0)
    referenced_segment_ids: list[str] = Field(default_factory=list)
    referenced_story_beat_ids: list[str] = Field(default_factory=list)
    referenced_topic_ids: list[str] = Field(default_factory=list)
    referenced_speaker_ids: list[str] = Field(default_factory=list)
    referenced_scene_ids: list[str] = Field(default_factory=list)
    referenced_emotion_segment_ids: list[str] = Field(default_factory=list)
    generation_strategies_used: list[str] = Field(default_factory=list)
    generation_reason: str = ""
    supporting_evidence: dict[str, Any] = Field(default_factory=dict)
    generation_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def duration(self) -> float:
        return self.end_time - self.start_time


class StrategySummary(BaseModel):
    """Output summary for one generation strategy.

    Records which strategy ran, how many candidates it produced,
    and a brief explanation of its findings.
    """
    strategy_type: GenerationStrategyType
    candidates_generated: int = 0
    explanation: str = ""
    signal_contributions: dict[str, float] = Field(default_factory=dict)


class GenerationProfile(BaseModel):
    """Aggregated profile of the candidate generation process.

    Summarises what was generated, by which strategies, and basic
    coverage metrics — no ranking or quality scores.
    """
    video_id: str
    total_candidates: int = 0
    strategies_used: list[str] = Field(default_factory=list)
    strategy_summaries: list[StrategySummary] = Field(default_factory=list)
    total_duration_seconds: float = 0.0
    average_candidate_duration: float = 0.0
    temporal_coverage_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    unique_segments_referenced: int = 0
    unique_story_beats_referenced: int = 0
    unique_topics_referenced: int = 0
    unique_speakers_referenced: int = 0
    unique_scenes_referenced: int = 0
    has_candidates: bool = False


class CandidateGenerationLayer(BaseModel):
    """Complete candidate generation output for one video.

    Stores all generated candidates, strategy summaries, aggregated
    profile, and processing metadata. This is the NEW reasoning layer
    stored in the Video Intelligence Graph — distinct from the legacy
    CandidateLayer (ClipCandidateV2 / ClipDetector).

    Populated by CandidateGenerationEngine after story understanding.
    Consumers: Ranking Engine (scoring + selection), API layer
    (candidate exploration), analytics (generation coverage).

    This is Studio Horizon's FIRST decision-making layer — it decides
    "which moments deserve consideration."
    """
    schema_version: int = Field(default=1, ge=1)
    video_id: str
    candidates: list[CandidateClip] = Field(default_factory=list)
    profile: GenerationProfile = Field(default_factory=lambda: GenerationProfile(video_id=""))
    total_candidates: int = 0
    strategies_run: list[str] = Field(default_factory=list)
    engine_version: str = "1.0"
    elapsed_seconds: Optional[float] = Field(default=None, ge=0.0)
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class GenerationConfig(BaseModel):
    """Configuration for the Candidate Generation Engine.

    Controls thresholds, limits, and which strategies are enabled.
    """
    enabled: bool = True
    min_candidate_duration: float = Field(default=1.0, ge=0.0)
    max_candidate_duration: float = Field(default=120.0, ge=1.0)
    max_candidates_total: int = Field(default=100, ge=1)
    max_candidates_per_strategy: int = Field(default=20, ge=1)
    overlap_threshold_for_merge: float = Field(default=0.7, ge=0.0, le=1.0)
    enable_story_strategy: bool = True
    enable_emotion_strategy: bool = True
    enable_topic_strategy: bool = True
    enable_speaker_strategy: bool = True
    enable_scene_strategy: bool = True
    enable_hybrid_strategy: bool = True
    story_importance_threshold: float = Field(default=0.4, ge=0.0, le=1.0)
    emotion_intensity_threshold: float = Field(default=0.4, ge=0.0, le=1.0)
    min_monologue_segments: int = Field(default=3, ge=1)
    max_speaker_exchange_gap: float = Field(default=5.0, ge=0.0)
    hybrid_importance_threshold: float = Field(default=0.5, ge=0.0, le=1.0)


# Resolve forward references
from services.video_intelligence_graph.models import TimeRange  # noqa: E402

CandidateClip.model_rebuild()
StrategySummary.model_rebuild()
GenerationProfile.model_rebuild()
CandidateGenerationLayer.model_rebuild()
