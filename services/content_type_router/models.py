"""
services/content_type_router/models.py

Pydantic v2 models for content type classification and processing profiles.

The Content Type Router produces a ContentRoutingResult containing:
  1. ContentClassification — what type(s) of content this is (multi-label)
  2. ContentProcessingProfile — how downstream modules should behave
  3. Explainability metadata — why each decision was made

Design:
  - Every classification includes confidence, reasoning, and per-signal contributions.
  - ProcessingProfile parameters are floats [0.0, 1.0] or enumerated strings,
    never raw integers, to prevent implicit ordinal assumptions.
  - New content types can be added by extending the ContentType enum.
  - New profile parameters can be added as Optional fields (schema versioning).
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class ContentType(str, Enum):
    """
    Supported video content types.

    Extensible — add new types by appending to this enum.
    The router uses deterministic heuristics and metadata signals;
    future ML replacement should preserve this enum as the output contract.
    """

    PODCAST = "podcast"
    INTERVIEW = "interview"
    LECTURE = "lecture"
    TUTORIAL = "tutorial"
    PRESENTATION = "presentation"
    CODING = "coding"
    GAMING = "gaming"
    SPORTS = "sports"
    NEWS = "news"
    COMMENTARY = "commentary"
    REACTION = "reaction"
    ENTERTAINMENT = "entertainment"
    EDUCATIONAL = "educational"
    EXPLAINER = "explainer"
    VLOG = "vlog"
    DOCUMENTARY = "documentary"
    MOVIE_BREAKDOWN = "movie_breakdown"
    MUSIC = "music"
    LIVESTREAM = "livestream"
    MIXED = "mixed"
    UNKNOWN = "unknown"


class SignalType(str, Enum):
    """
    Types of signals the router can inspect.

    Each signal is optional — the router gracefully handles missing data.
    """

    METADATA_TITLE = "metadata_title"
    METADATA_DESCRIPTION = "metadata_description"
    METADATA_SOURCE_TYPE = "metadata_source_type"
    METADATA_DURATION = "metadata_duration"
    METADATA_TAGS = "metadata_tags"
    TRANSCRIPT_VOCABULARY = "transcript_vocabulary"
    TRANSCRIPT_DIALOGUE_STRUCTURE = "transcript_dialogue_structure"
    TRANSCRIPT_LANGUAGE = "transcript_language"
    TRANSCRIPT_SENTENCE_COMPLEXITY = "transcript_sentence_complexity"
    TRANSCRIPT_SPEAKING_STYLE = "transcript_speaking_style"
    TRANSCRIPT_SEMANTIC_DENSITY = "transcript_semantic_density"
    FEATURE_AUDIO_EVENTS = "feature_audio_events"
    FEATURE_SPEECH_RATIO = "feature_speech_ratio"
    FEATURE_MUSIC_RATIO = "feature_music_ratio"
    FEATURE_SILENCE_RATIO = "feature_silence_ratio"
    FEATURE_PROSODY = "feature_prosody"
    STRUCTURE_SCENE_FREQUENCY = "structure_scene_frequency"
    STRUCTURE_SEGMENT_TYPES = "structure_segment_types"


class SignalContribution(BaseModel):
    """
    One signal's contribution to the routing decision.

    Tracks which signal was used, how strongly it influenced the result,
    and what specific evidence was extracted.
    """
    signal: SignalType
    weight: float = Field(default=0.0, ge=0.0, le=1.0)
    evidence: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class ContentClassification(BaseModel):
    """
    Multi-label classification result for one video.

    The primary type is the most confident classification.
    Secondary types provide additional context (e.g., a tutorial that is
    also a coding video, or a podcast that is also an interview).
    """
    primary_type: ContentType
    secondary_types: list[ContentType] = Field(default_factory=list)
    confidence_per_type: dict[str, float] = Field(default_factory=dict)
    overall_confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description=(
            "Uncalibrated heuristic evidence score. This is not a probability "
            "and must not be compared to calibrated probability thresholds."
        ),
    )
    reasoning: str = ""
    signal_contributions: list[SignalContribution] = Field(default_factory=list)
    calibration_status: str = Field(
        default="uncalibrated_heuristic",
        description=(
            "Whether confidence values have been calibrated against labelled "
            "examples. The current heuristic router has no calibration set."
        ),
    )
    confidence_semantics: str = Field(
        default="heuristic_evidence_score_not_probability",
        description=(
            "Machine-readable description of what overall_confidence means."
        ),
    )


class ProcessingPriority(str, Enum):
    """Processing priority levels for downstream modules."""
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    SKIP = "skip"


class NarrativeStyle(str, Enum):
    """Expected narrative structure of the video."""
    CONVERSATIONAL = "conversational"
    LECTURE = "lecture"
    FAST_PACED = "fast_paced"
    DOCUMENTARY = "documentary"
    NARRATIVE = "narrative"
    TUTORIAL = "tutorial"
    COMMENTARY = "commentary"
    REACTION = "reaction"
    LIVESTREAM = "livestream"
    UNKNOWN = "unknown"


class TopicDetectionStrategy(str, Enum):
    """Strategy for topic detection based on content type."""
    CONVERSATION = "conversation"
    NARRATIVE = "narrative"
    LECTURE = "lecture"
    TUTORIAL = "tutorial"
    DEFAULT = "default"


class StoryDetectionStrategy(str, Enum):
    """Strategy for story/arc detection."""
    NARRATIVE_ARC = "narrative_arc"
    CHAPTER_BASED = "chapter_based"
    SEGMENT_BASED = "segment_based"
    DEFAULT = "default"


class ContentProcessingProfile(BaseModel):
    """
    Processing strategy that tells downstream modules HOW to understand
    this video.

    Every field is a dimensionless weight [0.0, 1.0] or an enumerated
    strategy selector. Downstream modules read this profile to configure
    their own processing.

    Schema versioning ensures backward compatibility when new parameters
    are added as Optional fields.
    """
    schema_version: int = Field(default=1, ge=1)

    # Modality weights — how much to trust each signal source
    conversation_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    visual_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    transcript_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    ocr_weight: float = Field(default=0.0, ge=0.0, le=1.0)
    scene_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    emotion_weight: float = Field(default=0.3, ge=0.0, le=1.0)

    # Module priority — which modules to prioritize
    speaker_tracking_priority: ProcessingPriority = ProcessingPriority.MEDIUM
    scene_detection_priority: ProcessingPriority = ProcessingPriority.MEDIUM

    # Strategy selection
    topic_detection_strategy: TopicDetectionStrategy = TopicDetectionStrategy.DEFAULT
    story_detection_strategy: StoryDetectionStrategy = StoryDetectionStrategy.DEFAULT

    # Expected characteristics
    expected_narrative_style: NarrativeStyle = NarrativeStyle.UNKNOWN
    expected_clip_style: str = "default"
    expected_hook_characteristics: list[str] = Field(default_factory=list)
    expected_ending_characteristics: list[str] = Field(default_factory=list)
    expected_highlight_behaviour: str = "default"


class ContentRoutingResult(BaseModel):
    """
    Complete output of the Content Type Router for one video.

    Contains the classification, the processing profile, and full
    explainability metadata. Stored as a new layer in the Video Brain.
    """
    schema_version: int = Field(default=1, ge=1)
    video_id: str
    classification: ContentClassification
    processing_profile: ContentProcessingProfile
    router_version: str = "1.0"
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    elapsed_seconds: Optional[float] = Field(default=None, ge=0.0)


class RouterConfig(BaseModel):
    """
    Configuration for the Content Type Router.

    Controls threshold values and default behaviour when signals
    are missing. Signal weights are currently hardcoded in the
    individual analyzer functions — future ML alternatives should
    override the entire analyzer interface, not individual weights.
    """
    enabled: bool = True
    min_confidence_for_primary: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description=(
            "Reserved for calibrated routing. The current heuristic router "
            "does not enforce this threshold; see the calibration tests."
        ),
    )
    min_confidence_for_secondary: float = Field(default=0.15, ge=0.0, le=1.0)
    unknown_confidence_threshold: float = Field(default=0.2, ge=0.0, le=1.0)
