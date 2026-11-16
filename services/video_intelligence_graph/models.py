"""
services/video_intelligence_graph/models.py

Canonical Pydantic v2 models for every layer of the Video Intelligence
Graph. Each layer model is self-contained, typed, and versioned.

Design:
  - TimeRange is the universal temporal primitive.
  - Every layer model has a ``schema_version`` field set at construction.
  - Models use ``model_dump(mode="json")`` for JSONB persistence.
  - Partial population is natural — all fields have safe defaults.
  - No inference logic — pure data containers.

Layer ownership (producer → consumer → population stage):
  - METADATA:   MediaFingerprinter → analytics, UI          → job creation
  - TRANSCRIPT: SubtitleEngine     → features, structure    → after transcription
  - FEATURES:   AudioAnalyzer      → structure, candidates  → after audio analysis
  - STRUCTURE:  SceneAnalyzer      → candidates, output     → after scene detection
  - CANDIDATES: ClipDetector       → output, ranking        → after clip detection
  - OUTPUT:     RankingEngine      → UI, export             → after ranking
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Literal, Optional

from pydantic import BaseModel, Field

# Explicit lifecycle for an analysis pass. ``not_run`` means no attempt has
# been made; ``unavailable`` means the media or a required capability is
# absent; ``failed`` means an attempt raised an error. A ``partial`` result
# contains genuine measurements but at least one optional stage was missing.
AnalysisStatus = Literal[
    "not_run",
    "completed",
    "partial",
    "unavailable",
    "failed",
]

if TYPE_CHECKING:
    from services.boundary_refinement.models import BoundaryRefinementLayer
    from services.candidate_evaluation.models import CandidateEvaluationLayer
    from services.candidate_generation.models import CandidateGenerationLayer
    from services.candidate_ranking.models import CandidateRankingLayer
    from services.content_type_router.models import ContentRoutingResult
    from services.emotion_intelligence.models import EmotionLayer
    from services.portfolio_selection.models import PortfolioSelectionLayer
    from services.video_intelligence_graph.decision_trace import (
        DecisionTraceLayer,
    )
    from services.rendering_engine.models import RenderingLayer
    from services.scene_intelligence.models import SceneLayer
    from services.segment_intelligence.models import SegmentLayer
    from services.speaker_intelligence.models import SpeakerLayer
    from services.story_intelligence.models import StoryLayer
    from services.topic_intelligence.models import TopicLayer


# ── Root Object ──────────────────────────────────────────────────────────

class VideoBrain(BaseModel):
    """
    Complete understanding of a single video.

    Composes all graph layers into one root object. Each layer is Optional
    because the graph is populated incrementally — stages add layers as they
    complete. Consumers check presence via ``brain.transcript is not None``
    rather than assuming completeness.

    Design:
      - This is a read-time composite, NOT a storage model.
      - Layers are assembled from JSONB rows on read.
      - Future entities (topics, speakers, stories) will be added as
        new Optional fields when those intelligence modules are built.
      - ``schema_version`` reflects the VideoBrain composite version,
        independent of individual layer schema versions.

    Instantiation:
        brain = VideoBrain.assemble(metadata=..., transcript=...)

    Consumers: API layer, pipeline orchestrator, analytics.
    """
    schema_version: int = Field(default=1, ge=1)
    video_id: str

    # Graph layers (populated incrementally)
    metadata: Optional[GraphMetadata] = None
    transcript: Optional[TranscriptLayer] = None
    features: Optional[FeatureLayer] = None
    structure: Optional[StructureLayer] = None
    candidates: Optional[CandidateLayer] = None
    output: Optional[OutputLayer] = None

    # Intelligence module results (populated by pipeline modules)
    routing: Optional["ContentRoutingResult"] = None
    segments: Optional["SegmentLayer"] = None
    topics: Optional["TopicLayer"] = None
    speakers: Optional["SpeakerLayer"] = None
    scenes: Optional["SceneLayer"] = None
    emotions: Optional["EmotionLayer"] = None
    story: Optional["StoryLayer"] = None
    candidate_generation: Optional["CandidateGenerationLayer"] = None
    candidate_evaluation: Optional["CandidateEvaluationLayer"] = None
    candidate_ranking: Optional["CandidateRankingLayer"] = None
    portfolio_selection: Optional["PortfolioSelectionLayer"] = None
    boundary_refinement: Optional["BoundaryRefinementLayer"] = None
    rendering: Optional["RenderingLayer"] = None
    decision_trace: Optional["DecisionTraceLayer"] = None

    @classmethod
    def assemble(
        cls,
        video_id: str,
        metadata: Optional[GraphMetadata] = None,
        transcript: Optional[TranscriptLayer] = None,
        features: Optional[FeatureLayer] = None,
        structure: Optional[StructureLayer] = None,
        candidates: Optional[CandidateLayer] = None,
        output: Optional[OutputLayer] = None,
        routing: Optional[ContentRoutingResult] = None,
        segments: Optional[SegmentLayer] = None,
        topics: Optional[TopicLayer] = None,
        speakers: Optional[SpeakerLayer] = None,
        scenes: Optional[SceneLayer] = None,
        emotions: Optional[EmotionLayer] = None,
        story: Optional[StoryLayer] = None,
        candidate_generation: Optional[CandidateGenerationLayer] = None,
        candidate_evaluation: Optional[CandidateEvaluationLayer] = None,
        candidate_ranking: Optional[CandidateRankingLayer] = None,
        portfolio_selection: Optional[PortfolioSelectionLayer] = None,
        boundary_refinement: Optional[BoundaryRefinementLayer] = None,
        rendering: Optional[RenderingLayer] = None,
        decision_trace: Optional[DecisionTraceLayer] = None,
    ) -> VideoBrain:
        """Construct a VideoBrain from the available graph layers."""
        return cls(
            video_id=video_id,
            metadata=metadata,
            transcript=transcript,
            features=features,
            structure=structure,
            candidates=candidates,
            output=output,
            routing=routing,
            segments=segments,
            topics=topics,
            speakers=speakers,
            scenes=scenes,
            emotions=emotions,
            story=story,
            candidate_generation=candidate_generation,
            candidate_evaluation=candidate_evaluation,
            candidate_ranking=candidate_ranking,
            portfolio_selection=portfolio_selection,
            boundary_refinement=boundary_refinement,
            rendering=rendering,
            decision_trace=decision_trace,
        )

    @property
    def populated_layers(self) -> list[str]:
        """Names of layers and intelligence modules that are populated."""
        return [
            name for name, val in [
                ("metadata", self.metadata),
                ("transcript", self.transcript),
                ("features", self.features),
                ("structure", self.structure),
                ("candidates", self.candidates),
                ("output", self.output),
                ("routing", self.routing),
                ("segments", self.segments),
                ("topics", self.topics),
                ("speakers", self.speakers),
                ("scenes", self.scenes),
                ("emotions", self.emotions),
                ("story", self.story),
                ("candidate_generation", self.candidate_generation),
                ("candidate_evaluation", self.candidate_evaluation),
                ("candidate_ranking", self.candidate_ranking),
                ("portfolio_selection", self.portfolio_selection),
                ("boundary_refinement", self.boundary_refinement),
                ("rendering", self.rendering),
                ("decision_trace", self.decision_trace),
            ] if val is not None
        ]

    @property
    def is_complete(self) -> bool:
        """True when all 6 graph layers are populated."""
        return all([
            self.metadata is not None,
            self.transcript is not None,
            self.features is not None,
            self.structure is not None,
            self.candidates is not None,
            self.output is not None,
        ])


# ── Primitives ────────────────────────────────────────────────────────────

class TimeRange(BaseModel):
    """A temporal window within a video, in float seconds from start."""
    start: float = Field(..., ge=0.0, description="Start time in seconds")
    end: float = Field(..., ge=0.0, description="End time in seconds")

    @property
    def duration(self) -> float:
        return self.end - self.start


# ── Layer: Metadata ──────────────────────────────────────────────────────

class GraphMetadata(BaseModel):
    """
    Top-level metadata for a video in the intelligence graph.

    Populated by MediaFingerprinter at job creation time.
    Consumers: analytics dashboards, pipeline schedulers, UI.
    """
    schema_version: int = Field(default=1, ge=1)
    video_id: str
    source_url: Optional[str] = None
    source_type: str = "youtube"
    title: Optional[str] = None
    description: Optional[str] = None
    duration_seconds: Optional[float] = None
    content_hash: Optional[str] = None
    file_size_bytes: Optional[int] = None
    resolution: Optional[str] = None
    fps: Optional[float] = None
    language: Optional[str] = None
    ingested_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


# ── Sub-types for TranscriptLayer ─────────────────────────────────────────

class TranscriptWord(BaseModel):
    """A single word with timing and confidence from ASR."""
    word: str
    start: float = Field(..., ge=0.0)
    end: float = Field(..., ge=0.0)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class TranscriptSegment(BaseModel):
    """A sentence or phrase segment with speaker attribution."""
    text: str
    start: float = Field(..., ge=0.0)
    end: float = Field(..., ge=0.0)
    speaker: Optional[str] = None
    words: list[TranscriptWord] = Field(default_factory=list)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class TranscriptLayer(BaseModel):
    """
    Word-level and segment-level transcript data.

    Populated by SubtitleEngine after audio transcription.
    Consumers: FeatureLayer (prosody), StructureLayer (scene boundaries),
    CandidateLayer (keyword matching).
    """
    schema_version: int = Field(default=1, ge=1)
    segments: list[TranscriptSegment] = Field(default_factory=list)
    full_text: str = ""
    word_count: int = 0
    language: Optional[str] = None


# ── Sub-types for FeatureLayer ───────────────────────────────────────────

class ProsodyPoint(BaseModel):
    """A prosodic measurement at a point in time.

    ``time`` is the start of the analysis window in seconds from media start.
    ``energy_db`` is RMS loudness relative to full scale (dBFS). Pitch and
    speaking rate remain ``None`` unless a verified estimator produced them;
    they are never inferred from energy.
    """
    time: float = Field(..., ge=0.0)
    pitch_hz: Optional[float] = None
    energy_db: Optional[float] = None
    speaking_rate_wps: Optional[float] = None


class SpeechInterval(BaseModel):
    """A speech-active interval produced by a verified VAD model.

    Timestamps are seconds from media start. ``confidence`` is the mean VAD
    speech probability over the interval when the backend exposes
    probabilities; it is ``None`` when only interval boundaries are available.
    """
    start: float = Field(..., ge=0.0)
    end: float = Field(..., ge=0.0)
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    source: Optional[str] = None


class AudioEvent(BaseModel):
    """A detected non-speech audio event (music, laughter, silence, etc.)."""
    event_type: str  # "music", "laughter", "silence", "applause", "noise"
    start: float = Field(..., ge=0.0)
    end: float = Field(..., ge=0.0)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    label: Optional[str] = None
    source: Optional[str] = None


class FeatureLayer(BaseModel):
    """
    Audio and visual features extracted from the media.

    Populated by AudioAnalyzer and VisualAnalyzer after normalization.
    Consumers: StructureLayer (scene cuts + audio events → segments),
    CandidateLayer (energy spikes, silence gaps).

    Analysis metadata is explicit so consumers can distinguish measured
    values from missing or failed extraction. Empty collections are valid
    observations (for example, no speech and no detected cuts).
    """
    schema_version: int = Field(default=2, ge=1)
    prosody: list[ProsodyPoint] = Field(default_factory=list)
    audio_events: list[AudioEvent] = Field(default_factory=list)
    average_energy_db: Optional[float] = None
    silence_ratio: Optional[float] = None
    speech_ratio: Optional[float] = None
    music_ratio: Optional[float] = None
    total_audio_events: int = 0

    # Audio analysis metadata
    audio_duration_seconds: Optional[float] = Field(default=None, ge=0.0)
    audio_sample_rate_hz: Optional[int] = Field(default=None, ge=1)
    audio_channels: Optional[int] = Field(default=None, ge=1)
    speech_intervals: list[SpeechInterval] = Field(default_factory=list)
    analysis_status: AnalysisStatus = "not_run"
    analysis_method: Optional[str] = None
    analysis_error: Optional[str] = None
    analysis_limitations: list[str] = Field(default_factory=list)

    @property
    def has_usable_analysis(self) -> bool:
        """Whether the layer contains a completed/partial analysis.

        ``not_run``, ``unavailable`` and ``failed`` layers may be empty or
        contain stale values from an earlier stage. Consumers must check this
        property before interpreting any feature value as a measurement.
        """
        return self.analysis_status in ("completed", "partial")


# ── Sub-types for StructureLayer ─────────────────────────────────────────

class SceneCut(BaseModel):
    """A detected scene change / cut point."""
    time: float = Field(..., ge=0.0)
    cut_type: str = "hard"  # "hard", "fade", "dissolve", "wipe"
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    source: Optional[str] = None


class FrameObservation(BaseModel):
    """A measurable observation from one sampled video frame.

    Timestamps are seconds from media start. Luma values are normalized to
    [0, 1]. ``change_score`` is the mean of normalized luma difference and
    histogram L1/2 distance from the previous sampled frame; it is not a
    semantic scene label or a calibrated probability.
    """
    time: float = Field(..., ge=0.0)
    luma_mean: float = Field(..., ge=0.0, le=1.0)
    luma_std: float = Field(..., ge=0.0, le=1.0)
    luma_difference: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    histogram_distance: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    change_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class SegmentStructure(BaseModel):
    """
    A structural segment of the video (scene, chapter, section).

    Combines visual scene cuts, audio events, and transcript boundaries
    to produce a coherent segment tree.
    """
    segment_index: int = Field(..., ge=0)
    start: float = Field(..., ge=0.0)
    end: float = Field(..., ge=0.0)
    segment_type: str = "scene"  # "scene", "chapter", "section", "title_card"
    label: Optional[str] = None
    description: Optional[str] = None
    scene_cuts: list[SceneCut] = Field(default_factory=list)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class StructureLayer(BaseModel):
    """
    Hierarchical temporal structure of the video.

    Populated by SceneAnalyzer after transcription + feature extraction.
    Consumers: CandidateLayer (scene-aware clip boundaries),
    OutputLayer (segmented clip descriptions).

    Frame observations are sampled measurements, not every decoded frame.
    Their timestamps come from decoded presentation timestamps, so variable
    frame-rate media is handled without assuming ``index / fps``.
    """
    schema_version: int = Field(default=2, ge=1)
    segments: list[SegmentStructure] = Field(default_factory=list)
    total_scene_cuts: int = 0
    total_segments: int = 0

    # Visual analysis metadata
    video_duration_seconds: Optional[float] = Field(default=None, ge=0.0)
    frame_rate: Optional[float] = Field(default=None, gt=0.0)
    width: Optional[int] = Field(default=None, ge=1)
    height: Optional[int] = Field(default=None, ge=1)
    sampled_frame_count: int = Field(default=0, ge=0)
    sample_interval_seconds: Optional[float] = Field(default=None, gt=0.0)
    frames: list[FrameObservation] = Field(default_factory=list)
    analysis_status: AnalysisStatus = "not_run"
    analysis_method: Optional[str] = None
    analysis_error: Optional[str] = None
    analysis_limitations: list[str] = Field(default_factory=list)


# ── Layer: Candidates ────────────────────────────────────────────────────

class ClipCandidateV2(BaseModel):
    """
    V2-enhanced clip candidate with rich reasoning, critique, and review fields.

    Backward-compatible with V1 ClipCandidate via compat.to_v1_compatible().
    New fields: confidence, signals, reasoning_trace, critique, platform_fit,
    human_review.
    """
    clip_id: str
    video_id: str
    start_time: float = Field(..., ge=0.0)
    end_time: float = Field(..., ge=0.0)
    transcript_excerpt: str = ""
    engagement_score: float = Field(default=0.0, ge=0.0, le=1.0)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    reasons: list[str] = Field(default_factory=list)
    rank: int = Field(default=0, ge=0)
    segment_indices: list[int] = Field(default_factory=list)

    # V2-only fields
    signals: dict[str, float] = Field(default_factory=dict)
    reasoning_trace: Optional[str] = None
    critique: Optional[str] = None
    platform_fit: dict[str, float] = Field(default_factory=dict)
    human_review: Optional[dict[str, Any]] = None

    @property
    def duration(self) -> float:
        return self.end_time - self.start_time


class CandidateLayer(BaseModel):
    """
    All clip candidates for a video, including V2-enriched metadata.

    Populated by ClipDetector (V2) after structural segmentation.
    Consumers: OutputLayer (ranking, filtering), compat (V1 rendering).
    """
    schema_version: int = Field(default=1, ge=1)
    candidates: list[ClipCandidateV2] = Field(default_factory=list)
    total_candidates: int = 0
    pipeline_version: str = "2.0"


# ── Layer: Output ────────────────────────────────────────────────────────

class OutputLayer(BaseModel):
    """
    Final ranked and filtered output ready for UI consumption and export.

    Populated by RankingEngine after candidate generation.
    Consumers: API layer, upload_automation, export infrastructure.
    """
    schema_version: int = Field(default=1, ge=1)
    ranked_clips: list[ClipCandidateV2] = Field(default_factory=list)
    total_ranked: int = 0
    total_duration_seconds: float = 0.0
    ranking_strategy: str = "default"
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    elapsed_seconds: Optional[float] = None


# Resolve forward reference for ContentRoutingResult on VideoBrain.
# This runs once at module end after content_type_router is fully loaded.
from services.boundary_refinement.models import BoundaryRefinementLayer  # noqa: E402
from services.candidate_evaluation.models import CandidateEvaluationLayer  # noqa: E402
from services.candidate_generation.models import CandidateGenerationLayer  # noqa: E402
from services.candidate_ranking.models import CandidateRankingLayer  # noqa: E402
from services.content_type_router.models import ContentRoutingResult  # noqa: E402
from services.emotion_intelligence.models import EmotionLayer  # noqa: E402
from services.portfolio_selection.models import PortfolioSelectionLayer  # noqa: E402
from services.rendering_engine.models import RenderingLayer  # noqa: E402
from services.scene_intelligence.models import SceneLayer  # noqa: E402
from services.segment_intelligence.models import SegmentLayer  # noqa: E402
from services.story_intelligence.models import StoryLayer  # noqa: E402
from services.topic_intelligence.models import TopicLayer  # noqa: E402
from services.speaker_intelligence.models import SpeakerLayer  # noqa: E402
from services.video_intelligence_graph.decision_trace import (  # noqa: E402
    DecisionTraceLayer,
)

VideoBrain.model_rebuild()
