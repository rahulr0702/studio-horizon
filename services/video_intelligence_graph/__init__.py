"""
services/video_intelligence_graph — Video Intelligence Graph Foundation.

Provides the data model, versioning, compatibility adapters, and service
layer for the V2 video understanding pipeline. Each logical layer of the
graph (metadata, transcript, features, structure, candidates, output) is
stored as a typed Pydantic model, persisted as JSONB, and versioned via
SchemaRegistry for safe schema evolution.
"""

from __future__ import annotations

from .models import (
    AnalysisStatus,
    AudioEvent,
    CandidateLayer,
    ClipCandidateV2,
    FeatureLayer,
    FrameObservation,
    GraphMetadata,
    OutputLayer,
    ProsodyPoint,
    SceneCut,
    SegmentStructure,
    SpeechInterval,
    StructureLayer,
    TimeRange,
    TranscriptLayer,
    TranscriptSegment,
    TranscriptWord,
    VideoBrain,
)
from .versioning import GraphLayerType, SchemaRegistry

# Re-export ContentRoutingResult so that VideoBrain consumers get a single import
from services.content_type_router.models import ContentRoutingResult

# Re-export SegmentLayer so that VideoBrain consumers get a single import
from services.segment_intelligence.models import SegmentLayer

# Re-export TopicLayer so that VideoBrain consumers get a single import
from services.topic_intelligence.models import TopicLayer

# Re-export SpeakerLayer so that VideoBrain consumers get a single import
from services.speaker_intelligence.models import SpeakerLayer

# Re-export SceneLayer so that VideoBrain consumers get a single import
from services.scene_intelligence.models import SceneLayer

# Re-export EmotionLayer so that VideoBrain consumers get a single import
from services.emotion_intelligence.models import EmotionLayer

# Re-export StoryLayer so that VideoBrain consumers get a single import
from services.story_intelligence.models import StoryLayer

# Re-export CandidateGenerationLayer so that VideoBrain consumers get a single import
from services.candidate_generation.models import CandidateGenerationLayer

# Re-export CandidateEvaluationLayer so that VideoBrain consumers get a single import
from services.candidate_evaluation.models import CandidateEvaluationLayer

# Re-export CandidateRankingLayer so that VideoBrain consumers get a single import
from services.candidate_ranking.models import CandidateRankingLayer

# Re-export PortfolioSelectionLayer so that VideoBrain consumers get a single import
from services.portfolio_selection.models import PortfolioSelectionLayer

# Re-export BoundaryRefinementLayer so that VideoBrain consumers get a single import
from services.boundary_refinement.models import BoundaryRefinementLayer

# Re-export RenderingLayer so that VideoBrain consumers get a single import
from services.rendering_engine.models import RenderingLayer

__all__ = [
    "AnalysisStatus",
    "AudioEvent",
    "BoundaryRefinementLayer",
    "CandidateEvaluationLayer",
    "CandidateGenerationLayer",
    "CandidateLayer",
    "CandidateRankingLayer",
    "ClipCandidateV2",
    "ContentRoutingResult",
    "EmotionLayer",
    "FeatureLayer",
    "FrameObservation",
    "GraphLayerType",
    "GraphMetadata",
    "OutputLayer",
    "PortfolioSelectionLayer",
    "ProsodyPoint",
    "RenderingLayer",
    "SceneCut",
    "SceneLayer",
    "SegmentLayer",
    "SegmentStructure",
    "SchemaRegistry",
    "SpeakerLayer",
    "SpeechInterval",
    "StoryLayer",
    "StructureLayer",
    "TimeRange",
    "TopicLayer",
    "TranscriptLayer",
    "TranscriptSegment",
    "TranscriptWord",
    "VideoBrain",
]
