"""
services/segment_intelligence — Segment Intelligence Engine.

Creates hierarchical semantic segments from the Video Intelligence Graph.
Each segment represents a coherent unit of content (topic, scene, speaker
turn, story beat, etc.) with typed boundaries and explainable signals.

V1 uses deterministic heuristic signal extraction (word-overlap similarity,
speaker tracking, pause detection, scene cuts). Designed for future ML
replacement via the same output contract.

Consumers: TopicEngine, SpeakerEngine, SceneEngine, EmotionEngine,
StoryEngine, CandidateGeneration, RankingEngine.
"""

from __future__ import annotations

from .models import (
    BoundaryType,
    SegmentBoundary,
    SegmentConfig,
    SegmentLayer,
    SegmentType,
    SemanticSegment,
)

__all__ = [
    "BoundaryType",
    "SegmentBoundary",
    "SegmentConfig",
    "SegmentLayer",
    "SegmentType",
    "SemanticSegment",
]
