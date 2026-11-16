"""
services/story_intelligence — Story Intelligence Engine.

Studio Horizon's FIRST reasoning layer.

Combines every previous intelligence layer into a coherent narrative
understanding. Answers ONE question: "Why is this moment important
in the overall story?"

V1 is purely heuristic — no ML models required. Designed for future
ML replacement (narrative transformers, multimodal LMMs) via the
same StoryLayer output contract.

Consumers: Candidate Generation (narrative-aware clip selection),
Ranking Engine (story-aware scoring), API layer, analytics.
"""

from __future__ import annotations

from .models import (
    NarrativeTransition,
    NarrativeTransitionType,
    StoryArc,
    StoryBeat,
    StoryConfig,
    StoryLayer,
    StoryPhase,
    StoryProfile,
)

__all__ = [
    "NarrativeTransition",
    "NarrativeTransitionType",
    "StoryArc",
    "StoryBeat",
    "StoryConfig",
    "StoryLayer",
    "StoryPhase",
    "StoryProfile",
]
