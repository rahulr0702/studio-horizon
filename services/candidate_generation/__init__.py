"""
services/candidate_generation — Candidate Generation Engine.

Studio Horizon's FIRST decision-making module.

Decides "which moments deserve consideration as potential clips?"
by running multiple independent generation strategies over all
available intelligence layers.

V1 is purely heuristic — no ML models required. Designed for future
ML replacement (multimodal LLMs, video foundation models) via the
same CandidateGenerationLayer output contract.

Consumers: Ranking Engine (scoring + selection), API layer, analytics.
"""

from __future__ import annotations

from .models import (
    CandidateClip,
    CandidateGenerationLayer,
    GenerationConfig,
    GenerationProfile,
    GenerationStrategyType,
    StrategySummary,
)

__all__ = [
    "CandidateClip",
    "CandidateGenerationLayer",
    "GenerationConfig",
    "GenerationProfile",
    "GenerationStrategyType",
    "StrategySummary",
]
