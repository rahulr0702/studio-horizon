"""
services/boundary_refinement — Boundary Refinement Engine.

Studio Horizon's FIFTH and FINAL decision-making module.

Answers ONLY ONE question: "Given a selected clip, where should the clip
truly begin and end?"

Boundary Refinement is a constrained optimization problem. It optimizes
temporal boundaries to maximize clip completeness while preserving story
integrity, topic coherence, speaker continuity, emotional progression,
visual continuity, and temporal stability.

V1 is purely deterministic — no ML models required. Designed for future
ML replacement (multimodal LLMs, video foundation models, temporal
reasoning models) via the same BoundaryRefinementLayer output contract.

Consumers: Rendering Engine (clip generation with refined boundaries),
API layer (final output), analytics.
"""

from __future__ import annotations

from .engine import BoundaryRefinementEngine
from .models import (
    BoundaryAdjustment,
    BoundaryEvidence,
    BoundaryProfile,
    BoundaryRefinementLayer,
    RefinedClip,
    RefinementConfig,
    SignalContribution,
)

__all__ = [
    "BoundaryAdjustment",
    "BoundaryEvidence",
    "BoundaryProfile",
    "BoundaryRefinementEngine",
    "BoundaryRefinementLayer",
    "RefinedClip",
    "RefinementConfig",
    "SignalContribution",
]
