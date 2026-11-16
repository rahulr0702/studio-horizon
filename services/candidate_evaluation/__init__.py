"""
services/candidate_evaluation — Candidate Evaluation Engine.

Studio Horizon's SECOND decision-making module.

Answers ONLY ONE question: "What do we know about this candidate clip?"
by evaluating each candidate across multiple independent quality dimensions
using all available intelligence layers.

V1 is purely deterministic — no ML models required. Designed for future
ML replacement (multimodal LLMs, video foundation models) via the same
CandidateEvaluationLayer output contract.

Consumers: Ranking Engine (consumes evaluations for scoring), API layer,
analytics.
"""

from __future__ import annotations

from .models import (
    CandidateEvaluation,
    CandidateEvaluationLayer,
    CandidateEvaluationProfile,
    EvaluationConfig,
    EvaluationDimension,
    EvaluationEvidence,
)

from .engine import CandidateEvaluationEngine

__all__ = [
    "CandidateEvaluation",
    "CandidateEvaluationEngine",
    "CandidateEvaluationLayer",
    "CandidateEvaluationProfile",
    "EvaluationConfig",
    "EvaluationDimension",
    "EvaluationEvidence",
]
