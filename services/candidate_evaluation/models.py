"""
services/candidate_evaluation/models.py

Pydantic v2 models for the Candidate Evaluation Engine.

Answers ONLY ONE question: "What do we know about this candidate clip?"

Produces an objective, explainable assessment across multiple independent
dimensions. Does NOT rank, compare, predict virality, or filter candidates.

Design:
  - EvaluationDimension is the atomic unit: one score for one aspect.
  - CandidateEvaluation aggregates all dimensions for one candidate clip.
  - Each evaluation carries positive/negative evidence, supporting/missing
    signals, confidence, and a reasoning trace — no black boxes.
  - New dimensions can be added by creating new dimension evaluators and
    appending to the CandidateEvaluation.dimensions dict — no schema change.
  - CandidateEvaluationLayer is the NEW evaluation contract stored in the
    Video Intelligence Graph — distinct from CandidateGenerationLayer.
  - All models follow the same forward-reference pattern as other layers.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Optional

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from services.video_intelligence_graph.models import TimeRange


class EvaluationDimension(BaseModel):
    """Assessment of ONE quality dimension for a candidate clip.

    Every dimension includes:
      - score (0.0-1.0): how well the candidate performs on this dimension
      - confidence (0.0-1.0): how reliable the assessment is
      - positive_evidence: signals that support a high score
      - negative_evidence: signals that suggest a low score
      - supporting_signals: quantitative signal values used
      - missing_signals: signals that would help but are unavailable
      - reasoning: human-readable explanation of the assessment

    V1 is purely deterministic — no ML models required.
    Future ML evaluators produce the same output contract.
    """
    dimension_name: str
    score: float = Field(default=0.5, ge=0.0, le=1.0)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    positive_evidence: list[str] = Field(default_factory=list)
    negative_evidence: list[str] = Field(default_factory=list)
    supporting_signals: dict[str, float] = Field(default_factory=dict)
    missing_signals: list[str] = Field(default_factory=list)
    reasoning: str = ""


class EvaluationEvidence(BaseModel):
    """Aggregated evidence summary for one candidate evaluation.

    Tracks which intelligence layers contributed, which were missing,
    the overall signal landscape, strengths, weaknesses, and sources
    of uncertainty.
    """
    contributing_layers: list[str] = Field(default_factory=list)
    missing_layers: list[str] = Field(default_factory=list)
    signal_summary: dict[str, float] = Field(default_factory=dict)
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    uncertainty_factors: list[str] = Field(default_factory=list)


class CandidateEvaluation(BaseModel):
    """Complete evaluation of ONE candidate clip.

    Aggregates all dimension assessments, evidence summary, and
    metadata for a single CandidateClip. Does NOT contain ranking
    information, comparisons, or selection decisions.

    The dimensions dict is extensible — new dimensions can be added
    without changing this model's schema.
    """
    candidate_id: str
    video_id: str
    dimensions: dict[str, EvaluationDimension] = Field(default_factory=dict)
    evidence: EvaluationEvidence = Field(default_factory=EvaluationEvidence)
    overall_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    assessment_summary: str = ""
    reasoning_trace: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class CandidateEvaluationProfile(BaseModel):
    """Aggregated profile of the evaluation process for one video.

    Summarises what was evaluated, which dimensions were available,
    dimension coverage, and average scores — no ranking or comparison.
    """
    video_id: str
    total_evaluated: int = 0
    total_candidates: int = 0
    evaluation_coverage_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    dimensions_available: list[str] = Field(default_factory=list)
    dimension_coverage: dict[str, float] = Field(default_factory=dict)
    average_dimension_scores: dict[str, float] = Field(default_factory=dict)
    has_evaluations: bool = False
    layers_contributing: list[str] = Field(default_factory=list)
    layers_missing: list[str] = Field(default_factory=list)


class EvaluationConfig(BaseModel):
    """Configuration for the Candidate Evaluation Engine.

    Controls which dimension evaluators are enabled, thresholds,
    and limits. New dimension toggles can be added without breaking
    consumers.
    """
    enabled: bool = True
    enable_narrative_importance: bool = True
    enable_story_coherence: bool = True
    enable_topic_relevance: bool = True
    enable_speaker_engagement: bool = True
    enable_emotional_depth: bool = True
    enable_emotional_arc: bool = True
    enable_visual_interest: bool = True
    enable_content_density: bool = True
    enable_boundary_quality: bool = True
    enable_self_containment: bool = True
    min_evidence_confidence: float = Field(default=0.1, ge=0.0, le=1.0)
    max_evaluations: int = Field(default=200, ge=1)


class CandidateEvaluationLayer(BaseModel):
    """Complete candidate evaluation output for one video.

    Stores evaluations for all generated candidates, aggregated profile,
    and processing metadata. This is the NEW evaluation layer stored in
    the Video Intelligence Graph — distinct from both the legacy
    CandidateLayer (ClipCandidateV2) and CandidateGenerationLayer.

    Populated by CandidateEvaluationEngine after candidate generation.
    Consumers: Ranking Engine (consumes evaluations for scoring), API
    layer (evaluation exploration), analytics (evaluation quality).

    This is Studio Horizon's SECOND decision-making layer — it answers
    "what do we know about this candidate clip?"
    """
    schema_version: int = Field(default=1, ge=1)
    video_id: str
    evaluations: dict[str, CandidateEvaluation] = Field(default_factory=dict)
    profile: CandidateEvaluationProfile = Field(
        default_factory=lambda: CandidateEvaluationProfile(video_id="")
    )
    total_evaluations: int = 0
    engine_version: str = "1.0"
    elapsed_seconds: Optional[float] = Field(default=None, ge=0.0)
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


# Resolve forward references
from services.video_intelligence_graph.models import TimeRange  # noqa: E402

EvaluationDimension.model_rebuild()
EvaluationEvidence.model_rebuild()
CandidateEvaluation.model_rebuild()
CandidateEvaluationProfile.model_rebuild()
EvaluationConfig.model_rebuild()
CandidateEvaluationLayer.model_rebuild()
