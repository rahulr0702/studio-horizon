"""
services/candidate_ranking/models.py

Pydantic v2 models for the Candidate Ranking Engine.

Answers ONLY ONE question: "Given all available evidence, how should
candidate clips be ordered?"

Produces an ordered, explainable ranking using content-type-aware policies
that weigh evaluation dimensions according to what "good" means for each
content type. Does NOT select, filter, or generate clips.

Design:
  - RankedCandidate pairs a candidate with its rank, composite score, and
    full decision trace explaining why it received that position.
  - DimensionWeight captures how much a dimension matters for a given policy.
  - RankingPolicy bundles dimension weights for a content type category.
  - RankingDecision on each RankedCandidate tracks trade-offs, rejected
    strengths, and dimension-level contributions.
  - CandidateRankingLayer is the NEW ranking contract stored in the
    Video Intelligence Graph — distinct from the legacy OutputLayer.
  - New policies can be added without schema changes (policy registry).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

from pydantic import BaseModel, Field


class DimensionWeight(BaseModel):
    """Weight assigned to one evaluation dimension for a ranking policy.

    weight = 0.0 means the dimension is ignored entirely.
    Higher weights mean the dimension contributes more to the ranking score.
    rationale explains WHY this dimension matters for this content type.
    """
    weight: float = Field(default=0.0, ge=0.0, le=1.0)
    rationale: str = ""


class RankingPolicy(BaseModel):
    """A named policy that controls how evaluation dimensions are weighted.

    Each policy is designed for a category of content types and encodes
    what "good" means for that category. Policies are registered in the
    engine's policy registry and selected based on the content type.

    Future ML ranking models should produce the same RankingPolicy contract
    (learned weights + learned rationales).
    """
    policy_name: str
    description: str = ""
    dimension_weights: dict[str, DimensionWeight] = Field(default_factory=dict)
    content_type_hints: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class RankedCandidate(BaseModel):
    """A candidate with its ranking position and full decision trace.

    Every RankedCandidate includes:
      - rank: position in the ordered list (1 = highest priority)
      - composite_score: the aggregate score that determined rank
      - dimension_contributions: how much each dimension contributed to the score
      - trade_offs: dimensions with high weight but low candidate score
      - rejected_strengths: dimensions where the candidate scored well but
        the policy de-emphasized them
      - reasoning: human-readable explanation of the rank
      - decision_trace: full trace for debugging and auditing
    """
    candidate_id: str
    video_id: str
    rank: int = Field(default=0, ge=0, description="1-based rank; 0 means unranked")
    composite_score: float = Field(..., ge=0.0, le=1.0)
    policy_used: str = ""
    dimension_contributions: dict[str, float] = Field(default_factory=dict)
    dimension_scores: dict[str, float] = Field(default_factory=dict)
    dimension_confidences: dict[str, float] = Field(default_factory=dict)
    trade_offs: list[str] = Field(default_factory=list)
    rejected_strengths: list[str] = Field(default_factory=list)
    reasoning: str = ""
    decision_trace: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class CandidateRankingProfile(BaseModel):
    """Aggregated profile of the ranking for one video.

    Summarises the ranking outcome without duplicating per-candidate detail.
    """
    video_id: str
    total_ranked: int = 0
    total_candidates: int = 0
    ranking_coverage_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    policy_name: str = ""
    top_candidate_id: Optional[str] = None
    top_composite_score: float = Field(default=0.0, ge=0.0, le=1.0)
    average_composite_score: float = Field(default=0.0, ge=0.0, le=1.0)
    score_std: float = Field(default=0.0, ge=0.0, le=1.0)
    has_ranking: bool = False


class RankingConfig(BaseModel):
    """Configuration for the Candidate Ranking Engine.

    Controls which ranking policies are available and limits.
    Does NOT control individual dimension weights — those belong
    to RankingPolicy definitions.
    """
    enabled: bool = True
    policy_name: str | None = Field(default=None, description="Override policy selection; None = auto-detect from content type")
    max_candidates_to_rank: int = Field(default=200, ge=1)
    min_confidence_threshold: float = Field(default=0.0, ge=0.0, le=1.0)


class CandidateRankingLayer(BaseModel):
    """Complete candidate ranking output for one video.

    Stores all ranked candidates, the policy applied, and aggregate
    profile. This is the NEW ranking contract stored in the Video
    Intelligence Graph — distinct from the legacy OutputLayer.

    Populated by CandidateRankingEngine after candidate evaluation.
    Consumers: Portfolio Selection (selects final clips), API layer
    (ranked exploration), analytics (ranking quality).

    This is Studio Horizon's THIRD decision-making layer — it answers
    "how should candidate clips be ordered?"
    """
    schema_version: int = Field(default=1, ge=1)
    video_id: str
    ranked_candidates: list[RankedCandidate] = Field(default_factory=list)
    profile: CandidateRankingProfile = Field(
        default_factory=lambda: CandidateRankingProfile(video_id="")
    )
    policy_applied: str = ""
    total_ranked: int = 0
    total_candidates_in: int = 0
    engine_version: str = "1.0"
    elapsed_seconds: Optional[float] = Field(default=None, ge=0.0)
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


DimensionWeight.model_rebuild()
RankingPolicy.model_rebuild()
RankedCandidate.model_rebuild()
CandidateRankingProfile.model_rebuild()
RankingConfig.model_rebuild()
CandidateRankingLayer.model_rebuild()
