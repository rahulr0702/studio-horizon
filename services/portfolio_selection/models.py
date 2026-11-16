"""
services/portfolio_selection/models.py

Pydantic v2 models for the Portfolio Selection Engine.

Answers ONLY ONE question: "Given a ranked list of candidate clips, which
collection of clips should be returned?"

Portfolio Selection chooses the BEST COLLECTION rather than the BEST
INDIVIDUAL CLIPS. It solves a constrained optimization problem over the
ranked candidate list, balancing quality, diversity, coverage, and
constraints to produce the final selected portfolio.

Design:
  - SelectedCandidate pairs a candidate with its selection evidence,
    explaining WHY it was chosen and what trade-offs were accepted.
  - RejectedCandidate records WHY a candidate was NOT selected.
  - SelectionConstraint defines hard limits the portfolio must satisfy.
  - SelectionObjective defines soft optimization targets.
  - PortfolioProfile aggregates the selection outcome.
  - PortfolioSelectionLayer is the VIG contract stored in the
    Video Intelligence Graph — consumed by downstream modules.
  - Future ML optimizers produce the same PortfolioSelectionLayer contract.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

from pydantic import BaseModel, Field


class SelectionConstraint(BaseModel):
    """A hard constraint the portfolio must satisfy.

    Every constraint has a name, description, and optional bounds.
    Constraints are checked before accepting a candidate into the
    portfolio. If any constraint is violated, the candidate is rejected.

    Design:
      - max_value / min_value define the allowed range for the constraint.
      - is_hard=True means violation causes rejection.
      - Future soft constraints (is_hard=False) would penalize rather
        than reject. Sprint 1 uses only hard constraints.
      - New constraints can be added without schema changes.
    """
    name: str
    description: str = ""
    max_value: Optional[float] = None
    min_value: Optional[float] = None
    is_hard: bool = True
    enabled: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)


class SelectionObjective(BaseModel):
    """A soft optimization target the portfolio should maximize.

    Each objective produces a score [0.0, 1.0] indicating how well
    the portfolio satisfies that objective. The engine maximizes the
    weighted sum of all enabled objective scores.

    Design:
      - weight controls importance relative to other objectives.
      - enabled=False means the objective is skipped.
      - Future objectives can be added without schema changes.
      - Future ML models produce the same SelectionObjective contract.
    """
    name: str
    description: str = ""
    weight: float = Field(default=1.0, ge=0.0, le=1.0)
    enabled: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)


class SelectionEvidence(BaseModel):
    """Evidence supporting a selection decision for one candidate.

    Captures which objectives were satisfied, what trade-offs were
    accepted, how the candidate contributes to portfolio diversity,
    and why it was chosen over alternatives.
    """
    objectives_satisfied: list[str] = Field(default_factory=list)
    trade_offs_accepted: list[str] = Field(default_factory=list)
    diversity_contribution: dict[str, float] = Field(default_factory=dict)
    constraint_checks: list[str] = Field(default_factory=list)
    ranking_position: int = 0
    ranking_score: float = 0.0


class SelectedCandidate(BaseModel):
    """A candidate that was selected into the final portfolio.

    Every selected candidate includes full explainability:
      - WHY it was selected (selection_reason)
      - Which objectives it satisfies
      - What trade-offs were accepted
      - How it contributes to portfolio diversity
      - What constraints were checked
      - Full decision trace for auditing

    Design:
      - selection_order indicates the order of selection (1 = first picked).
      - selection_confidence reflects how strongly the candidate
        contributes to the portfolio.
      - portfolio_impact is a human-readable summary of what this
        candidate adds to the collection.
    """
    candidate_id: str
    video_id: str
    selection_order: int = Field(default=0, ge=0)
    rank: int = Field(default=0, ge=0)
    composite_score: float = Field(default=0.0, ge=0.0, le=1.0)
    selection_reason: str = ""
    selection_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    portfolio_impact: str = ""
    evidence: SelectionEvidence = Field(default_factory=SelectionEvidence)
    decision_trace: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class RejectedCandidate(BaseModel):
    """A candidate that was NOT selected into the portfolio.

    Records the primary reason for rejection so future engineers
    can understand why the portfolio was chosen.
    """
    candidate_id: str
    video_id: str
    rank: int = Field(default=0, ge=0)
    composite_score: float = Field(default=0.0, ge=0.0, le=1.0)
    rejection_reason: str = ""
    rejection_detail: str = ""
    constraint_violated: Optional[str] = None


class PortfolioProfile(BaseModel):
    """Aggregated profile of the portfolio selection outcome.

    Summarises the selection result, coverage statistics, and
    diversity metrics without duplicating per-candidate detail.
    """
    video_id: str
    total_available: int = 0
    total_selected: int = 0
    total_rejected: int = 0
    selection_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    portfolio_quality_score: float = Field(default=0.0, ge=0.0, le=1.0)
    temporal_coverage: dict[str, float] = Field(default_factory=dict)
    topic_diversity: float = Field(default=0.0, ge=0.0, le=1.0)
    speaker_diversity: float = Field(default=0.0, ge=0.0, le=1.0)
    story_coverage: float = Field(default=0.0, ge=0.0, le=1.0)
    emotional_diversity: float = Field(default=0.0, ge=0.0, le=1.0)
    visual_diversity: float = Field(default=0.0, ge=0.0, le=1.0)
    has_selection: bool = False


class PortfolioConfig(BaseModel):
    """Configuration for the Portfolio Selection Engine.

    Controls constraints, objectives, and limits. Does NOT control
    individual selection logic — that belongs to the engine.

    Design:
      - constraints define what the portfolio must satisfy.
      - objectives define what the portfolio should optimize.
      - New constraints/objectives can be added without schema changes.
      - max_candidates_to_consider limits the search space.
    """
    enabled: bool = True
    max_candidates_to_consider: int = Field(default=200, ge=1)

    # Constraint defaults
    max_clips: int = Field(default=5, ge=1)
    min_clips: int = Field(default=1, ge=0)
    max_overlap_ratio: float = Field(default=0.3, ge=0.0, le=1.0)
    max_duplicate_topic: int = Field(default=2, ge=1)
    max_duplicate_speaker: int = Field(default=2, ge=1)
    max_duplicate_story_phase: int = Field(default=2, ge=1)
    min_gap_seconds: float = Field(default=0.0, ge=0.0)

    # Objective weights
    quality_weight: float = Field(default=1.0, ge=0.0, le=1.0)
    topic_diversity_weight: float = Field(default=0.7, ge=0.0, le=1.0)
    speaker_diversity_weight: float = Field(default=0.6, ge=0.0, le=1.0)
    story_coverage_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    emotional_diversity_weight: float = Field(default=0.4, ge=0.0, le=1.0)
    temporal_coverage_weight: float = Field(default=0.3, ge=0.0, le=1.0)
    visual_diversity_weight: float = Field(default=0.3, ge=0.0, le=1.0)


class PortfolioSelectionLayer(BaseModel):
    """Complete portfolio selection output for one video.

    Stores the selected portfolio, rejected candidates, applied
    constraints and objectives, and aggregate profile. This is the
    FINAL selection contract stored in the Video Intelligence Graph.

    Populated by PortfolioSelectionEngine after candidate ranking.
    Consumers: Boundary Refinement (boundary adjustment), Rendering
    Engine (clip generation), API layer (final output), analytics.

    This is Studio Horizon's FOURTH decision-making layer — it answers
    "which collection of clips should be returned?"
    """
    schema_version: int = Field(default=1, ge=1)
    video_id: str
    selected_candidates: list[SelectedCandidate] = Field(default_factory=list)
    rejected_candidates: list[RejectedCandidate] = Field(default_factory=list)
    profile: PortfolioProfile = Field(
        default_factory=lambda: PortfolioProfile(video_id="")
    )
    constraints_applied: list[str] = Field(default_factory=list)
    objectives_applied: list[str] = Field(default_factory=list)
    engine_version: str = "1.0"
    elapsed_seconds: Optional[float] = Field(default=None, ge=0.0)
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


PortfolioSelectionLayer.model_rebuild()
