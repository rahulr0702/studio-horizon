"""
services/boundary_refinement/models.py

Pydantic v2 models for the Boundary Refinement Engine.

Answers ONLY ONE question: "Given a selected clip, where should the clip
truly begin and end?"

Boundary Refinement is a constrained optimization problem. It optimizes
temporal boundaries to maximize clip completeness while preserving story
integrity, topic coherence, speaker continuity, emotional progression,
visual continuity, and temporal stability.

Design:
  - RefinedClip references candidate_id (not SelectedCandidate) to avoid
    coupling to Portfolio Selection's data model. The video_id + candidate_id
    pair uniquely identifies every clip in the pipeline.
  - BoundaryAdjustment records what changed, why, and how confidently.
    Every adjustment is evidence-driven — never heuristic nudging.
  - BoundaryEvidence captures which signals contributed, their relative
    importance, and what trade-offs were accepted. No black box refinement.
  - BoundaryRefinementLayer is the VIG contract stored in VideoBrain.
    Consumers: Rendering Engine (clip generation with refined boundaries),
    API layer (final output), analytics.
  - Future ML refiners produce the same BoundaryRefinementLayer contract.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

from pydantic import BaseModel, Field


class BoundaryAdjustment(BaseModel):
    """What changed about a clip's temporal boundary.

    Every adjustment records the delta, direction, reason, confidence,
    and which signals contributed. This enables full auditing and
    future ML training.

    Design:
      - start_delta < 0 means the start was pushed EARLIER (extended left).
      - end_delta > 0 means the end was pushed LATER (extended right).
      - A clip with no adjustments has start_delta=0, end_delta=0.
      - direction describes the net adjustment type.
    """
    start_delta: float = Field(default=0.0, description="Change in start time (seconds; negative = earlier)")
    end_delta: float = Field(default=0.0, description="Change in end time (seconds; positive = later)")
    direction: str = Field(default="none", description="Net adjustment direction: extend_start, extend_end, contract_start, contract_end, extend_both, contract_both, mixed, none")
    reason: str = Field(default="", description="Human-readable summary of why the boundary changed")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0, description="Confidence in this adjustment")
    primary_signal: str = Field(default="", description="The dominant signal that drove this adjustment")
    taken_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class SignalContribution(BaseModel):
    """A single signal's contribution to a boundary decision.

    Each signal (e.g., sentence boundary, scene cut, prosody valley)
    contributes with a strength and confidence. This enables explainability
    and future ML feature engineering.
    """
    signal_type: str = Field(..., description="Type of signal: sentence_boundary, scene_cut, prosody_valley, speaker_turn, silence, laughter, applause, story_beat, emotion_shift, topic_transition, boundary")
    time: float = Field(..., ge=0.0, description="Time of the signal in seconds")
    strength: float = Field(default=0.5, ge=0.0, le=1.0, description="How strongly this signal supports the adjustment")
    confidence: float = Field(default=0.5, ge=0.0, le=1.0, description="Reliability of this signal")
    source_layer: str = Field(default="", description="Which graph layer produced this signal (transcript, features, scene, etc.)")
    detail: str = Field(default="", description="Human-readable detail about the signal")


class BoundaryEvidence(BaseModel):
    """Complete evidence trail for one clip's boundary refinement.

    Captures every signal considered, what drove the decision, what
    constraints were respected, what trade-offs were accepted, and a
    full decision trace for auditing.

    Design:
      - signals_considered: all signals evaluated during refinement.
      - signals_used: subset of signals_considered that actually drove the decision.
      - constraint_checks: which constraints were checked and whether they passed.
      - trade_offs_accepted: what was sacrificed for this adjustment.
      - rejected_alternatives: boundary positions considered but not chosen.
    """
    signals_considered: list[SignalContribution] = Field(default_factory=list)
    signals_used: list[SignalContribution] = Field(default_factory=list)
    constraint_checks: list[str] = Field(default_factory=list)
    trade_offs_accepted: list[str] = Field(default_factory=list)
    rejected_alternatives: list[str] = Field(default_factory=list)
    decision_trace: str = ""


class RefinedClip(BaseModel):
    """A single clip with refined temporal boundaries.

    Every RefinedClip carries the original boundaries (from the candidate
    clip), the refined boundaries (after optimization), and full evidence
    explaining WHY the boundaries changed.

    References candidate_id and video_id — does NOT duplicate SelectedCandidate
    data. Consumers look up the selected candidate via the PortfolioSelectionLayer
    if they need selection evidence.

    Design:
      - original boundaries are immutable — they reflect what was selected.
      - refined boundaries are the optimization output.
      - A clip with original==refined boundaries has no refinement (edge case).
      - adjustment summarizes what changed in a structured format.
      - evidence provides full explainability for every boundary decision.
    """
    candidate_id: str
    video_id: str
    original_start: float = Field(..., ge=0.0)
    original_end: float = Field(..., ge=0.0)
    refined_start: float = Field(..., ge=0.0)
    refined_end: float = Field(..., ge=0.0)
    adjustment: BoundaryAdjustment = Field(default_factory=BoundaryAdjustment)
    evidence: BoundaryEvidence = Field(default_factory=BoundaryEvidence)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def original_duration(self) -> float:
        return self.original_end - self.original_start

    @property
    def refined_duration(self) -> float:
        return self.refined_end - self.refined_start

    @property
    def duration_delta(self) -> float:
        return self.refined_duration - self.original_duration


class BoundaryProfile(BaseModel):
    """Aggregated profile of the boundary refinement process.

    Summarises how many clips were refined, average adjustments, and
    overall confidence — without per-clip detail.
    """
    video_id: str
    total_refined: int = 0
    total_adjusted: int = 0
    total_unchanged: int = 0
    refinement_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    average_start_delta: float = 0.0
    average_end_delta: float = 0.0
    average_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    average_duration_delta: float = 0.0
    has_refinement: bool = False


class RefinementConfig(BaseModel):
    """Configuration for the Boundary Refinement Engine.

    Controls constraints on how much boundaries can be adjusted and
    which signals are considered. Does NOT control the optimization
    algorithm — that belongs to the engine.

    Design:
      - constraints define the allowed adjustment envelope.
      - signals control which evidence sources are active.
      - New signals/constraints can be added without schema changes.
    """
    enabled: bool = True

    # Extension limits (seconds)
    max_start_extension: float = Field(default=3.0, ge=0.0, description="Maximum seconds to extend start earlier")
    max_end_extension: float = Field(default=3.0, ge=0.0, description="Maximum seconds to extend end later")
    max_start_contraction: float = Field(default=1.0, ge=0.0, description="Maximum seconds to contract start later")
    max_end_contraction: float = Field(default=1.0, ge=0.0, description="Maximum seconds to contract end earlier")

    # Speech-aware completion. This is deliberately separate from the generic
    # extension limits: it only completes the sentence that already contains an
    # original boundary, and only when the engine is explicitly allowed to look
    # this far. Zero preserves the pre-speech-aware behavior.
    max_sentence_extension: float = Field(
        default=0.0,
        ge=0.0,
        description=(
            "Maximum seconds to reach the start/end of the sentence that "
            "contains the original boundary. Zero disables sentence completion."
        ),
    )

    # Duration constraints
    min_clip_duration: float = Field(default=1.0, ge=0.0, description="Minimum refined clip duration")
    max_clip_duration: float = Field(default=120.0, ge=1.0, description="Maximum refined clip duration")

    # Signal sensitivity
    sentence_boundary_weight: float = Field(default=1.0, ge=0.0, le=1.0)
    sentence_start_weight: float = Field(default=1.0, ge=0.0, le=1.0)
    word_boundary_weight: float = Field(default=0.35, ge=0.0, le=1.0)
    word_cut_repair_weight: float = Field(default=1.0, ge=0.0, le=1.0)
    scene_cut_weight: float = Field(default=0.8, ge=0.0, le=1.0)
    speaker_turn_weight: float = Field(default=0.7, ge=0.0, le=1.0)
    prosody_valley_weight: float = Field(default=0.4, ge=0.0, le=1.0)
    silence_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    story_beat_weight: float = Field(default=0.9, ge=0.0, le=1.0)
    emotion_shift_weight: float = Field(default=0.6, ge=0.0, le=1.0)
    topic_transition_weight: float = Field(default=0.7, ge=0.0, le=1.0)
    segment_boundary_weight: float = Field(default=0.6, ge=0.0, le=1.0)

    # Optimization
    boundary_penalty_for_missing_signal: float = Field(default=0.3, ge=0.0, le=1.0)
    word_boundary_proximity_seconds: float = Field(
        default=0.35,
        ge=0.0,
        description=(
            "Maximum distance a generic word-edge signal may pull a boundary. "
            "A word actually cut by the original boundary is repaired "
            "separately and is not subject to this limit."
        ),
    )

    # Enable toggle per signal type
    enable_sentence_boundary_detection: bool = True
    enable_sentence_start_detection: bool = True
    enable_word_boundary_detection: bool = True
    enable_scene_cut_detection: bool = True
    enable_speaker_turn_detection: bool = True
    enable_prosody_valley_detection: bool = True
    enable_silence_detection: bool = True
    enable_story_beat_detection: bool = True
    enable_emotion_shift_detection: bool = True
    enable_topic_transition_detection: bool = True
    enable_segment_boundary_detection: bool = True


class BoundaryRefinementLayer(BaseModel):
    """Complete boundary refinement output for one video.

    Stores all refined clips, the aggregated profile, constraints applied,
    signals used, and processing metadata. This is the FINAL temporal
    refinement contract stored in the Video Intelligence Graph.

    Populated by BoundaryRefinementEngine after portfolio selection.
    Consumers: Rendering Engine (generates clips using refined boundaries),
    API layer (final output), analytics, Boundary Refinement evaluation.

    This is Studio Horizon's FIFTH and FINAL decision-making layer — it
    answers "where should the clip truly begin and end?"
    """
    schema_version: int = Field(default=1, ge=1)
    video_id: str
    refined_clips: list[RefinedClip] = Field(default_factory=list)
    profile: BoundaryProfile = Field(default_factory=lambda: BoundaryProfile(video_id=""))
    constraints_applied: list[str] = Field(default_factory=list)
    signals_applied: list[str] = Field(default_factory=list)
    engine_version: str = "1.0"
    elapsed_seconds: Optional[float] = Field(default=None, ge=0.0)
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
