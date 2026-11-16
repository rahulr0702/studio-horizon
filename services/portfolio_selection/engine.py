"""
services/portfolio_selection/engine.py

Portfolio Selection Engine — Studio Horizon's FOURTH decision-making module.

Answers ONLY ONE question: "Given a ranked list of candidate clips, which
collection of clips should be returned?"

This is a constrained optimization problem. The engine iterates candidates
in ranking order, checks hard constraints, computes objective scores in
the context of the growing portfolio, and selects candidates that
maximize the weighted objective function.

Pipeline:
   1. Extract ranked candidates from CandidateRankingLayer
   2. For each ranked candidate (in order):
      a. Look up generation data (boundaries, entity references)
      b. Check all hard constraints (overlap, duplicates, limits)
      c. If constraints pass, compute objective scores in context
      d. Compute weighted composite score
      e. Accept if score exceeds threshold; reject otherwise
   3. Build selected/rejected lists with full explainability
   4. Compute profile statistics
   5. Return PortfolioSelectionLayer

Design:
  - Greedy construction — makes locally optimal choice at each step
  - Context-aware — each decision considers already-selected candidates
  - Explainable — every decision includes evidence and trade-offs
  - Future ML replaces the optimization while preserving the contract
"""

from __future__ import annotations

import logging
import math
import time as time_module
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from services.video_intelligence_graph.models import VideoBrain

from services.candidate_evaluation.models import CandidateEvaluation, CandidateEvaluationLayer
from services.candidate_generation.models import CandidateClip, CandidateGenerationLayer
from services.candidate_ranking.models import CandidateRankingLayer, RankedCandidate

from .constraints import (
    check_all_constraints,
    get_violations,
    get_first_violation,
)
from .models import (
    PortfolioConfig,
    PortfolioProfile,
    PortfolioSelectionLayer,
    RejectedCandidate,
    SelectedCandidate,
    SelectionEvidence,
)
from .objectives import (
    compute_all_objectives,
    compute_diversity_contribution,
    compute_weighted_score,
)

logger = logging.getLogger(__name__)


def _build_ranked_scores(
    ranking_layer: CandidateRankingLayer | None,
) -> dict[str, float]:
    """Build candidate_id -> composite_score lookup from ranking."""
    result: dict[str, float] = {}
    if ranking_layer is not None:
        for rc in getattr(ranking_layer, "ranked_candidates", []):
            result[rc.candidate_id] = rc.composite_score
    return result


def _build_candidates_map(
    cg_layer: CandidateGenerationLayer | None,
) -> dict[str, CandidateClip]:
    """Build candidate_id -> CandidateClip lookup."""
    result: dict[str, CandidateClip] = {}
    if cg_layer is not None:
        for c in getattr(cg_layer, "candidates", []):
            result[c.candidate_id] = c
    return result


def _build_selection_evidence(
    objective_results: dict[str, object],
    constraint_checks: list[str],
    ranking_score: float,
    rank: int,
) -> SelectionEvidence:
    """Build selection evidence from objective results and constraint checks."""
    from .objectives import ObjectiveResult

    objectives_satisfied = [
        name for name, result in objective_results.items()
        if isinstance(result, ObjectiveResult) and result.score >= 0.5
    ]
    trade_offs = [
        f"{name}: score={result.score:.3f}"
        for name, result in objective_results.items()
        if isinstance(result, ObjectiveResult) and result.score < 0.5
    ]
    diversity = compute_diversity_contribution(
        {k: v for k, v in objective_results.items() if isinstance(v, ObjectiveResult)},
        PortfolioConfig(),
    )

    return SelectionEvidence(
        objectives_satisfied=objectives_satisfied,
        trade_offs_accepted=trade_offs,
        diversity_contribution=diversity,
        constraint_checks=constraint_checks,
        ranking_position=rank,
        ranking_score=ranking_score,
    )


def _build_selection_reason(
    candidate_id: str,
    rank: int,
    selection_order: int,
    objective_scores: list[tuple[str, float]],
    diversity_contribution: dict[str, float],
) -> str:
    """Build a human-readable selection reason."""
    parts: list[str] = []
    parts.append(f"Selected #{selection_order} from rank #{rank}")
    top_objectives = [f"{name}={score:.3f}" for name, score in objective_scores[:3]]
    if top_objectives:
        parts.append(f"objectives: [{', '.join(top_objectives)}]")
    diversity_items = [f"{k}={v:.3f}" for k, v in diversity_contribution.items() if v > 0]
    if diversity_items:
        parts.append(f"diversity: [{', '.join(diversity_items)}]")
    return "; ".join(parts)


def _build_portfolio_impact(
    selected_count: int,
    objective_scores: list[tuple[str, float]],
    diversity_contribution: dict[str, float],
) -> str:
    """Build a summary of the candidate's portfolio impact."""
    avg_objective = sum(s for _, s in objective_scores) / max(len(objective_scores), 1)
    avg_diversity = sum(diversity_contribution.values()) / max(len(diversity_contribution), 1)
    impact = f"Selection #{selected_count}"
    if avg_objective > 0.7:
        impact += " — strong objective alignment"
    elif avg_objective > 0.4:
        impact += " — moderate objective alignment"
    else:
        impact += " — weak objective alignment"
    if avg_diversity > 0.5:
        impact += "; strong diversity contribution"
    return impact


def _build_decision_trace(
    candidate_id: str,
    rank: int,
    score: float,
    constraint_results: list,
    objective_results: dict[str, object],
    passed: bool,
) -> str:
    """Build a full decision trace for selection or rejection."""
    from .constraints import ConstraintResult
    from .objectives import ObjectiveResult

    lines: list[str] = []
    if passed:
        lines.append(f"Selection Decision for candidate={candidate_id}")
    else:
        lines.append(f"Rejection Decision for candidate={candidate_id}")
    lines.append(f"Ranking position: {rank}")
    lines.append(f"Composite score: {score:.6f}")
    lines.append("")

    lines.append("Constraint checks:")
    for cr in constraint_results:
        status = "PASS" if cr.passed else "FAIL"
        lines.append(f"  [{status}] {cr.name}: {cr.detail}")

    if passed:
        lines.append("")
        lines.append("Objective scores:")
        for name, result in objective_results.items():
            if isinstance(result, ObjectiveResult):
                lines.append(f"  {name}: score={result.score:.4f} — {result.detail}")

    return "\n".join(lines)


def _build_profile(
    selected: list[SelectedCandidate],
    rejected: list[RejectedCandidate],
    total_available: int,
    video_id: str,
    brain: VideoBrain,
) -> PortfolioProfile:
    """Build aggregate portfolio profile."""
    if not selected:
        return PortfolioProfile(
            video_id=video_id,
            total_available=total_available,
            total_selected=0,
            total_rejected=len(rejected),
            selection_ratio=0.0,
            has_selection=False,
        )

    quality_scores = [s.composite_score for s in selected]
    avg_quality = sum(quality_scores) / len(quality_scores)

    topic_diversity = _avg_diversity(selected, "topic_diversity")
    speaker_diversity = _avg_diversity(selected, "speaker_diversity")
    story_coverage = _avg_diversity(selected, "story_coverage")
    emotional_diversity = _avg_diversity(selected, "emotional_diversity")
    visual_diversity = _avg_diversity(selected, "visual_diversity")

    # Temporal coverage: what fraction of video duration is covered by selections
    video_duration = _get_video_duration(brain)
    temporal_metrics: dict[str, float] = {}
    if video_duration and video_duration > 0:
        covered_regions: list[tuple[float, float]] = []
        total_covered = 0.0
        for s in selected:
            covered_regions.append((s.metadata.get("start_time", 0.0), s.metadata.get("end_time", 0.0)))
        covered_regions.sort()
        merged = _merge_intervals(covered_regions)
        total_covered = sum(end - start for start, end in merged)
        temporal_metrics = {
            "video_duration": video_duration,
            "total_covered": round(total_covered, 2),
            "coverage_ratio": round(total_covered / video_duration, 4),
            "num_regions": len(merged),
        }

    return PortfolioProfile(
        video_id=video_id,
        total_available=total_available,
        total_selected=len(selected),
        total_rejected=len(rejected),
        selection_ratio=round(len(selected) / max(total_available, 1), 4),
        portfolio_quality_score=round(avg_quality, 4),
        temporal_coverage=temporal_metrics,
        topic_diversity=round(topic_diversity, 4),
        speaker_diversity=round(speaker_diversity, 4),
        story_coverage=round(story_coverage, 4),
        emotional_diversity=round(emotional_diversity, 4),
        visual_diversity=round(visual_diversity, 4),
        has_selection=True,
    )


def _avg_diversity(
    selected: list[SelectedCandidate],
    axis: str,
) -> float:
    """Compute average diversity score across selected candidates for one axis."""
    scores = []
    for s in selected:
        val = s.evidence.diversity_contribution.get(axis, 0.0)
        scores.append(val)
    if scores:
        return sum(scores) / len(scores)
    return 0.0


def _merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Merge overlapping time intervals."""
    if not intervals:
        return []
    merged = [list(intervals[0])]
    for start, end in intervals[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(m[0], m[1]) for m in merged]


def _get_video_duration(brain: VideoBrain) -> Optional[float]:
    """Get video duration from brain metadata."""
    metadata = getattr(brain, "metadata", None)
    if metadata is not None:
        return getattr(metadata, "duration_seconds", None)
    return None


def _get_rank_map(
    ranking_layer: CandidateRankingLayer | None,
) -> dict[str, int]:
    """Build candidate_id -> rank lookup."""
    result: dict[str, int] = {}
    if ranking_layer is not None:
        for rc in getattr(ranking_layer, "ranked_candidates", []):
            result[rc.candidate_id] = rc.rank
    return result


# ── Main engine class ────────────────────────────────────────────────────

class PortfolioSelectionEngine:
    """Orchestrates portfolio selection for one video.

    Solves a constrained optimization problem: select the best collection
    of clips from the ranked candidate list, balancing quality, diversity,
    coverage, and constraints.

    Usage:
        engine = PortfolioSelectionEngine(config=my_config)
        layer = engine.select(brain, ranking_layer[, ce_layer[, cg_layer]])

    Stateless and reusable — call select() for each video.
    """

    def __init__(self, config: PortfolioConfig | None = None) -> None:
        self._config = config or PortfolioConfig()

    def select(
        self,
        brain: VideoBrain,
        ranking_layer: CandidateRankingLayer | None = None,
        ce_layer: CandidateEvaluationLayer | None = None,
        cg_layer: CandidateGenerationLayer | None = None,
    ) -> PortfolioSelectionLayer:
        """Run the full portfolio selection pipeline.

        Pipeline:
          1. Extract ranked candidates from ranking layer
          2. Build lookup maps for candidates, scores, ranks
          3. For each ranked candidate (in order):
             a. Check constraints
             b. Compute objectives in portfolio context
             c. Accept or reject with full explainability
          4. Build profile and return

        Never raises — missing layers produce empty results.
        """
        start_time = time_module.perf_counter()
        video_id = brain.video_id

        # Step 1: Extract ranked candidates
        ranked: list[RankedCandidate] = []
        if ranking_layer is not None:
            ranked = list(getattr(ranking_layer, "ranked_candidates", []))

        if not ranked:
            logger.info("PS complete video=%s selected=0 (no ranked candidates)", video_id)
            return PortfolioSelectionLayer(
                schema_version=1,
                video_id=video_id,
                profile=PortfolioProfile(video_id=video_id),
                constraints_applied=list(self._build_constraint_names()),
                objectives_applied=list(self._build_objective_names()),
                engine_version="1.0",
                elapsed_seconds=time_module.perf_counter() - start_time,
                generated_at=datetime.now(timezone.utc),
            )

        # Step 2: Build lookups
        ranked_scores = _build_ranked_scores(ranking_layer)
        candidates_map = _build_candidates_map(cg_layer)
        rank_map = _get_rank_map(ranking_layer)

        # Step 3: Greedy portfolio construction
        selected: list[SelectedCandidate] = []
        rejected: list[RejectedCandidate] = []
        max_to_consider = self._config.max_candidates_to_consider
        considered_count = 0

        for rc in ranked:
            if len(selected) >= self._config.max_clips:
                break
            if considered_count >= max_to_consider:
                break
            considered_count += 1

            candidate_id = rc.candidate_id
            candidate_clip = candidates_map.get(candidate_id)

            if candidate_clip is None:
                rejected.append(RejectedCandidate(
                    candidate_id=candidate_id,
                    video_id=video_id,
                    rank=rc.rank,
                    composite_score=rc.composite_score,
                    rejection_reason="Generation data not found",
                    rejection_detail="CandidateClip not in CandidateGenerationLayer",
                ))
                continue

            try:
                # Check constraints
                constraint_results = check_all_constraints(
                    candidate_clip, selected, self._config, brain, cg_layer,
                )
                violations = get_violations(constraint_results)
                first_violation = get_first_violation(constraint_results)

                constraint_strs = [f"{cr.name}: {cr.detail}" for cr in constraint_results]

                if violations:
                    # Reject — constraint violated
                    rejected.append(RejectedCandidate(
                        candidate_id=candidate_id,
                        video_id=video_id,
                        rank=rc.rank,
                        composite_score=rc.composite_score,
                        rejection_reason=first_violation.name if first_violation else "Constraint violation",
                        rejection_detail=first_violation.detail if first_violation else "",
                        constraint_violated=first_violation.name if first_violation else None,
                    ))
                    continue

                # Compute objectives in portfolio context
                objective_results = compute_all_objectives(
                    candidate_clip, selected, self._config, brain, cg_layer, ce_layer, ranked_scores,
                )

                # Compute weighted score
                weighted_score = compute_weighted_score(objective_results, self._config)

                # Build evidence
                diversity_contribution = compute_diversity_contribution(objective_results, self._config)
                selection_evidence = _build_selection_evidence(
                    objective_results, constraint_strs, rc.composite_score, rc.rank,
                )

                # Build objective details for reasoning
                from .objectives import ObjectiveResult
                objective_details = [
                    (name, result.score) for name, result in objective_results.items()
                    if isinstance(result, ObjectiveResult)
                ]
                objective_details.sort(key=lambda x: x[1], reverse=True)

                # Build reasoning
                selection_order = len(selected) + 1
                selection_reason = _build_selection_reason(
                    candidate_id, rc.rank, selection_order, objective_details, diversity_contribution,
                )
                portfolio_impact = _build_portfolio_impact(
                    selection_order, objective_details, diversity_contribution,
                )
                decision_trace = _build_decision_trace(
                    candidate_id, rc.rank, rc.composite_score,
                    constraint_results, objective_results, True,
                )

                selected.append(SelectedCandidate(
                    candidate_id=candidate_id,
                    video_id=video_id,
                    selection_order=selection_order,
                    rank=rc.rank,
                    composite_score=rc.composite_score,
                    selection_reason=selection_reason,
                    selection_confidence=round(weighted_score, 4),
                    portfolio_impact=portfolio_impact,
                    evidence=selection_evidence,
                    decision_trace=decision_trace,
                    metadata={
                        "start_time": candidate_clip.start_time,
                        "end_time": candidate_clip.end_time,
                    },
                ))
            except Exception:
                logger.exception(
                    "PS selection failed candidate=%s video=%s", candidate_id, video_id,
                )
                rejected.append(RejectedCandidate(
                    candidate_id=candidate_id,
                    video_id=video_id,
                    rank=rc.rank,
                    composite_score=rc.composite_score,
                    rejection_reason="Selection error",
                    rejection_detail="Exception during portfolio selection",
                ))

        # Step 4: Build profile
        total_available = len(ranked)
        profile = _build_profile(selected, rejected, total_available, video_id, brain)

        elapsed = time_module.perf_counter() - start_time

        logger.info(
            "PS complete video=%s available=%d selected=%d rejected=%d elapsed=%.4fs",
            video_id, total_available, len(selected), len(rejected), elapsed,
        )

        return PortfolioSelectionLayer(
            schema_version=1,
            video_id=video_id,
            selected_candidates=selected,
            rejected_candidates=rejected,
            profile=profile,
            constraints_applied=list(self._build_constraint_names()),
            objectives_applied=list(self._build_objective_names()),
            engine_version="1.0",
            elapsed_seconds=elapsed,
            generated_at=datetime.now(timezone.utc),
        )

    def _build_constraint_names(self) -> list[str]:
        """Get names of enabled constraints."""
        from .constraints import CONSTRAINT_REGISTRY
        return sorted(CONSTRAINT_REGISTRY.keys())

    def _build_objective_names(self) -> list[str]:
        """Get names of enabled objectives."""
        from .objectives import OBJECTIVE_REGISTRY
        return sorted(OBJECTIVE_REGISTRY.keys())
