"""
services/candidate_ranking/engine.py

Candidate Ranking Engine — Studio Horizon's THIRD decision-making module.

Answers ONLY ONE question: "Given all available evidence, how should
candidate clips be ordered?"

Produces an ordered, explainable ranking using content-type-aware policies
that weigh evaluation dimensions according to what "good" means for each
content type. Does NOT select, filter, or generate clips.

Pipeline:
   1. Determine content type from VideoBrain routing
   2. Select ranking policy (content-type-aware or configured override)
   3. For each evaluated candidate, compute composite score with
      confidence-weighted dimension contributions
   4. Identify trade-offs and rejected strengths per candidate
   5. Sort by composite score, assign ranks
   6. Build profile and return CandidateRankingLayer
"""

from __future__ import annotations

import logging
import math
import time as time_module
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from services.video_intelligence_graph.models import VideoBrain

from services.candidate_evaluation.models import (
    CandidateEvaluation,
    CandidateEvaluationLayer,
)
from services.candidate_generation.models import CandidateGenerationLayer

from .models import (
    CandidateRankingLayer,
    CandidateRankingProfile,
    DimensionWeight,
    RankedCandidate,
    RankingConfig,
    RankingPolicy,
)
from .policies import select_policy, POLICY_REGISTRY, list_available_policies

logger = logging.getLogger(__name__)

# Evaluation dimension names (must match CandidateEvaluation.dimensions keys)
_NARRATIVE_IMPORTANCE = "narrative_importance"
_STORY_COHERENCE = "story_coherence"
_TOPIC_RELEVANCE = "topic_relevance"
_SPEAKER_ENGAGEMENT = "speaker_engagement"
_EMOTIONAL_DEPTH = "emotional_depth"
_EMOTIONAL_ARC = "emotional_arc"
_VISUAL_INTEREST = "visual_interest"
_CONTENT_DENSITY = "content_density"
_BOUNDARY_QUALITY = "boundary_quality"
_SELF_CONTAINMENT = "self_containment"
_CONFIDENCE = "evaluation_confidence"

_ALL_EVAL_DIMS = {
    _NARRATIVE_IMPORTANCE, _STORY_COHERENCE, _TOPIC_RELEVANCE,
    _SPEAKER_ENGAGEMENT, _EMOTIONAL_DEPTH, _EMOTIONAL_ARC,
    _VISUAL_INTEREST, _CONTENT_DENSITY, _BOUNDARY_QUALITY,
    _SELF_CONTAINMENT,
}


def _get_content_type(brain: VideoBrain) -> Optional[str]:
    """Extract primary content type from VideoBrain routing layer."""
    routing = getattr(brain, "routing", None)
    if routing is None:
        return None
    classification = getattr(routing, "classification", None)
    if classification is None:
        return None
    primary = getattr(classification, "primary_type", None)
    if primary is None:
        return None
    return primary.value if hasattr(primary, "value") else str(primary)


def _compute_composite_score(
    evaluation: CandidateEvaluation,
    policy: RankingPolicy,
) -> tuple[float, dict[str, float], dict[str, float], dict[str, float], list[str], list[str]]:
    """Compute composite ranking score from evaluation dimensions.

    Returns:
      - composite_score: aggregated score [0.0, 1.0]
      - dimension_contributions: per-dimension weighted contributions
      - dimension_scores: per-dimension raw scores
      - dimension_confidences: per-dimension confidences
      - trade_offs: dimensions with high weight but low candidate score
      - rejected_strengths: dimensions with high score but low policy weight
    """
    dimension_contributions: dict[str, float] = {}
    dimension_scores: dict[str, float] = {}
    dimension_confidences: dict[str, float] = {}
    total_weighted_score = 0.0
    total_max_possible = 0.0
    trade_offs: list[str] = []
    rejected_strengths: list[str] = []

    # Determine which dimensions are available in the evaluation
    available_dims = set(evaluation.dimensions.keys()) & _ALL_EVAL_DIMS

    for dim_name in sorted(available_dims):
        dim = evaluation.dimensions[dim_name]
        score = dim.score
        confidence = dim.confidence

        dimension_scores[dim_name] = score
        dimension_confidences[dim_name] = confidence

        # Get policy weight for this dimension (default 0.0 if not in policy)
        weight_info = policy.dimension_weights.get(dim_name)
        weight = weight_info.weight if weight_info else 0.0

        # Contribution = weight * score * confidence
        contribution = weight * score * confidence
        dimension_contributions[dim_name] = round(contribution, 6)

        # Maximum possible contribution for normalization
        max_possible = weight * 1.0 * 1.0
        total_weighted_score += contribution
        total_max_possible += max_possible

        # Detect trade-offs: high weight + low score
        if weight >= 0.7 and score < 0.4:
            trade_offs.append(
                f"{dim_name}: weight={weight:.2f} (policy priority) but score={score:.2f} (candidate weakness)"
            )

        # Detect rejected strengths: high score + low weight
        if weight < 0.3 and score >= 0.7:
            rejected_strengths.append(
                f"{dim_name}: score={score:.2f} (candidate strength) but weight={weight:.2f} (low policy priority)"
            )

    # Also check dimensions in the policy but not available in the evaluation
    for dim_name, weight_info in policy.dimension_weights.items():
        if weight_info.weight > 0 and dim_name not in available_dims:
            trade_offs.append(
                f"{dim_name}: weight={weight_info.weight:.2f} (policy priority) but dimension unavailable"
            )

    # Normalize composite score
    if total_max_possible > 0:
        composite_score = total_weighted_score / total_max_possible
    else:
        composite_score = 0.0

    return (
        round(composite_score, 6),
        dimension_contributions,
        dimension_scores,
        dimension_confidences,
        trade_offs,
        rejected_strengths,
    )


def _build_profile(
    ranked: list[RankedCandidate],
    video_id: str,
    total_candidates: int,
    policy_name: str,
) -> CandidateRankingProfile:
    """Build aggregate ranking profile."""
    if not ranked:
        return CandidateRankingProfile(video_id=video_id)

    scores = [r.composite_score for r in ranked]
    avg_score = sum(scores) / len(scores)
    variance = sum((s - avg_score) ** 2 for s in scores) / len(scores)
    std_dev = math.sqrt(variance)

    return CandidateRankingProfile(
        video_id=video_id,
        total_ranked=len(ranked),
        total_candidates=total_candidates,
        ranking_coverage_ratio=round(len(ranked) / max(total_candidates, 1), 4),
        policy_name=policy_name,
        top_candidate_id=ranked[0].candidate_id,
        top_composite_score=round(ranked[0].composite_score, 4),
        average_composite_score=round(avg_score, 4),
        score_std=round(std_dev, 4),
        has_ranking=True,
    )


def _build_decision_trace(
    candidate_id: str,
    composite_score: float,
    dimension_contributions: dict[str, float],
    dimension_scores: dict[str, float],
    dimension_confidences: dict[str, float],
    trade_offs: list[str],
    rejected_strengths: list[str],
    policy: RankingPolicy,
) -> str:
    """Build a structured decision trace for a ranking."""
    lines: list[str] = []
    lines.append(f"Ranking Decision for candidate={candidate_id}")
    lines.append(f"Policy: {policy.policy_name}")
    lines.append(f"Composite score: {composite_score:.6f}")
    lines.append("")

    lines.append("Dimension contributions:")
    for dim_name in sorted(dimension_contributions.keys()):
        contrib = dimension_contributions[dim_name]
        score = dimension_scores.get(dim_name, 0.0)
        conf = dimension_confidences.get(dim_name, 0.0)
        weight_info = policy.dimension_weights.get(dim_name)
        weight = weight_info.weight if weight_info else 0.0
        rationale = weight_info.rationale if weight_info else ""
        lines.append(
            f"  {dim_name}: weight={weight:.2f} score={score:.3f} "
            f"confidence={conf:.3f} contribution={contrib:.4f}"
        )
        if rationale:
            lines.append(f"    Policy rationale: {rationale}")

    if trade_offs:
        lines.append("")
        lines.append("Trade-offs (policy prioritizes but candidate is weak):")
        for t in trade_offs:
            lines.append(f"  - {t}")

    if rejected_strengths:
        lines.append("")
        lines.append("Rejected strengths (candidate strong but policy de-emphasizes):")
        for r in rejected_strengths:
            lines.append(f"  - {r}")

    return "\n".join(lines)


def _build_reasoning(
    rank: int,
    candidate_id: str,
    composite_score: float,
    dimension_contributions: dict[str, float],
    trade_offs: list[str],
    rejected_strengths: list[str],
    policy: RankingPolicy,
) -> str:
    """Build a concise human-readable ranking reason."""
    parts: list[str] = []
    parts.append(f"Rank #{rank}: composite score={composite_score:.4f}")

    # Top contributing dimensions
    sorted_dims = sorted(
        dimension_contributions.items(),
        key=lambda x: x[1],
        reverse=True,
    )
    top_contributors = [d for d, c in sorted_dims if c > 0][:3]
    if top_contributors:
        parts.append(f"driven by: {', '.join(top_contributors)}")

    if trade_offs:
        parts.append(f"trade-offs: {len(trade_offs)}")
    if rejected_strengths:
        parts.append(f"rejected strengths: {len(rejected_strengths)}")

    parts.append(f"policy: {policy.policy_name}")
    return "; ".join(parts)


# ── Main engine class ────────────────────────────────────────────────────

class CandidateRankingEngine:
    """Orchestrates candidate ranking for one video.

    Uses content-type-aware policies to weigh evaluation dimensions
    and produce an ordered ranking with full explainability.

    Usage:
        engine = CandidateRankingEngine(config=my_config)
        layer = engine.rank(brain, cg_layer, ce_layer)

    Stateless and reusable — call rank() for each video.
    """

    def __init__(self, config: RankingConfig | None = None) -> None:
        self._config = config or RankingConfig()

    def rank(
        self,
        brain: VideoBrain,
        cg_layer: CandidateGenerationLayer | None = None,
        ce_layer: CandidateEvaluationLayer | None = None,
    ) -> CandidateRankingLayer:
        """Run the full candidate ranking pipeline.

        Pipeline:
          1. Determine content type from brain.routing
          2. Select ranking policy
          3. For each evaluated candidate, compute composite score
          4. Identify trade-offs and rejected strengths
          5. Sort and assign ranks
          6. Build profile and return

        Never raises — missing layers or evaluations produce empty results.
        """
        start_time = time_module.perf_counter()
        video_id = brain.video_id

        # Step 1: Determine content type and select policy
        content_type = _get_content_type(brain)
        if self._config.policy_name and self._config.policy_name in {
            p.policy_name for p in POLICY_REGISTRY.values()
        }:
            # Use configured policy override
            policy = next(
                p for p in POLICY_REGISTRY.values()
                if p.policy_name == self._config.policy_name
            )
            policy_source = f"configured_override({self._config.policy_name})"
        else:
            policy = select_policy(content_type)
            policy_source = f"content_type({content_type})"

        logger.info(
            "CR policy=%s source=%s video=%s",
            policy.policy_name, policy_source, video_id,
        )

        # Step 2: Get evaluations
        evaluations: dict[str, CandidateEvaluation] = {}
        if ce_layer is not None:
            evaluations = getattr(ce_layer, "evaluations", {}) or {}

        if not evaluations:
            # No evaluations to rank
            elapsed = time_module.perf_counter() - start_time
            total_candidates = 0
            if cg_layer is not None:
                total_candidates = getattr(cg_layer, "total_candidates", 0)

            logger.info(
                "CR complete video=%s candidates=0 ranked=0 (no evaluations)",
                video_id,
            )
            return CandidateRankingLayer(
                schema_version=1,
                video_id=video_id,
                profile=CandidateRankingProfile(video_id=video_id),
                policy_applied=policy.policy_name,
                total_ranked=0,
                total_candidates_in=total_candidates,
                engine_version="1.0",
                elapsed_seconds=elapsed,
                generated_at=datetime.now(timezone.utc),
            )

        # Step 3: Score each candidate
        ranked_results: list[tuple[float, RankedCandidate]] = []
        max_to_rank = self._config.max_candidates_to_rank
        total_candidates = len(evaluations)

        for candidate_id, evaluation in evaluations.items():
            if len(ranked_results) >= max_to_rank:
                break

            try:
                composite_score, contributions, scores, confidences, trade_offs, rejected = (
                    _compute_composite_score(evaluation, policy)
                )
                decision_trace = _build_decision_trace(
                    candidate_id, composite_score, contributions,
                    scores, confidences, trade_offs, rejected, policy,
                )
                reasoning = _build_reasoning(
                    0, candidate_id, composite_score, contributions,
                    trade_offs, rejected, policy,
                )

                ranked = RankedCandidate(
                    candidate_id=candidate_id,
                    video_id=video_id,
                    rank=0,  # Will be assigned after sorting
                    composite_score=round(composite_score, 6),
                    policy_used=policy.policy_name,
                    dimension_contributions=contributions,
                    dimension_scores=scores,
                    dimension_confidences=confidences,
                    trade_offs=trade_offs,
                    rejected_strengths=rejected,
                    reasoning=reasoning,
                    decision_trace=decision_trace,
                )
                ranked_results.append((composite_score, ranked))
            except Exception:
                logger.exception(
                    "CR scoring failed candidate=%s video=%s",
                    candidate_id, video_id,
                )

        # Step 4: Sort by composite score descending, assign ranks
        ranked_results.sort(key=lambda x: x[0], reverse=True)
        ranked_candidates: list[RankedCandidate] = []
        for i, (score, rc) in enumerate(ranked_results):
            rc.rank = i + 1
            rc.reasoning = _build_reasoning(
                rc.rank, rc.candidate_id, score,
                rc.dimension_contributions, rc.trade_offs,
                rc.rejected_strengths, policy,
            )
            ranked_candidates.append(rc)

        # Step 5: Build profile
        profile = _build_profile(
            ranked_candidates, video_id, total_candidates, policy.policy_name,
        )

        elapsed = time_module.perf_counter() - start_time

        logger.info(
            "CR complete video=%s content_type=%s policy=%s "
            "candidates=%d ranked=%d elapsed=%.4fs",
            video_id, content_type, policy.policy_name,
            total_candidates, len(ranked_candidates), elapsed,
        )

        return CandidateRankingLayer(
            schema_version=1,
            video_id=video_id,
            ranked_candidates=ranked_candidates,
            profile=profile,
            policy_applied=policy.policy_name,
            total_ranked=len(ranked_candidates),
            total_candidates_in=total_candidates,
            engine_version="1.0",
            elapsed_seconds=elapsed,
            generated_at=datetime.now(timezone.utc),
        )
