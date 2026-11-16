"""
services/portfolio_selection/objectives.py

Objective definitions for Portfolio Selection.

Each objective is a function that computes how well a candidate, in the
context of the current portfolio, satisfies a soft optimization target.
The engine maximizes the weighted sum of all enabled objective scores.

Design:
  - Each objective receives the candidate, current portfolio, and
    relevant context (brain, generation layer, evaluation layer, config).
  - Returns a score [0.0, 1.0].
  - New objectives can be added as standalone functions and registered
    in the OBJECTIVE_REGISTRY — no engine changes needed.
  - Future ML objectives produce the same ObjectiveResult contract.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from services.video_intelligence_graph.models import VideoBrain

from services.candidate_evaluation.models import CandidateEvaluationLayer
from services.candidate_generation.models import CandidateClip, CandidateGenerationLayer

from .models import PortfolioConfig, SelectedCandidate

logger = logging.getLogger(__name__)


@dataclass
class ObjectiveResult:
    """Result of evaluating one objective for a candidate."""
    name: str
    score: float
    detail: str = ""


# ── Individual objective computations ────────────────────────────────────

def objective_quality(
    candidate: CandidateClip,
    selected: list[SelectedCandidate],
    config: PortfolioConfig,
    brain: VideoBrain,
    cg_layer: CandidateGenerationLayer,
    ce_layer: CandidateEvaluationLayer | None,
    ranked_scores: dict[str, float],
) -> ObjectiveResult:
    """Maximize the composite score (quality) of selected candidates.

    Uses the ranking composite score as the quality signal. Scores are
    normalized relative to the top-ranked candidate.
    """
    score = ranked_scores.get(candidate.candidate_id, 0.0)
    return ObjectiveResult(
        name="quality",
        score=score,
        detail=f"Ranking composite score={score:.4f}",
    )


def objective_topic_diversity(
    candidate: CandidateClip,
    selected: list[SelectedCandidate],
    config: PortfolioConfig,
    brain: VideoBrain,
    cg_layer: CandidateGenerationLayer,
    ce_layer: CandidateEvaluationLayer | None,
    ranked_scores: dict[str, float],
) -> ObjectiveResult:
    """Maximize topic diversity across selected candidates.

    Scores higher when the candidate brings new topics not already
    represented in the portfolio.
    """
    candidate_topics = set(candidate.referenced_topic_ids)
    if not candidate_topics:
        return ObjectiveResult(name="topic_diversity", score=0.5,
                               detail="No topic references — neutral score")

    existing_topics: set[str] = set()
    candidates_map = _build_candidates_map(cg_layer)
    for existing in selected:
        existing_candidate = candidates_map.get(existing.candidate_id)
        if existing_candidate is not None:
            existing_topics.update(existing_candidate.referenced_topic_ids)

    new_topics = candidate_topics - existing_topics
    ratio = len(new_topics) / max(len(candidate_topics), 1)
    return ObjectiveResult(
        name="topic_diversity",
        score=ratio,
        detail=f"{len(new_topics)}/{len(candidate_topics)} topics new to portfolio",
    )


def objective_speaker_diversity(
    candidate: CandidateClip,
    selected: list[SelectedCandidate],
    config: PortfolioConfig,
    brain: VideoBrain,
    cg_layer: CandidateGenerationLayer,
    ce_layer: CandidateEvaluationLayer | None,
    ranked_scores: dict[str, float],
) -> ObjectiveResult:
    """Maximize speaker diversity across selected candidates.

    Scores higher when the candidate brings new speakers.
    """
    candidate_speakers = set(candidate.referenced_speaker_ids)
    if not candidate_speakers:
        return ObjectiveResult(name="speaker_diversity", score=0.5,
                               detail="No speaker references — neutral score")

    existing_speakers: set[str] = set()
    candidates_map = _build_candidates_map(cg_layer)
    for existing in selected:
        existing_candidate = candidates_map.get(existing.candidate_id)
        if existing_candidate is not None:
            existing_speakers.update(existing_candidate.referenced_speaker_ids)

    new_speakers = candidate_speakers - existing_speakers
    ratio = len(new_speakers) / max(len(candidate_speakers), 1)
    return ObjectiveResult(
        name="speaker_diversity",
        score=ratio,
        detail=f"{len(new_speakers)}/{len(candidate_speakers)} speakers new to portfolio",
    )


def objective_emotional_diversity(
    candidate: CandidateClip,
    selected: list[SelectedCandidate],
    config: PortfolioConfig,
    brain: VideoBrain,
    cg_layer: CandidateGenerationLayer,
    ce_layer: CandidateEvaluationLayer | None,
    ranked_scores: dict[str, float],
) -> ObjectiveResult:
    """Maximize emotional diversity across selected candidates.

    Uses evaluation dimension scores as a proxy for emotional state.
    Also considers emotion segment references from the candidate.
    """
    candidate_emotions = set(candidate.referenced_emotion_segment_ids)
    if not candidate_emotions:
        return ObjectiveResult(name="emotional_diversity", score=0.5,
                               detail="No emotion references — neutral score")

    existing_emotions: set[str] = set()
    candidates_map = _build_candidates_map(cg_layer)
    for existing in selected:
        existing_candidate = candidates_map.get(existing.candidate_id)
        if existing_candidate is not None:
            existing_emotions.update(existing_candidate.referenced_emotion_segment_ids)

    new_emotions = candidate_emotions - existing_emotions
    ratio = len(new_emotions) / max(len(candidate_emotions), 1)
    return ObjectiveResult(
        name="emotional_diversity",
        score=ratio,
        detail=f"{len(new_emotions)}/{len(candidate_emotions)} emotion segments new to portfolio",
    )


def objective_story_coverage(
    candidate: CandidateClip,
    selected: list[SelectedCandidate],
    config: PortfolioConfig,
    brain: VideoBrain,
    cg_layer: CandidateGenerationLayer,
    ce_layer: CandidateEvaluationLayer | None,
    ranked_scores: dict[str, float],
) -> ObjectiveResult:
    """Maximize story beat coverage across selected candidates.

    Scores higher when the candidate covers narrative phases not yet
    represented in the portfolio.
    """
    candidate_beats = set(candidate.referenced_story_beat_ids)
    if not candidate_beats:
        return ObjectiveResult(name="story_coverage", score=0.5,
                               detail="No story beat references — neutral score")

    existing_beats: set[str] = set()
    candidates_map = _build_candidates_map(cg_layer)
    for existing in selected:
        existing_candidate = candidates_map.get(existing.candidate_id)
        if existing_candidate is not None:
            existing_beats.update(existing_candidate.referenced_story_beat_ids)

    new_beats = candidate_beats - existing_beats
    ratio = len(new_beats) / max(len(candidate_beats), 1)
    return ObjectiveResult(
        name="story_coverage",
        score=ratio,
        detail=f"{len(new_beats)}/{len(candidate_beats)} story beats new to portfolio",
    )


def objective_temporal_coverage(
    candidate: CandidateClip,
    selected: list[SelectedCandidate],
    config: PortfolioConfig,
    brain: VideoBrain,
    cg_layer: CandidateGenerationLayer,
    ce_layer: CandidateEvaluationLayer | None,
    ranked_scores: dict[str, float],
) -> ObjectiveResult:
    """Maximize temporal coverage of the video timeline.

    Scores higher when the candidate's time range is far from existing
    selections, spreading clips across the video duration.
    """
    video_duration = _get_video_duration(brain)
    if video_duration is None or video_duration <= 0:
        return ObjectiveResult(name="temporal_coverage", score=0.5,
                               detail="Video duration unknown — neutral score")

    cand_mid = (candidate.start_time + candidate.end_time) / 2.0

    if not selected:
        coverage = min(candidate.end_time - candidate.start_time, video_duration) / video_duration
        return ObjectiveResult(
            name="temporal_coverage",
            score=min(coverage * 2.0, 1.0),
            detail=f"First selection at t={cand_mid:.1f}s",
        )

    # Compute distance from existing selections' midpoints
    candidates_map = _build_candidates_map(cg_layer)
    min_distance = float("inf")
    for existing in selected:
        existing_candidate = candidates_map.get(existing.candidate_id)
        if existing_candidate is not None:
            ext_mid = (existing_candidate.start_time + existing_candidate.end_time) / 2.0
            distance = abs(cand_mid - ext_mid)
            min_distance = min(min_distance, distance)

    # Normalize distance by video duration
    normalized = min(min_distance / max(video_duration, 1.0), 1.0) if min_distance != float("inf") else 0.5
    return ObjectiveResult(
        name="temporal_coverage",
        score=normalized,
        detail=f"Distance={min_distance:.1f}s from nearest selected clip (duration={video_duration:.1f}s)",
    )


def objective_visual_diversity(
    candidate: CandidateClip,
    selected: list[SelectedCandidate],
    config: PortfolioConfig,
    brain: VideoBrain,
    cg_layer: CandidateGenerationLayer,
    ce_layer: CandidateEvaluationLayer | None,
    ranked_scores: dict[str, float],
) -> ObjectiveResult:
    """Maximize visual diversity across selected candidates.

    Uses evaluation visual_interest score and scene references as proxy.
    """
    candidate_scenes = set(candidate.referenced_scene_ids)
    if not candidate_scenes:
        return ObjectiveResult(name="visual_diversity", score=0.5,
                               detail="No scene references — neutral score")

    existing_scenes: set[str] = set()
    candidates_map = _build_candidates_map(cg_layer)
    for existing in selected:
        existing_candidate = candidates_map.get(existing.candidate_id)
        if existing_candidate is not None:
            existing_scenes.update(existing_candidate.referenced_scene_ids)

    new_scenes = candidate_scenes - existing_scenes
    ratio = len(new_scenes) / max(len(candidate_scenes), 1)
    return ObjectiveResult(
        name="visual_diversity",
        score=ratio,
        detail=f"{len(new_scenes)}/{len(candidate_scenes)} scene segments new to portfolio",
    )


# ── Registry ─────────────────────────────────────────────────────────────

OBJECTIVE_REGISTRY: dict[str, Callable] = {
    "quality": objective_quality,
    "topic_diversity": objective_topic_diversity,
    "speaker_diversity": objective_speaker_diversity,
    "emotional_diversity": objective_emotional_diversity,
    "story_coverage": objective_story_coverage,
    "temporal_coverage": objective_temporal_coverage,
    "visual_diversity": objective_visual_diversity,
}


def compute_all_objectives(
    candidate: CandidateClip,
    selected: list[SelectedCandidate],
    config: PortfolioConfig,
    brain: VideoBrain,
    cg_layer: CandidateGenerationLayer,
    ce_layer: CandidateEvaluationLayer | None,
    ranked_scores: dict[str, float],
) -> dict[str, ObjectiveResult]:
    """Compute all enabled objective scores for a candidate."""
    results: dict[str, ObjectiveResult] = {}
    weight_map = _build_weight_map(config)

    for name, compute_fn in OBJECTIVE_REGISTRY.items():
        weight = weight_map.get(name, 0.0)
        if weight <= 0:
            continue
        try:
            result = compute_fn(candidate, selected, config, brain, cg_layer, ce_layer, ranked_scores)
            results[name] = result
        except Exception:
            logger.exception("Objective computation failed name=%s candidate=%s", name, candidate.candidate_id)
            results[name] = ObjectiveResult(name=name, score=0.0, detail="Computation raised exception")

    return results


def compute_weighted_score(
    objective_results: dict[str, ObjectiveResult],
    config: PortfolioConfig,
) -> float:
    """Compute the weighted sum of objective scores."""
    weight_map = _build_weight_map(config)
    total_weight = 0.0
    weighted_sum = 0.0
    for name, result in objective_results.items():
        weight = weight_map.get(name, 0.0)
        total_weight += weight
        weighted_sum += weight * result.score
    if total_weight > 0:
        return weighted_sum / total_weight
    return 0.0


def compute_diversity_contribution(
    objective_results: dict[str, ObjectiveResult],
    config: PortfolioConfig,
) -> dict[str, float]:
    """Extract diversity-related scores for a candidate's evidence."""
    diversity_axes = [
        "topic_diversity", "speaker_diversity", "emotional_diversity",
        "story_coverage", "temporal_coverage", "visual_diversity",
    ]
    contribution: dict[str, float] = {}
    for axis in diversity_axes:
        result = objective_results.get(axis)
        if result is not None:
            contribution[axis] = round(result.score, 4)
    return contribution


# ── Helpers ──────────────────────────────────────────────────────────────

def _build_weight_map(config: PortfolioConfig) -> dict[str, float]:
    """Build name -> weight map from config."""
    return {
        "quality": config.quality_weight,
        "topic_diversity": config.topic_diversity_weight,
        "speaker_diversity": config.speaker_diversity_weight,
        "emotional_diversity": config.emotional_diversity_weight,
        "story_coverage": config.story_coverage_weight,
        "temporal_coverage": config.temporal_coverage_weight,
        "visual_diversity": config.visual_diversity_weight,
    }


def _build_candidates_map(
    cg_layer: CandidateGenerationLayer | None,
) -> dict[str, CandidateClip]:
    """Build a candidate_id -> CandidateClip lookup."""
    result: dict[str, CandidateClip] = {}
    if cg_layer is not None:
        for c in getattr(cg_layer, "candidates", []):
            result[c.candidate_id] = c
    return result


def _get_video_duration(brain: VideoBrain) -> Optional[float]:
    """Get video duration from brain metadata."""
    metadata = getattr(brain, "metadata", None)
    if metadata is not None:
        return getattr(metadata, "duration_seconds", None)
    return None
