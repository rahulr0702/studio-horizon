"""
services/candidate_evaluation/engine.py

Candidate Evaluation Engine — Studio Horizon's SECOND decision-making module.

Answers ONLY ONE question: "What do we know about this candidate clip?"

Produces an objective, explainable multi-dimensional assessment for each
candidate without ranking, comparing, or filtering.

Pipeline:
   1. For each candidate in CandidateGenerationLayer, run all enabled
      dimension evaluators
   2. Aggregate evidence across all dimensions
   3. Build evaluation profile
   4. Return CandidateEvaluationLayer

Each dimension evaluator is independently replaceable — future ML models
can replace individual dimensions without affecting others.
"""

from __future__ import annotations

import logging
import time as time_module
from datetime import datetime, timezone
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from services.video_intelligence_graph.models import VideoBrain

from services.candidate_generation.models import (
    CandidateClip,
    CandidateGenerationLayer,
)

from .dimensions import (
    evaluate_narrative_importance,
    evaluate_story_coherence,
    evaluate_topic_relevance,
    evaluate_speaker_engagement,
    evaluate_emotional_depth,
    evaluate_emotional_arc,
    evaluate_visual_interest,
    evaluate_content_density,
    evaluate_boundary_quality,
    evaluate_self_containment,
    evaluate_confidence,
)
from .models import (
    CandidateEvaluation,
    CandidateEvaluationLayer,
    CandidateEvaluationProfile,
    EvaluationConfig,
    EvaluationDimension,
    EvaluationEvidence,
)

logger = logging.getLogger(__name__)


# ── Dimension registry ────────────────────────────────────────────────────

DIMENSION_REGISTRY: list[tuple[str, str, object]] = [
    ("narrative_importance", "narrative_importance", evaluate_narrative_importance),
    ("story_coherence", "story_coherence", evaluate_story_coherence),
    ("topic_relevance", "topic_relevance", evaluate_topic_relevance),
    ("speaker_engagement", "speaker_engagement", evaluate_speaker_engagement),
    ("emotional_depth", "emotional_depth", evaluate_emotional_depth),
    ("emotional_arc", "emotional_arc", evaluate_emotional_arc),
    ("visual_interest", "visual_interest", evaluate_visual_interest),
    ("content_density", "content_density", evaluate_content_density),
    ("boundary_quality", "boundary_quality", evaluate_boundary_quality),
    ("self_containment", "self_containment", evaluate_self_containment),
]

# Confidence dimension is run last (needs all other dimension results)
CONFIDENCE_DIMENSION = "evaluation_confidence"


# ── Evidence aggregation ─────────────────────────────────────────────────

def _build_evidence(
    dimensions: dict[str, EvaluationDimension],
    brain: VideoBrain,
    candidate: CandidateClip,
) -> EvaluationEvidence:
    """Aggregate evidence from all dimension evaluations."""
    contributing_layers: set[str] = set()
    missing_layers: set[str] = set()
    all_signals: dict[str, float] = {}
    strengths: list[str] = []
    weaknesses: list[str] = []
    uncertainty_factors: list[str] = []

    for dim_name, dim in dimensions.items():
        # Contributing layers from missing signals
        for sig in dim.missing_signals:
            if sig.endswith("_layer") or sig.endswith("_boundaries"):
                layer_name = sig.replace("_layer", "").replace("_boundaries", "")
                missing_layers.add(layer_name)

        # Positive evidence = strengths
        for ev in dim.positive_evidence:
            strengths.append(f"{dim_name}: {ev}")

        # Negative evidence = weaknesses
        for ev in dim.negative_evidence:
            weaknesses.append(f"{dim_name}: {ev}")

        # Signals
        all_signals.update(dim.supporting_signals)

        # Uncertainty
        if dim.confidence < 0.4:
            uncertainty_factors.append(
                f"Low confidence in {dim_name} ({dim.confidence:.2f})"
            )

    # Determine which layers contributed
    available = _count_available_layers(brain)
    contributing_layers = set(available) - missing_layers

    return EvaluationEvidence(
        contributing_layers=sorted(contributing_layers),
        missing_layers=sorted(missing_layers),
        signal_summary=all_signals,
        strengths=strengths[:10],  # cap at 10
        weaknesses=weaknesses[:10],
        uncertainty_factors=uncertainty_factors[:5],
    )


def _count_available_layers(brain: VideoBrain) -> list[str]:
    """Return names of available intelligence layers."""
    layers = []
    if getattr(brain, "story", None) is not None:
        layers.append("story")
    if getattr(brain, "emotions", None) is not None:
        layers.append("emotion")
    if getattr(brain, "topics", None) is not None:
        layers.append("topic")
    if getattr(brain, "speakers", None) is not None:
        layers.append("speaker")
    if getattr(brain, "scenes", None) is not None:
        layers.append("scene")
    if getattr(brain, "segments", None) is not None:
        layers.append("segment")
    if getattr(brain, "transcript", None) is not None:
        layers.append("transcript")
    features = getattr(brain, "features", None)
    if features is not None and getattr(
        features, "has_usable_analysis", False
    ):
        layers.append("features")
    if getattr(brain, "structure", None) is not None:
        layers.append("structure")
    return layers


def _build_profile(
    evaluations: dict[str, CandidateEvaluation],
    video_id: str,
    total_candidates: int,
) -> CandidateEvaluationProfile:
    """Build aggregated evaluation profile."""
    if not evaluations:
        return CandidateEvaluationProfile(video_id=video_id)

    # Collect all dimension names and scores
    dim_scores: dict[str, list[float]] = {}
    dim_confidences: dict[str, list[float]] = {}
    all_layers: set[str] = set()
    all_missing: set[str] = set()

    for eval_obj in evaluations.values():
        for dim_name, dim in eval_obj.dimensions.items():
            if dim_name == CONFIDENCE_DIMENSION:
                continue
            if dim_name not in dim_scores:
                dim_scores[dim_name] = []
                dim_confidences[dim_name] = []
            dim_scores[dim_name].append(dim.score)
            dim_confidences[dim_name].append(dim.confidence)

        all_layers.update(eval_obj.evidence.contributing_layers)
        all_missing.update(eval_obj.evidence.missing_layers)

    # Average scores per dimension
    avg_scores = {
        name: round(sum(scores) / len(scores), 4)
        for name, scores in dim_scores.items()
    }

    # Coverage: what fraction of evaluations have each dimension?
    eval_count = len(evaluations)
    coverage = {
        name: round(len(scores) / eval_count, 4)
        for name, scores in dim_scores.items()
    }

    # Overall evaluation coverage ratio
    evaluation_coverage = eval_count / max(total_candidates, 1)

    return CandidateEvaluationProfile(
        video_id=video_id,
        total_evaluated=eval_count,
        total_candidates=total_candidates,
        evaluation_coverage_ratio=round(evaluation_coverage, 4),
        dimensions_available=sorted(dim_scores.keys()),
        dimension_coverage=coverage,
        average_dimension_scores=avg_scores,
        has_evaluations=True,
        layers_contributing=sorted(all_layers),
        layers_missing=sorted(all_missing),
    )


# ── Main engine class ────────────────────────────────────────────────────

class CandidateEvaluationEngine:
    """Orchestrates candidate evaluation for one video.

    Runs all enabled dimension evaluators for each candidate,
    aggregates evidence, builds profile, and returns a
    CandidateEvaluationLayer.

    Usage:
        engine = CandidateEvaluationEngine(config=my_config)
        layer = engine.evaluate(brain, cg_layer)

    Stateless and reusable — call evaluate() for each video.
    """

    def __init__(self, config: EvaluationConfig | None = None) -> None:
        self._config = config or EvaluationConfig()

    def evaluate(
        self,
        brain: VideoBrain,
        cg_layer: CandidateGenerationLayer | None,
    ) -> CandidateEvaluationLayer:
        """Run the full candidate evaluation pipeline.

        Pipeline:
          1. For each candidate, run all enabled dimension evaluators
          2. Aggregate evidence
          3. Build profile
          4. Return CandidateEvaluationLayer

        Never raises — missing layers or candidates produce empty results.
        """
        start_time = time_module.perf_counter()
        video_id = brain.video_id

        # Determine candidates to evaluate
        candidates: list[CandidateClip] = []
        if cg_layer is not None:
            candidates = getattr(cg_layer, "candidates", []) or []

        evaluations: dict[str, CandidateEvaluation] = {}
        max_evals = self._config.max_evaluations

        for candidate in candidates[:max_evals]:
            try:
                evaluation = self._evaluate_candidate(brain, candidate)
                evaluations[candidate.candidate_id] = evaluation
            except Exception:
                logger.exception(
                    "CE evaluation failed candidate=%s video=%s",
                    candidate.candidate_id, video_id,
                )

        # Build profile
        profile = _build_profile(evaluations, video_id, len(candidates))

        elapsed = time_module.perf_counter() - start_time

        logger.info(
            "CE complete video=%s candidates=%d evaluated=%d elapsed=%.4fs",
            video_id, len(candidates), len(evaluations), elapsed,
        )

        return CandidateEvaluationLayer(
            schema_version=1,
            video_id=video_id,
            evaluations=evaluations,
            profile=profile,
            total_evaluations=len(evaluations),
            engine_version="1.0",
            elapsed_seconds=elapsed,
            generated_at=datetime.now(timezone.utc),
        )

    def _evaluate_candidate(
        self,
        brain: VideoBrain,
        candidate: CandidateClip,
    ) -> CandidateEvaluation:
        """Evaluate a single candidate across all enabled dimensions."""
        dimensions: dict[str, EvaluationDimension] = {}
        dim_scores: dict[str, float] = {}
        dim_confidences: dict[str, float] = {}

        # Run standard dimensions
        for dim_name, config_attr, evaluator in DIMENSION_REGISTRY:
            enabled = getattr(self._config, f"enable_{dim_name}", True)
            if not enabled:
                continue

            try:
                dim = evaluator(brain, candidate, self._config)
                dimensions[dim_name] = dim
                dim_scores[dim_name] = dim.score
                dim_confidences[dim_name] = dim.confidence
            except Exception:
                logger.exception(
                    "CE dimension=%s failed candidate=%s",
                    dim_name, candidate.candidate_id,
                )
                dimensions[dim_name] = EvaluationDimension(
                    dimension_name=dim_name,
                    score=0.5,
                    confidence=0.0,
                    negative_evidence=[f"Dimension evaluator failed"],
                    reasoning=f"Evaluator error for {dim_name}",
                )

        # Run confidence dimension last (needs other dimension results)
        try:
            conf_dim = evaluate_confidence(
                brain, candidate, self._config,
                dimension_scores=dim_scores,
                dimension_confidences=dim_confidences,
            )
            dimensions[CONFIDENCE_DIMENSION] = conf_dim
        except Exception:
            logger.exception(
                "CE confidence dimension failed candidate=%s",
                candidate.candidate_id,
            )

        # Aggregate evidence
        evidence = _build_evidence(dimensions, brain, candidate)

        # Overall confidence: average of all dimension confidences minus confidence dimension
        dim_conf_values = [
            d.confidence for name, d in dimensions.items()
            if name != CONFIDENCE_DIMENSION
        ]
        overall_confidence = (
            sum(dim_conf_values) / len(dim_conf_values)
            if dim_conf_values else 0.0
        )

        # Assessment summary
        high_dims = [
            name for name, d in dimensions.items()
            if name != CONFIDENCE_DIMENSION and d.score >= 0.7
        ]
        low_dims = [
            name for name, d in dimensions.items()
            if name != CONFIDENCE_DIMENSION and d.score < 0.4
        ]

        summary_parts = []
        if high_dims:
            summary_parts.append(f"Strong dimensions: {', '.join(high_dims)}")
        if low_dims:
            summary_parts.append(f"Weak dimensions: {', '.join(low_dims)}")
        if not summary_parts:
            summary_parts.append("All dimensions moderate")
        summary_parts.append(f"Overall confidence: {overall_confidence:.2f}")
        assessment_summary = "; ".join(summary_parts)

        # Reasoning trace
        trace_parts = []
        for dim_name in sorted(dimensions.keys()):
            dim = dimensions[dim_name]
            trace_parts.append(
                f"{dim_name}: score={dim.score:.3f}, confidence={dim.confidence:.3f}"
            )
        reasoning_trace = "\n".join(trace_parts)

        return CandidateEvaluation(
            candidate_id=candidate.candidate_id,
            video_id=candidate.video_id,
            dimensions=dimensions,
            evidence=evidence,
            overall_confidence=round(overall_confidence, 4),
            assessment_summary=assessment_summary,
            reasoning_trace=reasoning_trace,
        )
