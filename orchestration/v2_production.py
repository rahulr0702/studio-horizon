"""Production adapter for the existing V2 decision engines.

This module does not implement candidate generation, evaluation, ranking,
portfolio selection, or boundary refinement. It calls the existing engines in
their documented order, validates the contracts between them, applies the one
authoritative production policy, persists the resulting VIG layers, and maps
the final refined decisions onto the existing production clip contract.

The legacy detector remains the fallback. This module never fabricates a
candidate or turns a failed engine result into an apparent success.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Optional

from infrastructure.config import InfrastructureConfig, default_infra_config
from services.boundary_refinement.engine import BoundaryRefinementEngine
from services.boundary_refinement.models import (
    BoundaryAdjustment,
    BoundaryRefinementLayer,
    RefinedClip,
    RefinementConfig,
)
from services.candidate_evaluation.engine import CandidateEvaluationEngine
from services.candidate_evaluation.models import (
    CandidateEvaluationLayer,
    EvaluationConfig,
)
from services.candidate_generation.engine import CandidateGenerationEngine
from services.candidate_generation.models import (
    CandidateClip as V2CandidateClip,
    CandidateGenerationLayer,
    GenerationConfig,
)
from services.candidate_ranking.engine import CandidateRankingEngine
from services.candidate_ranking.models import (
    CandidateRankingLayer,
    RankingConfig,
)
from services.clip_detection_engine.contracts.clip_contracts import (
    ClipCandidate as ProductionClip,
    RankingMetadata,
)
from services.portfolio_selection.engine import PortfolioSelectionEngine
from services.portfolio_selection.models import (
    PortfolioConfig,
    PortfolioSelectionLayer,
    SelectedCandidate,
)
from services.video_intelligence_graph.decision_trace import (
    CandidateDecisionTrace,
    DecisionTraceLayer,
    LayerReference,
    ProductionClipTrace,
    RefinementTrace,
    SelectionTrace,
)
from services.video_intelligence_graph.models import VideoBrain
from services.video_intelligence_graph.service import (
    VideoIntelligenceGraphService,
)
from services.video_intelligence_graph.versioning import GraphLayerType

logger = logging.getLogger(__name__)

_EPSILON = 1e-6


# ── Structured failures ───────────────────────────────────────────────────


class V2SelectionError(RuntimeError):
    """A V2 stage produced a result that cannot safely reach production."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        stage: str = "validation",
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.stage = stage
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "stage": self.stage,
            "message": str(self),
            "details": self.details,
        }


class ProductionPolicyError(V2SelectionError):
    """The configured production policy is impossible or contradictory."""


class V2PersistenceError(V2SelectionError):
    """A V2 decision layer or trace could not be persisted."""


# ── Authoritative production policy ───────────────────────────────────────


@dataclass(frozen=True)
class ProductionSelectionPolicy:
    """The single production policy shared by all V2 stages.

    Counts and durations come from the product configuration. Diversity,
    overlap, candidate-pool, and refinement limits are also defined here so
    the engines cannot silently disagree about them.
    """

    requested_clip_count: int
    effective_clip_count: int
    max_clip_count: int
    min_clip_count: int
    min_clip_duration: float
    max_clip_duration: float
    max_overlap_ratio: float
    max_duplicate_topic: int
    max_duplicate_speaker: int
    max_duplicate_story_phase: int
    min_gap_seconds: float
    use_routing: bool
    max_candidates_total: int
    max_candidates_per_strategy: int
    max_candidates_to_consider: int
    max_evaluations: int
    max_candidates_to_rank: int
    max_refinement_extension: float
    max_sentence_extension: float
    source_duration: Optional[float] = None
    warnings: tuple[str, ...] = ()

    @classmethod
    def from_job_config(
        cls,
        job_config: dict[str, Any] | None,
        config: InfrastructureConfig = default_infra_config,
        *,
        source_duration: Optional[float] = None,
    ) -> "ProductionSelectionPolicy":
        job_config = job_config or {}
        requested = _coerce_int(
            job_config.get("clip_count"), config.DEFAULT_CLIP_COUNT
        )
        if requested < 1:
            raise ProductionPolicyError(
                "invalid_requested_clip_count",
                f"Requested clip count must be at least 1, got {requested}.",
                stage="policy",
            )

        max_clip_count = int(config.MAX_CLIP_COUNT)
        if max_clip_count < 1:
            raise ProductionPolicyError(
                "invalid_max_clip_count",
                f"MAX_CLIP_COUNT must be at least 1, got {max_clip_count}.",
                stage="policy",
            )

        warnings: list[str] = []
        effective = min(requested, max_clip_count)
        if requested > max_clip_count:
            warnings.append(
                f"Requested {requested} clips exceeds MAX_CLIP_COUNT="
                f"{max_clip_count}; the effective request is {effective}."
            )

        min_duration = float(config.MIN_CLIP_DURATION_SECONDS)
        max_duration = float(config.MAX_CLIP_DURATION_SECONDS)
        if min_duration <= 0:
            raise ProductionPolicyError(
                "invalid_min_clip_duration",
                f"MIN_CLIP_DURATION_SECONDS must be > 0, got {min_duration}.",
                stage="policy",
            )
        if max_duration < min_duration:
            raise ProductionPolicyError(
                "invalid_clip_duration_range",
                f"MAX_CLIP_DURATION_SECONDS ({max_duration}) is below "
                f"MIN_CLIP_DURATION_SECONDS ({min_duration}).",
                stage="policy",
            )

        max_overlap = float(config.V2_MAX_OVERLAP_RATIO)
        if not 0.0 <= max_overlap <= 1.0:
            raise ProductionPolicyError(
                "invalid_overlap_ratio",
                f"V2_MAX_OVERLAP_RATIO must be in [0, 1], got {max_overlap}.",
                stage="policy",
            )

        max_candidates_total = int(config.V2_MAX_CANDIDATES_TOTAL)
        max_per_strategy = int(config.V2_MAX_CANDIDATES_PER_STRATEGY)
        if max_candidates_total < effective:
            raise ProductionPolicyError(
                "candidate_pool_too_small",
                f"V2_MAX_CANDIDATES_TOTAL ({max_candidates_total}) cannot "
                f"support the effective requested clip count ({effective}).",
                stage="policy",
            )
        if max_per_strategy < 1:
            raise ProductionPolicyError(
                "invalid_candidates_per_strategy",
                "V2_MAX_CANDIDATES_PER_STRATEGY must be at least 1.",
                stage="policy",
            )

        max_refinement_extension = float(
            config.V2_MAX_REFINEMENT_EXTENSION_SECONDS
        )
        if max_refinement_extension < 0:
            raise ProductionPolicyError(
                "invalid_refinement_extension",
                "V2_MAX_REFINEMENT_EXTENSION_SECONDS must be >= 0.",
                stage="policy",
            )

        max_sentence_extension = float(
            config.V2_MAX_SENTENCE_EXTENSION_SECONDS
        )
        if max_sentence_extension < 0:
            raise ProductionPolicyError(
                "invalid_sentence_extension",
                "V2_MAX_SENTENCE_EXTENSION_SECONDS must be >= 0.",
                stage="policy",
            )

        for name, value in (
            ("V2_MAX_DUPLICATE_TOPIC", config.V2_MAX_DUPLICATE_TOPIC),
            ("V2_MAX_DUPLICATE_SPEAKER", config.V2_MAX_DUPLICATE_SPEAKER),
            (
                "V2_MAX_DUPLICATE_STORY_PHASE",
                config.V2_MAX_DUPLICATE_STORY_PHASE,
            ),
        ):
            if int(value) < 1:
                raise ProductionPolicyError(
                    "invalid_diversity_limit",
                    f"{name} must be at least 1.",
                    stage="policy",
                )

        min_gap = float(config.V2_MIN_GAP_SECONDS)
        if min_gap < 0:
            raise ProductionPolicyError(
                "invalid_min_gap",
                "V2_MIN_GAP_SECONDS must be >= 0.",
                stage="policy",
            )

        if source_duration is not None and source_duration > 0:
            if source_duration + _EPSILON < min_duration:
                raise ProductionPolicyError(
                    "media_too_short_for_policy",
                    f"Media duration ({source_duration:.3f}s) is shorter than "
                    f"the minimum clip duration ({min_duration:.3f}s).",
                    stage="policy",
                    details={"source_duration": source_duration},
                )

        return cls(
            requested_clip_count=requested,
            effective_clip_count=effective,
            max_clip_count=max_clip_count,
            min_clip_count=1,
            min_clip_duration=min_duration,
            max_clip_duration=max_duration,
            max_overlap_ratio=max_overlap,
            max_duplicate_topic=int(config.V2_MAX_DUPLICATE_TOPIC),
            max_duplicate_speaker=int(config.V2_MAX_DUPLICATE_SPEAKER),
            max_duplicate_story_phase=int(
                config.V2_MAX_DUPLICATE_STORY_PHASE
            ),
            min_gap_seconds=min_gap,
            use_routing=bool(config.V2_USE_ROUTING),
            max_candidates_total=max_candidates_total,
            max_candidates_per_strategy=max_per_strategy,
            max_candidates_to_consider=max_candidates_total,
            max_evaluations=max_candidates_total,
            max_candidates_to_rank=max_candidates_total,
            max_refinement_extension=max_refinement_extension,
            max_sentence_extension=max_sentence_extension,
            source_duration=source_duration,
            warnings=tuple(warnings),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested_clip_count": self.requested_clip_count,
            "effective_clip_count": self.effective_clip_count,
            "max_clip_count": self.max_clip_count,
            "min_clip_count": self.min_clip_count,
            "min_clip_duration": self.min_clip_duration,
            "max_clip_duration": self.max_clip_duration,
            "max_overlap_ratio": self.max_overlap_ratio,
            "max_duplicate_topic": self.max_duplicate_topic,
            "max_duplicate_speaker": self.max_duplicate_speaker,
            "max_duplicate_story_phase": self.max_duplicate_story_phase,
            "min_gap_seconds": self.min_gap_seconds,
            "use_routing": self.use_routing,
            "max_candidates_total": self.max_candidates_total,
            "max_candidates_per_strategy": self.max_candidates_per_strategy,
            "max_candidates_to_consider": self.max_candidates_to_consider,
            "max_evaluations": self.max_evaluations,
            "max_candidates_to_rank": self.max_candidates_to_rank,
            "max_refinement_extension": self.max_refinement_extension,
            "max_sentence_extension": self.max_sentence_extension,
            "source_duration": self.source_duration,
            "warnings": list(self.warnings),
        }

    def engine_configs(self) -> dict[str, Any]:
        """Build the existing engines' configs from the shared policy."""
        return {
            "generation": GenerationConfig(
                min_candidate_duration=self.min_clip_duration,
                max_candidate_duration=self.max_clip_duration,
                max_candidates_total=self.max_candidates_total,
                max_candidates_per_strategy=self.max_candidates_per_strategy,
            ),
            "evaluation": EvaluationConfig(
                max_evaluations=self.max_evaluations,
            ),
            "ranking": RankingConfig(
                policy_name=None if self.use_routing else "default",
                max_candidates_to_rank=self.max_candidates_to_rank,
            ),
            "portfolio": PortfolioConfig(
                max_candidates_to_consider=self.max_candidates_to_consider,
                max_clips=self.effective_clip_count,
                min_clips=min(self.min_clip_count, self.effective_clip_count),
                max_overlap_ratio=self.max_overlap_ratio,
                max_duplicate_topic=self.max_duplicate_topic,
                max_duplicate_speaker=self.max_duplicate_speaker,
                max_duplicate_story_phase=self.max_duplicate_story_phase,
                min_gap_seconds=self.min_gap_seconds,
            ),
            "refinement": RefinementConfig(
                max_start_extension=self.max_refinement_extension,
                max_end_extension=self.max_refinement_extension,
                max_sentence_extension=self.max_sentence_extension,
                min_clip_duration=self.min_clip_duration,
                max_clip_duration=self.max_clip_duration,
            ),
        }


# ── Result contract ───────────────────────────────────────────────────────


@dataclass
class V2SelectionResult:
    """Structured result of a production V2 selection attempt."""

    success: bool
    video_id: str
    policy: ProductionSelectionPolicy
    clips: list[ProductionClip] = field(default_factory=list)
    generation: Optional[CandidateGenerationLayer] = None
    evaluation: Optional[CandidateEvaluationLayer] = None
    ranking: Optional[CandidateRankingLayer] = None
    portfolio: Optional[PortfolioSelectionLayer] = None
    refinement: Optional[BoundaryRefinementLayer] = None
    layer_refs: dict[str, LayerReference] = field(default_factory=dict)
    persisted_layers: list[str] = field(default_factory=list)
    candidate_count: int = 0
    selected_count: int = 0
    refined_count: int = 0
    warnings: list[str] = field(default_factory=list)
    corrections: list[str] = field(default_factory=list)
    failure: Optional[V2SelectionError] = None

    @property
    def selected_ids(self) -> list[str]:
        return [clip.clip_id for clip in self.clips]


# ── Public entry point ────────────────────────────────────────────────────


def run_v2_selection(
    brain: VideoBrain,
    policy: ProductionSelectionPolicy,
    service: VideoIntelligenceGraphService,
    *,
    video_id: Optional[str] = None,
) -> V2SelectionResult:
    """Run the existing V2 decision chain and persist its decision layers.

    This function validates each stage and returns a structured failure rather
    than treating an empty engine result as success. It does not persist the
    decision trace: the caller must persist production clip records first, then
    call :func:`persist_decision_trace`.
    """
    video_id = video_id or brain.video_id
    result = V2SelectionResult(
        success=False,
        video_id=video_id,
        policy=policy,
        warnings=list(policy.warnings),
    )

    try:
        _validate_brain(brain, video_id, policy, result.warnings)
        configs = policy.engine_configs()

        # 1. Generate candidates from the persisted VideoBrain.
        cg_layer = CandidateGenerationEngine(
            configs["generation"]
        ).generate(brain)
        cg_layer = _validate_and_normalize_generation(
            cg_layer, brain, policy, result.warnings
        )
        result.generation = cg_layer
        result.candidate_count = len(cg_layer.candidates)

        # 2. Evaluate the generated candidates.
        ce_layer = CandidateEvaluationEngine(
            configs["evaluation"]
        ).evaluate(brain, cg_layer)
        ce_layer = _validate_evaluation(
            ce_layer, cg_layer, result.warnings
        )
        result.evaluation = ce_layer

        # 3. Rank evaluated candidates.
        cr_layer = CandidateRankingEngine(configs["ranking"]).rank(
            brain, cg_layer, ce_layer
        )
        cr_layer = _validate_ranking(cr_layer, cg_layer, ce_layer)
        result.ranking = cr_layer

        # 4. Select the portfolio under the production count/diversity policy.
        ps_layer = PortfolioSelectionEngine(configs["portfolio"]).select(
            brain, cr_layer, ce_layer, cg_layer
        )
        ps_layer = _validate_portfolio(
            ps_layer, cr_layer, cg_layer, policy, result.warnings
        )
        result.portfolio = ps_layer
        result.selected_count = len(ps_layer.selected_candidates)

        # 5. Refine the selected boundaries and enforce final policy bounds.
        br_layer = BoundaryRefinementEngine(configs["refinement"]).refine(
            brain, ps_layer, cg_layer
        )
        br_layer, corrections = _finalize_refinement(
            br_layer,
            ps_layer,
            cg_layer,
            policy,
            source_duration=_resolve_source_duration(brain, policy),
        )
        result.refinement = br_layer
        result.refined_count = len(br_layer.refined_clips)
        result.corrections.extend(corrections)
        result.warnings.extend(corrections)

        # 6. Persist every decision layer before production records exist.
        _persist_decision_layers(
            service, video_id, result
        )

        # 7. Map final refined decisions to the production clip contract.
        result.clips = _map_to_production_clips(
            brain, cg_layer, ce_layer, cr_layer, ps_layer, br_layer, policy
        )
        _validate_production_clips(result.clips, policy)

        result.success = True
        return result

    except V2SelectionError as exc:
        result.failure = exc
        result.success = False
        logger.warning(
            "V2 production selection failed code=%s stage=%s video=%s: %s",
            exc.code,
            exc.stage,
            video_id,
            exc,
        )
        return result
    except Exception as exc:  # pragma: no cover - defensive boundary
        logger.exception(
            "Unexpected V2 production selection failure video=%s", video_id
        )
        failure = V2SelectionError(
            "unexpected_error",
            f"{type(exc).__name__}: {exc}",
            stage="unknown",
        )
        result.failure = failure
        result.success = False
        return result


# ── Validation helpers ────────────────────────────────────────────────────


def _validate_brain(
    brain: VideoBrain,
    video_id: str,
    policy: ProductionSelectionPolicy,
    warnings: list[str],
) -> None:
    if brain.video_id != video_id:
        raise V2SelectionError(
            "video_id_mismatch",
            f"VideoBrain video_id={brain.video_id!r} does not match "
            f"production video_id={video_id!r}.",
        )

    transcript = brain.transcript
    if transcript is None:
        raise V2SelectionError(
            "transcript_layer_unavailable",
            "The V2 chain requires a persisted transcript layer.",
        )
    if not transcript.segments:
        raise V2SelectionError(
            "transcript_empty",
            "The persisted transcript layer contains no segments.",
        )

    available_intelligence = [
        name
        for name in ("segments", "story", "topics", "speakers", "scenes", "emotions")
        if getattr(brain, name, None) is not None
    ]
    if not available_intelligence:
        raise V2SelectionError(
            "intelligence_layers_unavailable",
            "No persisted intelligence layer can supply candidate-generation "
            "signals (segments, story, topics, speakers, scenes, emotions).",
        )

    features = brain.features
    if features is not None and not getattr(
        features, "has_usable_analysis", False
    ):
        warnings.append(
            "Feature layer is present but not usable "
            f"(status={getattr(features, 'analysis_status', 'unknown')}); "
            "candidate evaluation will mark feature signals as missing."
        )
    structure = brain.structure
    if structure is not None and getattr(
        structure, "analysis_status", "not_run"
    ) not in ("completed", "partial"):
        warnings.append(
            "Structure layer is present but not usable "
            f"(status={getattr(structure, 'analysis_status', 'unknown')}); "
            "visual boundary signals will be treated as missing."
        )
    if brain.routing is None:
        warnings.append(
            "Routing layer is missing; ranking uses the default policy."
        )

    source_duration = _resolve_source_duration(brain, policy)
    if source_duration is not None and source_duration > 0:
        if source_duration + _EPSILON < policy.min_clip_duration:
            raise V2SelectionError(
                "media_too_short_for_policy",
                f"Media duration ({source_duration:.3f}s) is shorter than the "
                f"minimum clip duration ({policy.min_clip_duration:.3f}s).",
            )


def _validate_and_normalize_generation(
    layer: CandidateGenerationLayer,
    brain: VideoBrain,
    policy: ProductionSelectionPolicy,
    warnings: list[str],
) -> CandidateGenerationLayer:
    if layer.video_id != brain.video_id:
        raise V2SelectionError(
            "candidate_generation_video_mismatch",
            f"Candidate generation returned video_id={layer.video_id!r} "
            f"for {brain.video_id!r}.",
            stage="candidate_generation",
        )
    if not layer.candidates:
        raise V2SelectionError(
            "no_candidates",
            "Candidate generation produced no candidates.",
            stage="candidate_generation",
        )

    source_duration = _resolve_source_duration(brain, policy)
    seen_ids: set[str] = set()
    seen_ranges: set[tuple[float, float]] = set()
    valid: list[V2CandidateClip] = []

    for candidate in layer.candidates:
        if candidate.video_id != brain.video_id:
            raise V2SelectionError(
                "candidate_video_mismatch",
                f"Candidate {candidate.candidate_id!r} belongs to "
                f"{candidate.video_id!r}, not {brain.video_id!r}.",
                stage="candidate_generation",
            )
        if not candidate.candidate_id:
            raise V2SelectionError(
                "candidate_id_empty",
                "Candidate generation produced a candidate with an empty ID.",
                stage="candidate_generation",
            )
        if len(candidate.candidate_id) > 64:
            raise V2SelectionError(
                "candidate_id_too_long",
                f"Candidate ID {candidate.candidate_id!r} exceeds the "
                "production clip_id column limit of 64 characters.",
                stage="candidate_generation",
            )
        if candidate.candidate_id in seen_ids:
            raise V2SelectionError(
                "candidate_id_duplicate",
                f"Candidate generation produced duplicate ID "
                f"{candidate.candidate_id!r}.",
                stage="candidate_generation",
            )
        seen_ids.add(candidate.candidate_id)

        start = float(candidate.start_time)
        end = float(candidate.end_time)
        if not math.isfinite(start) or not math.isfinite(end) or end <= start:
            raise V2SelectionError(
                "candidate_range_invalid",
                f"Candidate {candidate.candidate_id!r} has invalid range "
                f"[{start}, {end}].",
                stage="candidate_generation",
            )

        if source_duration is not None and source_duration > 0:
            if start >= source_duration - _EPSILON:
                warnings.append(
                    f"Candidate {candidate.candidate_id} starts at or after "
                    f"the media duration and was excluded."
                )
                continue
            if end > source_duration + _EPSILON:
                warnings.append(
                    f"Candidate {candidate.candidate_id} end was clamped from "
                    f"{end:.3f}s to the media duration {source_duration:.3f}s."
                )
                end = source_duration
                candidate = candidate.model_copy(update={"end_time": end})

        duration = end - start
        if duration + _EPSILON < policy.min_clip_duration:
            warnings.append(
                f"Candidate {candidate.candidate_id} duration "
                f"{duration:.3f}s is below the product minimum "
                f"{policy.min_clip_duration:.3f}s and was excluded."
            )
            continue
        if duration - _EPSILON > policy.max_clip_duration:
            warnings.append(
                f"Candidate {candidate.candidate_id} duration "
                f"{duration:.3f}s exceeds the product maximum "
                f"{policy.max_clip_duration:.3f}s and was excluded."
            )
            continue

        key = (round(start, 3), round(end, 3))
        if key in seen_ranges:
            warnings.append(
                f"Candidate {candidate.candidate_id} duplicates time range "
                f"[{start:.3f}, {end:.3f}] and was excluded."
            )
            continue
        seen_ranges.add(key)
        valid.append(candidate)

    if not valid:
        raise V2SelectionError(
            "no_candidates_after_policy",
            "Candidate generation produced no candidate that satisfies the "
            "production duration policy.",
            stage="candidate_generation",
        )

    total_duration = sum(c.end_time - c.start_time for c in valid)
    profile = layer.profile.model_copy(
        update={
            "total_candidates": len(valid),
            "total_duration_seconds": round(total_duration, 4),
            "average_candidate_duration": round(
                total_duration / len(valid), 4
            ),
            "has_candidates": True,
        }
    )
    return layer.model_copy(
        update={
            "candidates": valid,
            "total_candidates": len(valid),
            "profile": profile,
        }
    )


def _validate_evaluation(
    layer: CandidateEvaluationLayer,
    cg_layer: CandidateGenerationLayer,
    warnings: list[str],
) -> CandidateEvaluationLayer:
    candidate_ids = {c.candidate_id for c in cg_layer.candidates}
    if not layer.evaluations:
        raise V2SelectionError(
            "no_evaluations",
            "Candidate evaluation produced no evaluations.",
            stage="candidate_evaluation",
        )

    for candidate_id, evaluation in layer.evaluations.items():
        if candidate_id not in candidate_ids:
            raise V2SelectionError(
                "evaluation_candidate_unknown",
                f"Evaluation references unknown candidate {candidate_id!r}.",
                stage="candidate_evaluation",
            )
        if evaluation.candidate_id != candidate_id:
            raise V2SelectionError(
                "evaluation_id_mismatch",
                f"Evaluation key {candidate_id!r} does not match its "
                f"candidate_id {evaluation.candidate_id!r}.",
                stage="candidate_evaluation",
            )

    missing = sorted(candidate_ids - set(layer.evaluations))
    if missing:
        warnings.append(
            f"{len(missing)} generated candidate(s) have no evaluation and "
            f"cannot be ranked: {', '.join(missing[:5])}"
        )
    return layer


def _validate_ranking(
    layer: CandidateRankingLayer,
    cg_layer: CandidateGenerationLayer,
    ce_layer: CandidateEvaluationLayer,
) -> CandidateRankingLayer:
    if not layer.ranked_candidates:
        raise V2SelectionError(
            "no_ranked_candidates",
            "Candidate ranking produced no ranked candidates.",
            stage="candidate_ranking",
        )

    cg_ids = {c.candidate_id for c in cg_layer.candidates}
    ce_ids = set(ce_layer.evaluations)
    seen_ids: set[str] = set()
    seen_ranks: set[int] = set()
    for ranked in layer.ranked_candidates:
        if ranked.candidate_id not in cg_ids:
            raise V2SelectionError(
                "ranking_candidate_unknown",
                f"Ranking references candidate {ranked.candidate_id!r} that "
                "is not in the generation layer.",
                stage="candidate_ranking",
            )
        if ranked.candidate_id not in ce_ids:
            raise V2SelectionError(
                "ranking_without_evaluation",
                f"Ranking references candidate {ranked.candidate_id!r} that "
                "has no evaluation.",
                stage="candidate_ranking",
            )
        if ranked.candidate_id in seen_ids:
            raise V2SelectionError(
                "ranking_candidate_duplicate",
                f"Ranking contains duplicate candidate "
                f"{ranked.candidate_id!r}.",
                stage="candidate_ranking",
            )
        if ranked.rank < 1 or ranked.rank in seen_ranks:
            raise V2SelectionError(
                "ranking_rank_invalid",
                f"Ranking has invalid or duplicate rank {ranked.rank} for "
                f"candidate {ranked.candidate_id!r}.",
                stage="candidate_ranking",
            )
        if not 0.0 <= ranked.composite_score <= 1.0:
            raise V2SelectionError(
                "ranking_score_invalid",
                f"Ranking score {ranked.composite_score} for candidate "
                f"{ranked.candidate_id!r} is outside [0, 1].",
                stage="candidate_ranking",
            )
        seen_ids.add(ranked.candidate_id)
        seen_ranks.add(ranked.rank)
    return layer


def _validate_portfolio(
    layer: PortfolioSelectionLayer,
    ranking_layer: CandidateRankingLayer,
    cg_layer: CandidateGenerationLayer,
    policy: ProductionSelectionPolicy,
    warnings: list[str],
) -> PortfolioSelectionLayer:
    selected = list(layer.selected_candidates)
    if not selected:
        raise V2SelectionError(
            "no_selected_candidates",
            "Portfolio selection produced an empty portfolio.",
            stage="portfolio_selection",
        )
    if len(selected) > policy.effective_clip_count:
        raise V2SelectionError(
            "selected_count_exceeded",
            f"Portfolio selected {len(selected)} clips but the effective "
            f"request is {policy.effective_clip_count}.",
            stage="portfolio_selection",
        )

    ranked_ids = {r.candidate_id for r in ranking_layer.ranked_candidates}
    candidate_map = {c.candidate_id: c for c in cg_layer.candidates}
    seen: set[str] = set()
    for selected_candidate in selected:
        candidate_id = selected_candidate.candidate_id
        if candidate_id not in ranked_ids:
            raise V2SelectionError(
                "selected_candidate_unknown",
                f"Portfolio selected {candidate_id!r}, which is not ranked.",
                stage="portfolio_selection",
            )
        if candidate_id not in candidate_map:
            raise V2SelectionError(
                "selected_candidate_missing_generation",
                f"Portfolio selected {candidate_id!r}, which has no generation "
                "boundaries.",
                stage="portfolio_selection",
            )
        if candidate_id in seen:
            raise V2SelectionError(
                "selected_candidate_duplicate",
                f"Portfolio selected {candidate_id!r} more than once.",
                stage="portfolio_selection",
            )
        seen.add(candidate_id)

    # Re-check overlap with the same per-candidate denominator the portfolio
    # constraint uses. This catches an engine regression instead of silently
    # emitting overlapping production clips.
    for index, current in enumerate(selected):
        current_clip = candidate_map[current.candidate_id]
        current_duration = current_clip.duration
        for previous in selected[:index]:
            previous_clip = candidate_map[previous.candidate_id]
            overlap = _overlap_ratio(
                current_clip.start_time,
                current_clip.end_time,
                previous_clip.start_time,
                previous_clip.end_time,
                denominator=current_duration,
            )
            if overlap > policy.max_overlap_ratio + _EPSILON:
                raise V2SelectionError(
                    "portfolio_overlap_violation",
                    f"Portfolio overlap {overlap:.3f} between "
                    f"{previous.candidate_id!r} and {current.candidate_id!r} "
                    f"exceeds {policy.max_overlap_ratio:.3f}.",
                    stage="portfolio_selection",
                )

    if len(selected) < policy.effective_clip_count:
        warnings.append(
            f"Portfolio selected {len(selected)} of the requested "
            f"{policy.effective_clip_count} clips; constraints or the "
            "candidate pool prevented filling the request."
        )
    return layer


def _finalize_refinement(
    layer: BoundaryRefinementLayer,
    portfolio: PortfolioSelectionLayer,
    cg_layer: CandidateGenerationLayer,
    policy: ProductionSelectionPolicy,
    *,
    source_duration: Optional[float],
) -> tuple[BoundaryRefinementLayer, list[str]]:
    selected_by_id = {
        selected.candidate_id: selected
        for selected in portfolio.selected_candidates
    }
    candidate_by_id = {c.candidate_id: c for c in cg_layer.candidates}
    refined_by_id = {r.candidate_id: r for r in layer.refined_clips}

    if set(refined_by_id) != set(selected_by_id):
        missing = sorted(set(selected_by_id) - set(refined_by_id))
        extra = sorted(set(refined_by_id) - set(selected_by_id))
        raise V2SelectionError(
            "refinement_candidate_mismatch",
            f"Boundary refinement returned IDs that do not match the selected "
            f"portfolio (missing={missing[:5]}, extra={extra[:5]}).",
            stage="boundary_refinement",
        )

    corrections: list[str] = []
    final_ranges: dict[str, tuple[float, float]] = {}
    original_ranges: dict[str, tuple[float, float]] = {}

    for candidate_id, selected in selected_by_id.items():
        candidate = candidate_by_id.get(candidate_id)
        refined = refined_by_id.get(candidate_id)
        if candidate is None or refined is None:
            raise V2SelectionError(
                "refinement_candidate_missing",
                f"Boundary refinement is missing candidate {candidate_id!r}.",
                stage="boundary_refinement",
            )

        original_start = float(candidate.start_time)
        original_end = float(candidate.end_time)
        original_ranges[candidate_id] = (original_start, original_end)

        start = float(refined.refined_start)
        end = float(refined.refined_end)
        reason: list[str] = []

        if not math.isfinite(start) or not math.isfinite(end):
            start, end = original_start, original_end
            reason.append("non-finite refined boundary reverted to candidate")

        if source_duration is not None and source_duration > 0:
            if start < 0:
                start = 0.0
                reason.append("negative start clamped to 0")
            if end > source_duration + _EPSILON:
                end = source_duration
                reason.append(
                    f"end clamped to media duration {source_duration:.3f}s"
                )

        duration = end - start
        if end <= start + _EPSILON or not _duration_within_policy(
            duration, policy
        ):
            start, end = original_start, original_end
            reason.append(
                "refined duration outside the production policy; reverted to "
                "the selected candidate boundaries"
            )

        if reason:
            message = (
                f"{candidate_id}: " + "; ".join(reason)
            )
            corrections.append(message)
        final_ranges[candidate_id] = (start, end)

    # Enforce overlap on the final ranges. Reverting an offending clip to its
    # already-validated candidate boundaries is deterministic and never invents
    # a new time range.
    order = [
        selected.candidate_id
        for selected in sorted(
            portfolio.selected_candidates,
            key=lambda item: item.selection_order or 10**9,
        )
    ]
    for _ in range(len(order) + 1):
        violation: Optional[tuple[str, str]] = None
        for index, first_id in enumerate(order):
            first = final_ranges[first_id]
            for second_id in order[index + 1 :]:
                second = final_ranges[second_id]
                overlap = _overlap_ratio(
                    first[0],
                    first[1],
                    second[0],
                    second[1],
                    denominator=min(
                        max(first[1] - first[0], _EPSILON),
                        max(second[1] - second[0], _EPSILON),
                    ),
                )
                if overlap > policy.max_overlap_ratio + _EPSILON:
                    violation = (first_id, second_id)
                    break
            if violation:
                break
        if violation is None:
            break

        first_id, second_id = violation
        reverted = False
        for candidate_id in (second_id, first_id):
            current = final_ranges[candidate_id]
            original = original_ranges[candidate_id]
            if not _same_range(current, original):
                final_ranges[candidate_id] = original
                corrections.append(
                    f"{candidate_id}: refined range reverted to selected "
                    "candidate boundaries to satisfy the overlap policy"
                )
                reverted = True
                break
        if not reverted:
            raise V2SelectionError(
                "refined_constraints_infeasible",
                "The selected portfolio cannot satisfy the overlap policy even "
                "with candidate boundaries.",
                stage="boundary_refinement",
            )

    # Exact duplicate ranges are never acceptable production output.
    seen_ranges: dict[tuple[float, float], str] = {}
    for candidate_id in order:
        start, end = final_ranges[candidate_id]
        key = (round(start, 3), round(end, 3))
        if key in seen_ranges:
            original = original_ranges[candidate_id]
            if _same_range((start, end), original):
                raise V2SelectionError(
                    "duplicate_refined_ranges",
                    f"Candidates {seen_ranges[key]!r} and {candidate_id!r} "
                    "have duplicate final ranges.",
                    stage="boundary_refinement",
                )
            final_ranges[candidate_id] = original
            corrections.append(
                f"{candidate_id}: duplicate refined range reverted to selected "
                "candidate boundaries"
            )
        seen_ranges[(round(final_ranges[candidate_id][0], 3), round(
            final_ranges[candidate_id][1], 3
        ))] = candidate_id

    corrected_clips: list[RefinedClip] = []
    for refined in layer.refined_clips:
        candidate_id = refined.candidate_id
        start, end = final_ranges[candidate_id]
        original_start, original_end = original_ranges[candidate_id]
        candidate_corrections = [
            correction
            for correction in corrections
            if correction.startswith(f"{candidate_id}:")
        ]
        if candidate_corrections:
            start_delta = start - original_start
            end_delta = end - original_end
            adjustment = refined.adjustment.model_copy(
                update={
                    "start_delta": round(start_delta, 4),
                    "end_delta": round(end_delta, 4),
                    "direction": _direction_label(start_delta, end_delta),
                    "reason": (
                        f"{refined.adjustment.reason} "
                        "[production policy correction]"
                    ).strip(),
                }
            )
            metadata = dict(refined.metadata)
            metadata["production_policy_corrections"] = candidate_corrections
            evidence = refined.evidence.model_copy(
                update={
                    "decision_trace": (
                        refined.evidence.decision_trace
                        + "\nProduction policy corrections:\n"
                        + "\n".join(f"- {item}" for item in candidate_corrections)
                    ).strip(),
                    "constraint_checks": list(
                        refined.evidence.constraint_checks
                    )
                    + candidate_corrections,
                }
            )
            refined = refined.model_copy(
                update={
                    "refined_start": round(start, 4),
                    "refined_end": round(end, 4),
                    "adjustment": adjustment,
                    "evidence": evidence,
                    "metadata": metadata,
                }
            )
        corrected_clips.append(refined)

    if not corrections:
        return layer, []

    profile = layer.profile.model_copy(
        update={
            "total_refined": len(corrected_clips),
            "total_adjusted": sum(
                1
                for clip in corrected_clips
                if abs(clip.adjustment.start_delta) > 0.01
                or abs(clip.adjustment.end_delta) > 0.01
            ),
            "total_unchanged": sum(
                1
                for clip in corrected_clips
                if abs(clip.adjustment.start_delta) <= 0.01
                and abs(clip.adjustment.end_delta) <= 0.01
            ),
            "has_refinement": True,
        }
    )
    return (
        layer.model_copy(
            update={"refined_clips": corrected_clips, "profile": profile}
        ),
        corrections,
    )


def _validate_production_clips(
    clips: list[ProductionClip],
    policy: ProductionSelectionPolicy,
) -> None:
    if not clips:
        raise V2SelectionError(
            "no_production_clips",
            "The V2 chain produced no production clips.",
            stage="mapping",
        )
    if len(clips) > policy.effective_clip_count:
        raise V2SelectionError(
            "production_count_exceeded",
            f"Produced {len(clips)} clips for an effective request of "
            f"{policy.effective_clip_count}.",
            stage="mapping",
        )

    seen_ids: set[str] = set()
    seen_ranges: set[tuple[float, float]] = set()
    for clip in clips:
        if clip.clip_id in seen_ids:
            raise V2SelectionError(
                "production_clip_id_duplicate",
                f"Duplicate production clip_id {clip.clip_id!r}.",
                stage="mapping",
            )
        seen_ids.add(clip.clip_id)
        duration = clip.end_time - clip.start_time
        if not _duration_within_policy(duration, policy):
            raise V2SelectionError(
                "production_duration_violation",
                f"Production clip {clip.clip_id!r} duration {duration:.3f}s "
                "violates the product duration policy.",
                stage="mapping",
            )
        key = (round(clip.start_time, 3), round(clip.end_time, 3))
        if key in seen_ranges:
            raise V2SelectionError(
                "production_range_duplicate",
                f"Duplicate production time range {key}.",
                stage="mapping",
            )
        seen_ranges.add(key)


# ── Persistence and production mapping ────────────────────────────────────


def _persist_decision_layers(
    service: VideoIntelligenceGraphService,
    video_id: str,
    result: V2SelectionResult,
) -> None:
    layer_specs = (
        (
            GraphLayerType.CANDIDATE_GENERATION,
            result.generation,
            service.save_candidate_generation,
        ),
        (
            GraphLayerType.CANDIDATE_EVALUATION,
            result.evaluation,
            service.save_candidate_evaluation,
        ),
        (
            GraphLayerType.CANDIDATE_RANKING,
            result.ranking,
            service.save_candidate_ranking,
        ),
        (
            GraphLayerType.PORTFOLIO_SELECTION,
            result.portfolio,
            service.save_portfolio_selection,
        ),
        (
            GraphLayerType.BOUNDARY_REFINEMENT,
            result.refinement,
            service.save_boundary_refinement,
        ),
    )
    for layer_type, layer, save in layer_specs:
        if layer is None:
            raise V2PersistenceError(
                "decision_layer_missing",
                f"Cannot persist missing {layer_type.value} layer.",
                stage="persistence",
                details={"layer": layer_type.value},
            )
        try:
            save(video_id, layer)
        except Exception as exc:
            raise V2PersistenceError(
                "decision_layer_persistence_failed",
                f"Failed to persist {layer_type.value}: {exc}",
                stage="persistence",
                details={"layer": layer_type.value},
            ) from exc
        result.persisted_layers.append(layer_type.value)
        result.layer_refs[layer_type.value] = _layer_reference(
            service, video_id, layer_type, layer
        )


def _layer_reference(
    service: VideoIntelligenceGraphService,
    video_id: str,
    layer_type: GraphLayerType,
    layer: Any,
) -> LayerReference:
    record = service.get_layer_record(video_id, layer_type)
    return LayerReference(
        layer_name=layer_type.value,
        schema_version=int(getattr(layer, "schema_version", 1)),
        generated_at=getattr(layer, "generated_at", None),
        updated_at=getattr(record, "updated_at", None) if record else None,
    )


def _map_to_production_clips(
    brain: VideoBrain,
    cg_layer: CandidateGenerationLayer,
    ce_layer: CandidateEvaluationLayer,
    cr_layer: CandidateRankingLayer,
    ps_layer: PortfolioSelectionLayer,
    br_layer: BoundaryRefinementLayer,
    policy: ProductionSelectionPolicy,
) -> list[ProductionClip]:
    candidate_by_id = {c.candidate_id: c for c in cg_layer.candidates}
    evaluation_by_id = dict(ce_layer.evaluations)
    ranked_by_id = {r.candidate_id: r for r in cr_layer.ranked_candidates}
    selected_by_id = {
        s.candidate_id: s for s in ps_layer.selected_candidates
    }
    refined_by_id = {r.candidate_id: r for r in br_layer.refined_clips}

    ordered = sorted(
        ps_layer.selected_candidates,
        key=lambda item: item.selection_order or 10**9,
    )
    clips: list[ProductionClip] = []
    for index, selected in enumerate(ordered, start=1):
        candidate_id = selected.candidate_id
        candidate = candidate_by_id.get(candidate_id)
        refined = refined_by_id.get(candidate_id)
        if candidate is None or refined is None:
            raise V2SelectionError(
                "production_mapping_missing_decision",
                f"Cannot map candidate {candidate_id!r} without generation "
                "and refinement decisions.",
                stage="mapping",
            )
        if refined.refined_end <= refined.refined_start:
            raise V2SelectionError(
                "production_mapping_invalid_range",
                f"Refined range for {candidate_id!r} is invalid.",
                stage="mapping",
            )

        ranked = ranked_by_id.get(candidate_id)
        evaluation = evaluation_by_id.get(candidate_id)
        score = (
            ranked.composite_score
            if ranked is not None
            else selected.composite_score
        )
        reasons = _production_reasons(
            selected, ranked, refined, evaluation
        )
        segment_indices = _segment_indices_for(
            brain, candidate, refined.refined_start, refined.refined_end
        )
        excerpt = _transcript_excerpt(
            brain.transcript, refined.refined_start, refined.refined_end
        )
        clips.append(
            ProductionClip(
                clip_id=candidate_id,
                video_id=brain.video_id,
                start_time=round(refined.refined_start, 4),
                end_time=round(refined.refined_end, 4),
                transcript_excerpt=excerpt,
                engagement_score=round(max(0.0, min(1.0, score)), 6),
                reasons=reasons,
                rank=index,
                segment_indices=segment_indices,
                # V2 numeric evidence lives in the decision layers and trace.
                # Do not overload legacy fields with unrelated semantics.
                ranking_metadata=RankingMetadata(),
            )
        )
    return clips


def _production_reasons(
    selected: SelectedCandidate,
    ranked: Any,
    refined: RefinedClip,
    evaluation: Any,
) -> list[str]:
    reasons: list[str] = []
    if ranked is not None:
        reasons.append(
            f"V2 rank {ranked.rank} (score {ranked.composite_score:.3f}, "
            f"policy {ranked.policy_used or 'unknown'})."
        )
    if selected.selection_reason:
        reasons.append(_shorten(selected.selection_reason, 300))
    if refined.adjustment.reason:
        reasons.append(
            "V2 boundary refinement: "
            + _shorten(refined.adjustment.reason, 260)
        )
    if evaluation is not None:
        reasons.append(
            "V2 evaluation confidence "
            f"{evaluation.overall_confidence:.3f}."
        )
    corrections = refined.metadata.get("production_policy_corrections", [])
    if corrections:
        reasons.append(
            "Production policy correction: "
            + _shorten("; ".join(corrections), 300)
        )
    return reasons


def _segment_indices_for(
    brain: VideoBrain,
    candidate: V2CandidateClip,
    start: float,
    end: float,
) -> list[int]:
    segment_layer = brain.segments
    if segment_layer is None:
        return []
    index_by_id = {
        segment.segment_id: segment.segment_index
        for segment in segment_layer.segments
    }
    indices = {
        index_by_id[segment_id]
        for segment_id in candidate.referenced_segment_ids
        if segment_id in index_by_id
    }
    if indices:
        return sorted(indices)
    for segment in segment_layer.segments:
        time_range = getattr(segment, "time_range", None)
        if time_range is None:
            continue
        if time_range.end > start and time_range.start < end:
            indices.add(segment.segment_index)
    return sorted(indices)


def _transcript_excerpt(
    transcript: Any,
    start: float,
    end: float,
    *,
    max_chars: int = 280,
) -> str:
    if transcript is None:
        return ""
    parts: list[str] = []
    for segment in getattr(transcript, "segments", []):
        if getattr(segment, "end", 0.0) <= start:
            continue
        if getattr(segment, "start", 0.0) >= end:
            continue
        words = [
            word.word
            for word in getattr(segment, "words", [])
            if getattr(word, "end", 0.0) > start
            and getattr(word, "start", 0.0) < end
        ]
        if words:
            parts.extend(words)
        else:
            text = str(getattr(segment, "text", "")).strip()
            if text:
                parts.append(text)
    return _shorten(" ".join(parts).strip(), max_chars)


def _shorten(value: str, limit: int) -> str:
    value = " ".join(str(value).split())
    if len(value) <= limit:
        return value
    return value[: limit - 3].rstrip() + "..."


# ── Decision trace ────────────────────────────────────────────────────────


def build_decision_trace_layer(
    result: V2SelectionResult,
    clip_records: list[Any],
    service: VideoIntelligenceGraphService,
) -> DecisionTraceLayer:
    """Build the trace after production records exist.

    Missing records are recorded as warnings. No production record, range, or
    output path is fabricated.
    """
    if not result.success:
        raise V2PersistenceError(
            "trace_for_failed_selection",
            "Cannot build a success trace for a failed V2 selection.",
            stage="trace",
        )

    records_by_id = {
        str(getattr(record, "clip_id", "")): record for record in clip_records
    }
    selected_by_id = {
        selected.candidate_id: selected
        for selected in (
            result.portfolio.selected_candidates if result.portfolio else []
        )
    }
    refined_by_id = {
        refined.candidate_id: refined
        for refined in (
            result.refinement.refined_clips if result.refinement else []
        )
    }

    traces: list[CandidateDecisionTrace] = []
    layer_warnings: list[str] = list(result.warnings)
    for clip in result.clips:
        candidate_id = clip.clip_id
        selected = selected_by_id.get(candidate_id)
        refined = refined_by_id.get(candidate_id)
        record = records_by_id.get(candidate_id)
        warnings: list[str] = []
        if record is None:
            warnings.append(
                "Production clip record is missing; trace cannot link a "
                "persisted clip."
            )
        if selected is None:
            warnings.append("Portfolio selection evidence is missing.")
        if refined is None:
            warnings.append("Boundary refinement evidence is missing.")

        speech_boundary: dict[str, Any] = {}
        if refined is not None:
            speech_boundary = dict(
                refined.metadata.get("speech_boundary", {}) or {}
            )
            for warning in speech_boundary.get("warnings", []) or []:
                text = str(warning).strip()
                if text and text not in warnings:
                    warnings.append(text)

        traces.append(
            CandidateDecisionTrace(
                candidate_id=candidate_id,
                layer_refs=dict(result.layer_refs),
                selection=(
                    SelectionTrace(
                        selection_order=selected.selection_order,
                        rank=selected.rank,
                        composite_score=selected.composite_score,
                        selection_reason=selected.selection_reason,
                        selection_confidence=selected.selection_confidence,
                        constraint_checks=list(
                            selected.evidence.constraint_checks
                        ),
                    )
                    if selected is not None
                    else None
                ),
                refinement=(
                    RefinementTrace(
                        original_start=refined.original_start,
                        original_end=refined.original_end,
                        refined_start=refined.refined_start,
                        refined_end=refined.refined_end,
                        adjustment_direction=refined.adjustment.direction,
                        adjustment_reason=refined.adjustment.reason,
                        confidence=refined.adjustment.confidence,
                        policy_corrections=list(
                            refined.metadata.get(
                                "production_policy_corrections", []
                            )
                        ),
                        speech_boundary=speech_boundary,
                    )
                    if refined is not None
                    else None
                ),
                production=(
                    ProductionClipTrace(
                        clip_id=record.clip_id,
                        rank=int(getattr(record, "rank", 0) or 0),
                        start_time=float(getattr(record, "start_time", 0.0)),
                        end_time=float(getattr(record, "end_time", 0.0)),
                        duration_seconds=float(
                            getattr(record, "duration_seconds", 0.0)
                            or (
                                float(getattr(record, "end_time", 0.0))
                                - float(getattr(record, "start_time", 0.0))
                            )
                        ),
                    )
                    if record is not None
                    else None
                ),
                warnings=warnings,
            )
        )

    extra_records = sorted(set(records_by_id) - set(result.selected_ids))
    for clip_id in extra_records:
        layer_warnings.append(
            f"Production clip {clip_id!r} has no V2 decision trace."
        )

    return DecisionTraceLayer(
        video_id=result.video_id,
        selection_source="v2",
        policy=result.policy.to_dict(),
        traces=traces,
        warnings=layer_warnings,
    )


def persist_decision_trace(
    video_id: str,
    result: V2SelectionResult,
    clip_records: list[Any],
    service: VideoIntelligenceGraphService,
) -> DecisionTraceLayer:
    """Persist the trace after the production clip records are committed."""
    trace = build_decision_trace_layer(result, clip_records, service)
    try:
        service.save_decision_trace(video_id, trace)
    except Exception as exc:
        raise V2PersistenceError(
            "decision_trace_persistence_failed",
            f"Failed to persist decision_trace: {exc}",
            stage="persistence",
            details={"layer": GraphLayerType.DECISION_TRACE.value},
        ) from exc
    result.persisted_layers.append(GraphLayerType.DECISION_TRACE.value)
    return trace


# ── Small utilities ───────────────────────────────────────────────────────


def _resolve_source_duration(
    brain: VideoBrain,
    policy: ProductionSelectionPolicy,
) -> Optional[float]:
    if policy.source_duration is not None and policy.source_duration > 0:
        return float(policy.source_duration)
    metadata = brain.metadata
    duration = getattr(metadata, "duration_seconds", None) if metadata else None
    if duration is not None and float(duration) > 0:
        return float(duration)
    return None


def _duration_within_policy(
    duration: float,
    policy: ProductionSelectionPolicy,
) -> bool:
    return (
        duration + _EPSILON >= policy.min_clip_duration
        and duration - _EPSILON <= policy.max_clip_duration
    )


def _overlap_ratio(
    start_a: float,
    end_a: float,
    start_b: float,
    end_b: float,
    *,
    denominator: float,
) -> float:
    overlap_start = max(start_a, start_b)
    overlap_end = min(end_a, end_b)
    if overlap_end <= overlap_start:
        return 0.0
    return (overlap_end - overlap_start) / max(denominator, _EPSILON)


def _same_range(
    first: tuple[float, float],
    second: tuple[float, float],
) -> bool:
    return (
        abs(first[0] - second[0]) <= 1e-4
        and abs(first[1] - second[1]) <= 1e-4
    )


def _direction_label(start_delta: float, end_delta: float) -> str:
    start_changed = abs(start_delta) > 0.01
    end_changed = abs(end_delta) > 0.01
    if not start_changed and not end_changed:
        return "none"
    if start_delta < 0 and not end_changed:
        return "extend_start"
    if start_delta > 0 and not end_changed:
        return "contract_start"
    if end_delta > 0 and not start_changed:
        return "extend_end"
    if end_delta < 0 and not start_changed:
        return "contract_end"
    if start_delta < 0 and end_delta > 0:
        return "extend_both"
    if start_delta > 0 and end_delta < 0:
        return "contract_both"
    return "mixed"


def _coerce_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _coerce_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)
