"""
services/candidate_ranking/tests/test_engine.py

Unit tests for the Candidate Ranking Engine.

Tests deterministic ranking in isolation — no external services,
no network, no ML models.
"""

from __future__ import annotations

import pytest

from services.candidate_evaluation.models import (
    CandidateEvaluation,
    CandidateEvaluationLayer,
    CandidateEvaluationProfile,
    EvaluationDimension,
    EvaluationEvidence,
)
from services.candidate_generation.models import (
    CandidateClip,
    CandidateGenerationLayer,
    GenerationProfile,
)
from services.content_type_router.models import (
    ContentClassification,
    ContentProcessingProfile,
    ContentRoutingResult,
    ContentType,
)
from services.video_intelligence_graph.models import (
    GraphMetadata,
    VideoBrain,
)

from services.candidate_ranking.engine import CandidateRankingEngine
from services.candidate_ranking.models import (
    CandidateRankingLayer,
    RankingConfig,
)
from services.candidate_ranking.policies import (
    POLICY_REGISTRY,
    list_available_policies,
    select_policy,
)


# ── Test helpers ──────────────────────────────────────────────────────────

def _make_eval_dim(
    dimension_name: str = "narrative_importance",
    score: float = 0.7,
    confidence: float = 0.8,
) -> EvaluationDimension:
    return EvaluationDimension(
        dimension_name=dimension_name,
        score=score,
        confidence=confidence,
    )


def _make_evaluation(
    candidate_id: str = "c1",
    video_id: str = "v1",
    dim_scores: dict[str, float] | None = None,
) -> CandidateEvaluation:
    """Create a CandidateEvaluation with specified dimension scores."""
    dimensions = {}
    if dim_scores:
        for dim_name, score in dim_scores.items():
            dimensions[dim_name] = _make_eval_dim(
                dimension_name=dim_name,
                score=score,
                confidence=0.8,
            )
    else:
        dimensions = {
            "narrative_importance": _make_eval_dim("narrative_importance", 0.7, 0.8),
            "story_coherence": _make_eval_dim("story_coherence", 0.6, 0.7),
            "topic_relevance": _make_eval_dim("topic_relevance", 0.8, 0.9),
            "speaker_engagement": _make_eval_dim("speaker_engagement", 0.5, 0.6),
            "emotional_depth": _make_eval_dim("emotional_depth", 0.4, 0.5),
            "emotional_arc": _make_eval_dim("emotional_arc", 0.3, 0.4),
            "visual_interest": _make_eval_dim("visual_interest", 0.6, 0.7),
            "content_density": _make_eval_dim("content_density", 0.7, 0.8),
            "boundary_quality": _make_eval_dim("boundary_quality", 0.8, 0.9),
            "self_containment": _make_eval_dim("self_containment", 0.5, 0.6),
        }
    return CandidateEvaluation(
        candidate_id=candidate_id,
        video_id=video_id,
        dimensions=dimensions,
        overall_confidence=0.75,
        assessment_summary=f"Evaluation for {candidate_id}",
    )


def _make_ce_layer(
    evaluations: dict[str, CandidateEvaluation] | None = None,
    video_id: str = "v1",
) -> CandidateEvaluationLayer:
    evals = evaluations or {}
    return CandidateEvaluationLayer(
        video_id=video_id,
        evaluations=evals,
        total_evaluations=len(evals),
        profile=CandidateEvaluationProfile(video_id=video_id),
    )


def _make_brain(
    video_id: str = "v1",
    content_type: ContentType = ContentType.EDUCATIONAL,
    routing: ContentRoutingResult | None = None,
) -> VideoBrain:
    if routing is None:
        profile = ContentProcessingProfile()
        routing = ContentRoutingResult(
            video_id=video_id,
            classification=ContentClassification(primary_type=content_type),
            processing_profile=profile,
        )
    metadata = GraphMetadata(video_id=video_id, duration_seconds=100.0)
    return VideoBrain(
        video_id=video_id,
        metadata=metadata,
        routing=routing,
    )


def _make_cg_layer(
    candidate_ids: list[str] | None = None,
    video_id: str = "v1",
) -> CandidateGenerationLayer:
    ids = candidate_ids or []
    candidates = [
        CandidateClip(
            candidate_id=cid,
            video_id=video_id,
            start_time=i * 10.0,
            end_time=(i + 1) * 10.0,
        )
        for i, cid in enumerate(ids)
    ]
    return CandidateGenerationLayer(
        video_id=video_id,
        candidates=candidates,
        total_candidates=len(candidates),
        profile=GenerationProfile(video_id=video_id),
    )


# ═════════════════════════════════════════════════════════════════════
# Policy Tests
# ═════════════════════════════════════════════════════════════════════

class TestPolicySelection:

    def test_select_by_content_type_educational(self):
        policy = select_policy("educational")
        assert policy is not None
        assert policy.policy_name == "tutorial"

    def test_select_by_content_type_lecture(self):
        policy = select_policy("lecture")
        assert policy is not None
        assert policy.policy_name == "tutorial"
        assert policy.dimension_weights["content_density"].weight >= 0.7

    def test_select_unknown_content_type_falls_back_to_default(self):
        policy = select_policy("unknown_type_xyz")
        assert policy.policy_name == "default"

    def test_select_none_content_type(self):
        policy = select_policy(None)
        assert policy.policy_name == "default"

    def test_all_policies_have_unique_names(self):
        policies = list_available_policies()
        names = [p["name"] for p in policies]
        assert len(names) == len(set(names))

    def test_all_policy_weights_sum_positive(self):
        for name, policy in POLICY_REGISTRY.items():
            total = sum(w.weight for w in policy.dimension_weights.values())
            assert total > 0, f"Policy {name} has zero total weight"


# ═════════════════════════════════════════════════════════════════════
# Graceful Degradation Tests
# ═════════════════════════════════════════════════════════════════════

class TestGracefulDegradation:

    def test_no_brain_layers(self):
        """Ranking with no brain should produce empty results gracefully."""
        brain = VideoBrain(video_id="v1")
        engine = CandidateRankingEngine()
        layer = engine.rank(brain)
        assert layer.total_ranked == 0
        assert layer.profile.has_ranking is False
        assert layer.elapsed_seconds is not None

    def test_no_evaluations(self):
        """No evaluations to rank produces empty results."""
        brain = _make_brain()
        ce = _make_ce_layer({})
        engine = CandidateRankingEngine()
        layer = engine.rank(brain, ce_layer=ce)
        assert layer.total_ranked == 0
        assert layer.profile.has_ranking is False

    def test_empty_ce_layer(self):
        """Empty evaluation layer produces empty ranking."""
        brain = _make_brain()
        ce = CandidateEvaluationLayer(video_id="v1")
        engine = CandidateRankingEngine()
        layer = engine.rank(brain, ce_layer=ce)
        assert layer.total_ranked == 0

    def test_no_routing_layer(self):
        """Missing routing should fall back to default policy."""
        brain = VideoBrain(video_id="v1", metadata=GraphMetadata(video_id="v1"))
        evals = {"c1": _make_evaluation("c1", "v1")}
        ce = _make_ce_layer(evals)
        engine = CandidateRankingEngine()
        layer = engine.rank(brain, ce_layer=ce)
        assert layer.total_ranked == 1
        assert layer.policy_applied == "default"

    def test_everything_missing(self):
        """Both brain and evaluations missing produces empty ranking."""
        engine = CandidateRankingEngine()
        layer = engine.rank(VideoBrain(video_id="v1"))
        assert layer.total_ranked == 0
        assert layer.video_id == "v1"

    def test_missing_dimensions_in_evaluation(self):
        """Evaluations with fewer dimensions should still rank."""
        evals = {
            "c1": _make_evaluation(
                "c1", "v1",
                dim_scores={"narrative_importance": 0.9, "speaker_engagement": 0.5},
            ),
        }
        brain = _make_brain()
        ce = _make_ce_layer(evals)
        engine = CandidateRankingEngine()
        layer = engine.rank(brain, ce_layer=ce)
        assert layer.total_ranked == 1
        rc = layer.ranked_candidates[0]
        assert rc.composite_score > 0
        assert "narrative_importance" in rc.dimension_contributions


# ═════════════════════════════════════════════════════════════════════
# Engine Integration Tests
# ═════════════════════════════════════════════════════════════════════

class TestCandidateRankingEngine:

    def test_empty_ranking(self):
        engine = CandidateRankingEngine()
        brain = VideoBrain(video_id="v1")
        layer = engine.rank(brain)
        assert isinstance(layer, CandidateRankingLayer)
        assert layer.total_ranked == 0
        assert layer.video_id == "v1"

    def test_single_candidate(self):
        brain = _make_brain()
        evals = {"c1": _make_evaluation("c1", "v1")}
        ce = _make_ce_layer(evals)
        engine = CandidateRankingEngine()
        layer = engine.rank(brain, ce_layer=ce)
        assert layer.total_ranked == 1
        assert layer.ranked_candidates[0].rank == 1

    def test_multiple_candidates(self):
        brain = _make_brain()
        evals = {
            f"c{i}": _make_evaluation(f"c{i}", "v1")
            for i in range(5)
        }
        ce = _make_ce_layer(evals)
        engine = CandidateRankingEngine()
        layer = engine.rank(brain, ce_layer=ce)
        assert layer.total_ranked == 5
        assert len(layer.ranked_candidates) == 5

    def test_candidates_ranked_in_order(self):
        """Candidates should be ranked by composite score descending."""
        brain = _make_brain()
        evals = {
            "high": _make_evaluation(
                "high", "v1",
                dim_scores={"narrative_importance": 0.9, "speaker_engagement": 0.8},
            ),
            "mid": _make_evaluation(
                "mid", "v1",
                dim_scores={"narrative_importance": 0.6, "speaker_engagement": 0.5},
            ),
            "low": _make_evaluation(
                "low", "v1",
                dim_scores={"narrative_importance": 0.2, "speaker_engagement": 0.1},
            ),
        }
        ce = _make_ce_layer(evals)
        engine = CandidateRankingEngine()
        layer = engine.rank(brain, ce_layer=ce)
        assert layer.ranked_candidates[0].candidate_id == "high"
        assert layer.ranked_candidates[1].candidate_id == "mid"
        assert layer.ranked_candidates[2].candidate_id == "low"

    def test_rank_assignment(self):
        """Rank numbers should be 1-based and sequential."""
        brain = _make_brain()
        evals = {f"c{i}": _make_evaluation(f"c{i}", "v1") for i in range(3)}
        ce = _make_ce_layer(evals)
        engine = CandidateRankingEngine()
        layer = engine.rank(brain, ce_layer=ce)
        ranks = [rc.rank for rc in layer.ranked_candidates]
        assert ranks == [1, 2, 3]

    def test_policy_applied(self):
        brain = _make_brain(content_type=ContentType.PODCAST)
        evals = {"c1": _make_evaluation("c1", "v1")}
        ce = _make_ce_layer(evals)
        engine = CandidateRankingEngine()
        layer = engine.rank(brain, ce_layer=ce)
        assert layer.policy_applied == "podcast"

    def test_engine_version_constant(self):
        engine = CandidateRankingEngine()
        layer = engine.rank(VideoBrain(video_id="v1"))
        assert layer.engine_version == "1.0"

    def test_generated_at_set(self):
        engine = CandidateRankingEngine()
        layer = engine.rank(VideoBrain(video_id="v1"))
        assert layer.generated_at is not None

    def test_elapsed_seconds_set(self):
        engine = CandidateRankingEngine()
        layer = engine.rank(VideoBrain(video_id="v1"))
        assert layer.elapsed_seconds is not None
        assert layer.elapsed_seconds >= 0.0

    def test_no_selection_fields(self):
        """Verify no portfolio selection fields leak into ranking."""
        brain = _make_brain()
        evals = {"c1": _make_evaluation("c1", "v1")}
        ce = _make_ce_layer(evals)
        engine = CandidateRankingEngine()
        layer = engine.rank(brain, ce_layer=ce)
        assert not hasattr(layer, "selected_clips")
        assert not hasattr(layer, "clip_selection")
        assert not hasattr(layer, "duplicate_groups")


class TestProfileGeneration:

    def test_profile_has_ranking(self):
        brain = _make_brain()
        evals = {"c1": _make_evaluation("c1", "v1")}
        ce = _make_ce_layer(evals)
        engine = CandidateRankingEngine()
        layer = engine.rank(brain, ce_layer=ce)
        assert layer.profile.has_ranking is True
        assert layer.profile.total_ranked == 1

    def test_profile_statistics(self):
        brain = _make_brain()
        evals = {f"c{i}": _make_evaluation(f"c{i}", "v1") for i in range(5)}
        ce = _make_ce_layer(evals)
        engine = CandidateRankingEngine()
        layer = engine.rank(brain, ce_layer=ce)
        assert layer.profile.total_ranked == 5
        assert layer.profile.total_candidates == 5
        assert layer.profile.ranking_coverage_ratio == 1.0
        assert layer.profile.top_candidate_id is not None
        assert layer.profile.top_composite_score > 0
        assert layer.profile.average_composite_score > 0
        assert layer.profile.score_std >= 0

    def test_profile_has_policy_name(self):
        brain = _make_brain(content_type=ContentType.PODCAST)
        evals = {"c1": _make_evaluation("c1", "v1")}
        ce = _make_ce_layer(evals)
        engine = CandidateRankingEngine()
        layer = engine.rank(brain, ce_layer=ce)
        assert layer.profile.policy_name == "podcast"

    def test_empty_profile(self):
        engine = CandidateRankingEngine()
        layer = engine.rank(VideoBrain(video_id="v1"))
        assert layer.profile.has_ranking is False
        assert layer.profile.total_ranked == 0


# ═════════════════════════════════════════════════════════════════════
# Composite Score Tests
# ═════════════════════════════════════════════════════════════════════

class TestCompositeScore:

    def test_high_scores_high_composite(self):
        """High dimension scores should produce high composite."""
        brain = _make_brain()
        evals = {
            "c1": _make_evaluation(
                "c1", "v1",
                dim_scores={
                    "narrative_importance": 0.9,
                    "speaker_engagement": 0.9,
                    "topic_relevance": 0.9,
                },
            ),
        }
        ce = _make_ce_layer(evals)
        engine = CandidateRankingEngine()
        layer = engine.rank(brain, ce_layer=ce)
        assert layer.ranked_candidates[0].composite_score > 0.5

    def test_low_scores_low_composite(self):
        """Low dimension scores should produce low composite."""
        brain = _make_brain()
        evals = {
            "c1": _make_evaluation(
                "c1", "v1",
                dim_scores={
                    "narrative_importance": 0.1,
                    "speaker_engagement": 0.1,
                    "topic_relevance": 0.1,
                },
            ),
        }
        ce = _make_ce_layer(evals)
        engine = CandidateRankingEngine()
        layer = engine.rank(brain, ce_layer=ce)
        assert layer.ranked_candidates[0].composite_score < 0.3

    def test_confidence_reduces_contribution(self):
        """Low confidence should reduce dimension contribution."""
        brain = _make_brain()
        # Same score but different confidence
        dims_high_conf = {
            "narrative_importance": _make_eval_dim("narrative_importance", 0.8, 0.9),
            "speaker_engagement": _make_eval_dim("speaker_engagement", 0.8, 0.9),
        }
        dims_low_conf = {
            "narrative_importance": _make_eval_dim("narrative_importance", 0.8, 0.1),
            "speaker_engagement": _make_eval_dim("speaker_engagement", 0.8, 0.1),
        }
        eval_high = CandidateEvaluation(
            candidate_id="high_conf", video_id="v1",
            dimensions=dims_high_conf,
        )
        eval_low = CandidateEvaluation(
            candidate_id="low_conf", video_id="v1",
            dimensions=dims_low_conf,
        )
        ce = _make_ce_layer({"high_conf": eval_high, "low_conf": eval_low})
        engine = CandidateRankingEngine()
        layer = engine.rank(brain, ce_layer=ce)
        high_score = layer.ranked_candidates[0].composite_score
        low_score = layer.ranked_candidates[1].composite_score
        assert high_score > low_score

    def test_dimension_contributions_recorded(self):
        """Each dimension contribution should be present."""
        brain = _make_brain()
        evals = {"c1": _make_evaluation("c1", "v1")}
        ce = _make_ce_layer(evals)
        engine = CandidateRankingEngine()
        layer = engine.rank(brain, ce_layer=ce)
        rc = layer.ranked_candidates[0]
        assert len(rc.dimension_contributions) > 0
        for contrib in rc.dimension_contributions.values():
            assert contrib >= 0.0


# ═════════════════════════════════════════════════════════════════════
# Trade-off and Rejected Strength Tests
# ═════════════════════════════════════════════════════════════════════

class TestTradeOffsAndRejectedStrengths:

    def test_trade_off_detected(self):
        """High weight + low score should be a trade-off."""
        brain = _make_brain(content_type=ContentType.PODCAST)
        # Podcast policy gives speaker_engagement weight >= 0.7
        # Set speaker_engagement score very low
        evals = {
            "c1": _make_evaluation(
                "c1", "v1",
                dim_scores={
                    "speaker_engagement": 0.2,
                    "narrative_importance": 0.8,
                },
            ),
        }
        ce = _make_ce_layer(evals)
        engine = CandidateRankingEngine()
        layer = engine.rank(brain, ce_layer=ce)
        rc = layer.ranked_candidates[0]
        trade_off_texts = " ".join(rc.trade_offs).lower()
        assert "speaker_engagement" in trade_off_texts

    def test_rejected_strength_detected(self):
        """High score + low weight should be a rejected strength."""
        brain = _make_brain(content_type=ContentType.PODCAST)
        # Podcast policy: visual_interest weight is 0.2 (low)
        # Set visual_interest score very high
        evals = {
            "c1": _make_evaluation(
                "c1", "v1",
                dim_scores={
                    "visual_interest": 0.9,
                    "speaker_engagement": 0.6,
                },
            ),
        }
        ce = _make_ce_layer(evals)
        engine = CandidateRankingEngine()
        layer = engine.rank(brain, ce_layer=ce)
        rc = layer.ranked_candidates[0]
        rejected_texts = " ".join(rc.rejected_strengths).lower()
        assert "visual_interest" in rejected_texts

    def test_trade_offs_and_rejected_strengths_persist(self):
        """Both lists should be preserved through serialization."""
        brain = _make_brain(content_type=ContentType.PODCAST)
        evals = {
            "c1": _make_evaluation(
                "c1", "v1",
                dim_scores={
                    "speaker_engagement": 0.2,
                    "content_density": 0.9,
                },
            ),
        }
        ce = _make_ce_layer(evals)
        engine = CandidateRankingEngine()
        layer = engine.rank(brain, ce_layer=ce)
        rc = layer.ranked_candidates[0]
        raw = rc.model_dump(mode="json")
        from services.candidate_ranking.models import RankedCandidate
        loaded = RankedCandidate.model_validate(raw)
        assert len(loaded.trade_offs) > 0 or len(loaded.rejected_strengths) > 0


# ═════════════════════════════════════════════════════════════════════
# Content Type Routing Tests
# ═════════════════════════════════════════════════════════════════════

class TestContentTypeRouting:

    def test_podcast_routing(self):
        brain = _make_brain(content_type=ContentType.PODCAST)
        evals = {"c1": _make_evaluation("c1", "v1")}
        ce = _make_ce_layer(evals)
        engine = CandidateRankingEngine()
        layer = engine.rank(brain, ce_layer=ce)
        assert layer.policy_applied == "podcast"

    def test_tutorial_routing(self):
        brain = _make_brain(content_type=ContentType.TUTORIAL)
        evals = {"c1": _make_evaluation("c1", "v1")}
        ce = _make_ce_layer(evals)
        engine = CandidateRankingEngine()
        layer = engine.rank(brain, ce_layer=ce)
        assert layer.policy_applied == "tutorial"

    def test_interview_routing(self):
        routing = ContentRoutingResult(
            video_id="v1",
            classification=ContentClassification(primary_type=ContentType.INTERVIEW),
            processing_profile=ContentProcessingProfile(),
        )
        brain = _make_brain(routing=routing)
        evals = {"c1": _make_evaluation("c1", "v1")}
        ce = _make_ce_layer(evals)
        engine = CandidateRankingEngine()
        layer = engine.rank(brain, ce_layer=ce)
        assert layer.policy_applied == "interview"

    def test_gaming_routing(self):
        brain = _make_brain(content_type=ContentType.GAMING)
        evals = {"c1": _make_evaluation("c1", "v1")}
        ce = _make_ce_layer(evals)
        engine = CandidateRankingEngine()
        layer = engine.rank(brain, ce_layer=ce)
        assert layer.policy_applied == "gaming"

    def test_documentary_routing(self):
        brain = _make_brain(content_type=ContentType.DOCUMENTARY)
        evals = {"c1": _make_evaluation("c1", "v1")}
        ce = _make_ce_layer(evals)
        engine = CandidateRankingEngine()
        layer = engine.rank(brain, ce_layer=ce)
        assert layer.policy_applied == "documentary"

    def test_vlog_routing(self):
        brain = _make_brain(content_type=ContentType.VLOG)
        evals = {"c1": _make_evaluation("c1", "v1")}
        ce = _make_ce_layer(evals)
        engine = CandidateRankingEngine()
        layer = engine.rank(brain, ce_layer=ce)
        assert layer.policy_applied == "vlog"

    def test_coding_routing(self):
        brain = _make_brain(content_type=ContentType.CODING)
        evals = {"c1": _make_evaluation("c1", "v1")}
        ce = _make_ce_layer(evals)
        engine = CandidateRankingEngine()
        layer = engine.rank(brain, ce_layer=ce)
        assert layer.policy_applied == "coding"


class TestConfigOverride:

    def test_policy_override(self):
        """Config.policy_name should override content-type-based selection."""
        brain = _make_brain(content_type=ContentType.PODCAST)
        config = RankingConfig(policy_name="coding")
        evals = {"c1": _make_evaluation("c1", "v1")}
        ce = _make_ce_layer(evals)
        engine = CandidateRankingEngine(config=config)
        layer = engine.rank(brain, ce_layer=ce)
        assert layer.policy_applied == "coding"

    def test_max_candidates(self):
        """Config should limit number of ranked candidates."""
        brain = _make_brain()
        config = RankingConfig(max_candidates_to_rank=3)
        evals = {f"c{i}": _make_evaluation(f"c{i}", "v1") for i in range(10)}
        ce = _make_ce_layer(evals)
        engine = CandidateRankingEngine(config=config)
        layer = engine.rank(brain, ce_layer=ce)
        assert layer.total_ranked == 3

    def test_invalid_policy_name_falls_back(self):
        """Unknown policy name in config should fall back to content type."""
        brain = _make_brain(content_type=ContentType.PODCAST)
        config = RankingConfig(policy_name="nonexistent_policy")
        evals = {"c1": _make_evaluation("c1", "v1")}
        ce = _make_ce_layer(evals)
        engine = CandidateRankingEngine(config=config)
        layer = engine.rank(brain, ce_layer=ce)
        assert layer.policy_applied == "podcast"


# ═════════════════════════════════════════════════════════════════════
# Determinism Tests
# ═════════════════════════════════════════════════════════════════════

class TestDeterminism:

    def test_repeated_ranking_identical(self):
        """Running ranking twice on same input must produce same results."""
        brain = _make_brain()
        evals = {
            "c1": _make_evaluation("c1", "v1",
                dim_scores={"narrative_importance": 0.9, "speaker_engagement": 0.3}),
            "c2": _make_evaluation("c2", "v1",
                dim_scores={"narrative_importance": 0.6, "speaker_engagement": 0.8}),
            "c3": _make_evaluation("c3", "v1",
                dim_scores={"narrative_importance": 0.4, "speaker_engagement": 0.5}),
        }
        ce = _make_ce_layer(evals)

        engine = CandidateRankingEngine()
        result1 = engine.rank(brain, ce_layer=ce)
        result2 = engine.rank(brain, ce_layer=ce)

        assert result1.total_ranked == result2.total_ranked
        for i in range(result1.total_ranked):
            assert result1.ranked_candidates[i].candidate_id == result2.ranked_candidates[i].candidate_id
            assert result1.ranked_candidates[i].composite_score == pytest.approx(
                result2.ranked_candidates[i].composite_score, rel=1e-10
            )


# ═════════════════════════════════════════════════════════════════════
# Decision Trace Tests
# ═════════════════════════════════════════════════════════════════════

class TestDecisionTrace:

    def test_decision_trace_present(self):
        """Every ranked candidate should have a decision trace."""
        brain = _make_brain()
        evals = {"c1": _make_evaluation("c1", "v1")}
        ce = _make_ce_layer(evals)
        engine = CandidateRankingEngine()
        layer = engine.rank(brain, ce_layer=ce)
        rc = layer.ranked_candidates[0]
        assert rc.decision_trace is not None
        assert "Ranking Decision" in rc.decision_trace
        assert rc.candidate_id in rc.decision_trace

    def test_decision_trace_includes_policy(self):
        brain = _make_brain(content_type=ContentType.PODCAST)
        evals = {"c1": _make_evaluation("c1", "v1")}
        ce = _make_ce_layer(evals)
        engine = CandidateRankingEngine()
        layer = engine.rank(brain, ce_layer=ce)
        rc = layer.ranked_candidates[0]
        assert "podcast" in rc.decision_trace

    def test_decision_trace_includes_dimensions(self):
        brain = _make_brain()
        evals = {"c1": _make_evaluation("c1", "v1")}
        ce = _make_ce_layer(evals)
        engine = CandidateRankingEngine()
        layer = engine.rank(brain, ce_layer=ce)
        rc = layer.ranked_candidates[0]
        assert "Dimension contributions" in rc.decision_trace

    def test_reasoning_present(self):
        brain = _make_brain()
        evals = {"c1": _make_evaluation("c1", "v1")}
        ce = _make_ce_layer(evals)
        engine = CandidateRankingEngine()
        layer = engine.rank(brain, ce_layer=ce)
        rc = layer.ranked_candidates[0]
        assert rc.reasoning is not None
        assert "Rank #" in rc.reasoning


# ═════════════════════════════════════════════════════════════════════
# Large Candidate Batch Tests
# ═════════════════════════════════════════════════════════════════════

class TestLargeCandidateBatch:

    def test_100_candidates(self):
        """Engine should handle 100 candidates efficiently."""
        brain = _make_brain()
        evals = {
            f"c{i}": _make_evaluation(f"c{i}", "v1")
            for i in range(100)
        }
        ce = _make_ce_layer(evals)
        engine = CandidateRankingEngine()
        layer = engine.rank(brain, ce_layer=ce)
        assert layer.total_ranked == 100
        assert layer.profile.total_ranked == 100
        assert layer.profile.has_ranking is True

    def test_max_limit_enforced(self):
        """Should respect max_candidates_to_rank for large batches."""
        config = RankingConfig(max_candidates_to_rank=10)
        engine = CandidateRankingEngine(config=config)
        brain = _make_brain()
        evals = {
            f"c{i}": _make_evaluation(f"c{i}", "v1")
            for i in range(50)
        }
        ce = _make_ce_layer(evals)
        layer = engine.rank(brain, ce_layer=ce)
        assert layer.total_ranked == 10


# ═════════════════════════════════════════════════════════════════════
# Edge Cases
# ═════════════════════════════════════════════════════════════════════

class TestEdgeCases:

    def test_single_dimension_evaluation(self):
        """Evaluations with only one dimension should still rank."""
        brain = _make_brain()
        evals = {
            "c1": _make_evaluation("c1", "v1",
                dim_scores={"narrative_importance": 0.8}),
        }
        ce = _make_ce_layer(evals)
        engine = CandidateRankingEngine()
        layer = engine.rank(brain, ce_layer=ce)
        assert layer.total_ranked == 1
        assert layer.ranked_candidates[0].composite_score > 0

    def test_all_zero_scores(self):
        """All-zero dimension scores should produce zero composite."""
        brain = _make_brain()
        evals = {
            "c1": _make_evaluation("c1", "v1",
                dim_scores={"narrative_importance": 0.0, "speaker_engagement": 0.0}),
        }
        ce = _make_ce_layer(evals)
        engine = CandidateRankingEngine()
        layer = engine.rank(brain, ce_layer=ce)
        assert layer.ranked_candidates[0].composite_score == 0.0

    def test_content_type_without_mapped_policy(self):
        """Content type not in routing map should use default."""
        brain = _make_brain(content_type=ContentType.NEWS)
        evals = {"c1": _make_evaluation("c1", "v1")}
        ce = _make_ce_layer(evals)
        engine = CandidateRankingEngine()
        layer = engine.rank(brain, ce_layer=ce)
        assert layer.policy_applied == "default"

    def test_duplicate_candidate_ids(self):
        """Duplicate candidate IDs in evaluations should still process."""
        brain = _make_brain()
        evals = {
            "c1": _make_evaluation("c1", "v1"),
            "c1": _make_evaluation("c1", "v1", 
                dim_scores={"narrative_importance": 0.9}),
        }
        ce = _make_ce_layer(evals)
        engine = CandidateRankingEngine()
        layer = engine.rank(brain, ce_layer=ce)
        # Only one survives (dict overwrites)
        assert layer.total_ranked == 1


# ═════════════════════════════════════════════════════════════════════
# VideoBrain Integration Tests
# ═════════════════════════════════════════════════════════════════════

class TestVideoBrainIntegration:

    def test_ranking_stored_on_brain(self):
        """CandidateRankingLayer should be storable on VideoBrain."""
        brain = _make_brain()
        evals = {"c1": _make_evaluation("c1", "v1")}
        ce = _make_ce_layer(evals)
        engine = CandidateRankingEngine()
        layer = engine.rank(brain, ce_layer=ce)

        brain.candidate_ranking = layer
        assert brain.candidate_ranking is not None
        assert brain.candidate_ranking.total_ranked == 1

    def test_populated_layers_includes_ranking(self):
        """populated_layers should include candidate_ranking when set."""
        brain = _make_brain()
        assert "candidate_ranking" not in brain.populated_layers
        brain.candidate_ranking = CandidateRankingLayer(video_id="v1")
        assert "candidate_ranking" in brain.populated_layers

    def test_assemble_with_ranking(self):
        """VideoBrain.assemble should accept candidate_ranking."""
        cr_layer = CandidateRankingLayer(video_id="v1", total_ranked=3)
        brain = VideoBrain.assemble(
            video_id="v1",
            candidate_ranking=cr_layer,
        )
        assert brain.candidate_ranking.total_ranked == 3
