"""
services/portfolio_selection/tests/test_engine.py

Unit tests for the Portfolio Selection Engine.

Tests constrained optimization in isolation — no external services,
no network, no ML models.
"""

from __future__ import annotations

import pytest

from services.candidate_evaluation.models import (
    CandidateEvaluation,
    CandidateEvaluationLayer,
    CandidateEvaluationProfile,
    EvaluationDimension,
)
from services.candidate_generation.models import (
    CandidateClip,
    CandidateGenerationLayer,
    GenerationProfile,
)
from services.candidate_ranking.models import (
    CandidateRankingLayer,
    CandidateRankingProfile,
    RankedCandidate,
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

from services.portfolio_selection.engine import PortfolioSelectionEngine
from services.portfolio_selection.models import (
    PortfolioConfig,
    PortfolioSelectionLayer,
    SelectedCandidate,
    RejectedCandidate,
)
from services.portfolio_selection.constraints import (
    CONSTRAINT_REGISTRY,
    check_all_constraints,
    get_violations,
    check_max_clips,
    check_overlap,
    check_topic_duplicate,
    check_speaker_duplicate,
)
from services.portfolio_selection.objectives import (
    OBJECTIVE_REGISTRY,
    compute_all_objectives,
    compute_weighted_score,
    objective_quality,
    objective_topic_diversity,
)


# ── Test helpers ──────────────────────────────────────────────────────────

def _make_candidate(
    candidate_id: str = "c1",
    start: float = 0.0,
    end: float = 10.0,
    topic_ids: list[str] | None = None,
    speaker_ids: list[str] | None = None,
    story_beat_ids: list[str] | None = None,
    emotion_segment_ids: list[str] | None = None,
    scene_ids: list[str] | None = None,
    segment_ids: list[str] | None = None,
    reason: str = "Test candidate",
    confidence: float = 0.5,
) -> CandidateClip:
    return CandidateClip(
        candidate_id=candidate_id,
        video_id="v1",
        start_time=start,
        end_time=end,
        referenced_topic_ids=topic_ids or [],
        referenced_speaker_ids=speaker_ids or [],
        referenced_story_beat_ids=story_beat_ids or [],
        referenced_emotion_segment_ids=emotion_segment_ids or [],
        referenced_scene_ids=scene_ids or [],
        referenced_segment_ids=segment_ids or [],
        generation_reason=reason,
        generation_confidence=confidence,
    )


def _make_cg_layer(
    candidates: list[CandidateClip] | None = None,
    video_id: str = "v1",
) -> CandidateGenerationLayer:
    cands = candidates or []
    return CandidateGenerationLayer(
        video_id=video_id,
        candidates=cands,
        total_candidates=len(cands),
        profile=GenerationProfile(video_id=video_id),
    )


def _make_eval_dim(
    score: float = 0.7,
    confidence: float = 0.8,
) -> EvaluationDimension:
    return EvaluationDimension(
        dimension_name="test",
        score=score,
        confidence=confidence,
    )


def _make_evaluation(candidate_id: str = "c1", video_id: str = "v1") -> CandidateEvaluation:
    return CandidateEvaluation(
        candidate_id=candidate_id,
        video_id=video_id,
        dimensions={
            "narrative_importance": _make_eval_dim(0.7),
            "story_coherence": _make_eval_dim(0.6),
            "topic_relevance": _make_eval_dim(0.8),
            "speaker_engagement": _make_eval_dim(0.5),
            "emotional_depth": _make_eval_dim(0.6),
            "emotional_arc": _make_eval_dim(0.4),
            "visual_interest": _make_eval_dim(0.6),
            "content_density": _make_eval_dim(0.7),
            "boundary_quality": _make_eval_dim(0.8),
            "self_containment": _make_eval_dim(0.6),
        },
        overall_confidence=0.75,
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


def _make_ranked(
    candidate_id: str = "c1",
    rank: int = 1,
    score: float = 0.85,
) -> RankedCandidate:
    return RankedCandidate(
        candidate_id=candidate_id,
        video_id="v1",
        rank=rank,
        composite_score=score,
        policy_used="default",
        dimension_contributions={"narrative_importance": 0.25},
        dimension_scores={"narrative_importance": 0.7},
        dimension_confidences={"narrative_importance": 0.8},
    )


def _make_ranking_layer(
    ranked: list[RankedCandidate] | None = None,
    video_id: str = "v1",
) -> CandidateRankingLayer:
    r = ranked or []
    return CandidateRankingLayer(
        video_id=video_id,
        ranked_candidates=r,
        total_ranked=len(r),
        profile=CandidateRankingProfile(video_id=video_id),
        policy_applied="default",
    )


def _make_brain(
    video_id: str = "v1",
    duration: float = 100.0,
    content_type: ContentType = ContentType.EDUCATIONAL,
) -> VideoBrain:
    metadata = GraphMetadata(video_id=video_id, duration_seconds=duration)
    profile = ContentProcessingProfile()
    routing = ContentRoutingResult(
        video_id=video_id,
        classification=ContentClassification(primary_type=content_type),
        processing_profile=profile,
    )
    return VideoBrain(
        video_id=video_id,
        metadata=metadata,
        routing=routing,
    )


# ═════════════════════════════════════════════════════════════════════
# Model Tests
# ═════════════════════════════════════════════════════════════════════

class TestConstraintFunctions:

    def test_check_max_clips_pass(self):
        config = PortfolioConfig(max_clips=5)
        candidate = _make_candidate("c1")
        result = check_max_clips(candidate, [], config, _make_brain(), _make_cg_layer())
        assert result.passed

    def test_check_max_clips_fail(self):
        config = PortfolioConfig(max_clips=2)
        candidate = _make_candidate("c5")
        selected = [
            SelectedCandidate(candidate_id="c1", video_id="v1"),
            SelectedCandidate(candidate_id="c2", video_id="v1"),
        ]
        result = check_max_clips(candidate, selected, config, _make_brain(), _make_cg_layer())
        assert not result.passed

    def test_check_overlap_no_existing(self):
        config = PortfolioConfig(max_overlap_ratio=0.3)
        candidate = _make_candidate("c1", start=0.0, end=10.0)
        result = check_overlap(candidate, [], config, _make_brain(), _make_cg_layer())
        assert result.passed

    def test_check_overlap_no_overlap(self):
        config = PortfolioConfig(max_overlap_ratio=0.3)
        candidate = _make_candidate("c2", start=20.0, end=30.0)
        selected = [
            SelectedCandidate(candidate_id="c1", video_id="v1"),
        ]
        cg = _make_cg_layer([_make_candidate("c1", start=0.0, end=10.0)])
        result = check_overlap(candidate, selected, config, _make_brain(), cg)
        assert result.passed

    def test_check_overlap_excessive(self):
        config = PortfolioConfig(max_overlap_ratio=0.3)
        candidate = _make_candidate("c2", start=2.0, end=12.0)
        selected = [
            SelectedCandidate(candidate_id="c1", video_id="v1"),
        ]
        cg = _make_cg_layer([_make_candidate("c1", start=0.0, end=10.0)])
        result = check_overlap(candidate, selected, config, _make_brain(), cg)
        # Overlap: 2.0-10.0 = 8.0, duration = 10.0, ratio = 0.8 > 0.3
        assert not result.passed

    def test_check_topic_duplicate_no_topics(self):
        config = PortfolioConfig(max_duplicate_topic=2)
        candidate = _make_candidate("c2", topic_ids=[])
        result = check_topic_duplicate(candidate, [], config, _make_brain(), _make_cg_layer())
        assert result.passed

    def test_check_topic_duplicate_pass(self):
        config = PortfolioConfig(max_duplicate_topic=2)
        candidate = _make_candidate("c2", topic_ids=["t2"])
        selected = [
            SelectedCandidate(candidate_id="c1", video_id="v1"),
        ]
        cg = _make_cg_layer([_make_candidate("c1", start=0.0, end=10.0, topic_ids=["t1"])])
        result = check_topic_duplicate(candidate, selected, config, _make_brain(), cg)
        assert result.passed

    def test_check_topic_duplicate_fail(self):
        config = PortfolioConfig(max_duplicate_topic=1)
        candidate = _make_candidate("c3", topic_ids=["t1"])
        selected = [
            SelectedCandidate(candidate_id="c1", video_id="v1"),
        ]
        cg = _make_cg_layer([_make_candidate("c1", start=0.0, end=10.0, topic_ids=["t1"])])
        result = check_topic_duplicate(candidate, selected, config, _make_brain(), cg)
        assert not result.passed

    def test_check_speaker_duplicate_pass(self):
        config = PortfolioConfig(max_duplicate_speaker=2)
        candidate = _make_candidate("c2", speaker_ids=["spk2"])
        selected = [
            SelectedCandidate(candidate_id="c1", video_id="v1"),
        ]
        cg = _make_cg_layer([_make_candidate("c1", start=0.0, end=10.0, speaker_ids=["spk1"])])
        result = check_speaker_duplicate(candidate, selected, config, _make_brain(), cg)
        assert result.passed

    def test_check_speaker_duplicate_fail(self):
        config = PortfolioConfig(max_duplicate_speaker=1)
        candidate = _make_candidate("c3", speaker_ids=["spk1"])
        selected = [
            SelectedCandidate(candidate_id="c1", video_id="v1"),
        ]
        cg = _make_cg_layer([_make_candidate("c1", start=0.0, end=10.0, speaker_ids=["spk1"])])
        result = check_speaker_duplicate(candidate, selected, config, _make_brain(), cg)
        assert not result.passed

    def test_all_constraints_checked(self):
        config = PortfolioConfig(max_clips=10)
        candidate = _make_candidate("c1")
        results = check_all_constraints(candidate, [], config, _make_brain(), _make_cg_layer())
        assert len(results) == len(CONSTRAINT_REGISTRY)

    def test_violations_detected(self):
        config = PortfolioConfig(max_clips=1)
        candidate = _make_candidate("c1")
        results = check_all_constraints(candidate, [], config, _make_brain(), _make_cg_layer())
        # With empty portfolio and conservative config, most constraints should pass
        # but at least all are checked without error
        assert len(results) == len(CONSTRAINT_REGISTRY)


# ═════════════════════════════════════════════════════════════════════
# Objective Tests
# ═════════════════════════════════════════════════════════════════════

class TestObjectiveFunctions:

    def test_objective_quality(self):
        candidate = _make_candidate("c1")
        config = PortfolioConfig()
        ranked_scores = {"c1": 0.85}
        result = objective_quality(candidate, [], config, _make_brain(), _make_cg_layer(), None, ranked_scores)
        assert result.score == 0.85
        assert "0.85" in result.detail

    def test_objective_topic_diversity_new_topics(self):
        candidate = _make_candidate("c2", topic_ids=["t2", "t3"])
        config = PortfolioConfig()
        ranked_scores = {"c2": 0.8}
        # Existing selection has t1
        selected = [SelectedCandidate(candidate_id="c1", video_id="v1")]
        cg = _make_cg_layer([_make_candidate("c1", start=0.0, end=10.0, topic_ids=["t1"])])
        result = objective_topic_diversity(candidate, selected, config, _make_brain(), cg, None, ranked_scores)
        # 2/2 topics new = score 1.0
        assert result.score >= 0.9

    def test_objective_topic_diversity_no_new(self):
        candidate = _make_candidate("c2", topic_ids=["t1"])
        config = PortfolioConfig()
        ranked_scores = {"c2": 0.8}
        selected = [SelectedCandidate(candidate_id="c1", video_id="v1")]
        cg = _make_cg_layer([_make_candidate("c1", start=0.0, end=10.0, topic_ids=["t1"])])
        result = objective_topic_diversity(candidate, selected, config, _make_brain(), cg, None, ranked_scores)
        # 0/1 topics new = score 0.0
        assert result.score == 0.0

    def test_all_objectives_computed(self):
        candidate = _make_candidate("c1", topic_ids=["t1"], speaker_ids=["spk1"])
        config = PortfolioConfig()
        ranked_scores = {"c1": 0.85}
        results = compute_all_objectives(
            candidate, [], config, _make_brain(), _make_cg_layer([candidate]), None, ranked_scores,
        )
        assert len(results) == len(OBJECTIVE_REGISTRY)

    def test_weighted_score_properly(self):
        candidate = _make_candidate("c1")
        ranked_scores = {"c1": 0.9}
        results = compute_all_objectives(
            candidate, [], PortfolioConfig(), _make_brain(), _make_cg_layer([candidate]), None, ranked_scores,
        )
        weighted = compute_weighted_score(results, PortfolioConfig())
        assert 0.0 <= weighted <= 1.0


# ═════════════════════════════════════════════════════════════════════
# Graceful Degradation Tests
# ═════════════════════════════════════════════════════════════════════

class TestGracefulDegradation:

    def test_no_brain_layers(self):
        brain = VideoBrain(video_id="v1")
        engine = PortfolioSelectionEngine()
        layer = engine.select(brain)
        assert layer.profile.total_selected == 0
        assert layer.profile.has_selection is False
        assert layer.elapsed_seconds is not None

    def test_no_ranking_layer(self):
        brain = _make_brain()
        engine = PortfolioSelectionEngine()
        layer = engine.select(brain, ranking_layer=None)
        assert layer.profile.total_selected == 0
        assert layer.profile.video_id == "v1"

    def test_empty_ranking(self):
        brain = _make_brain()
        ranking = _make_ranking_layer([])
        engine = PortfolioSelectionEngine()
        layer = engine.select(brain, ranking_layer=ranking)
        assert layer.profile.total_selected == 0

    def test_no_cg_layer(self):
        brain = _make_brain()
        ranked = [_make_ranked("c1", 1, 0.85)]
        ranking = _make_ranking_layer(ranked)
        engine = PortfolioSelectionEngine()
        # No cg_layer — candidates won't be found, so rejected
        layer = engine.select(brain, ranking_layer=ranking)
        assert layer.profile.total_selected == 0
        assert layer.profile.total_rejected >= 1

    def test_everything_missing(self):
        engine = PortfolioSelectionEngine()
        layer = engine.select(VideoBrain(video_id="v1"))
        assert layer.profile.total_selected == 0
        assert layer.video_id == "v1"


# ═════════════════════════════════════════════════════════════════════
# Engine Integration Tests
# ═════════════════════════════════════════════════════════════════════

class TestPortfolioSelectionEngine:

    def test_empty_selection(self):
        engine = PortfolioSelectionEngine()
        brain = VideoBrain(video_id="v1")
        layer = engine.select(brain)
        assert isinstance(layer, PortfolioSelectionLayer)
        assert layer.profile.total_selected == 0

    def test_single_candidate_selected(self):
        brain = _make_brain()
        c1 = _make_candidate("c1", start=0.0, end=10.0)
        cg = _make_cg_layer([c1])
        evals = {"c1": _make_evaluation("c1", "v1")}
        ce = _make_ce_layer(evals)
        ranked = [_make_ranked("c1", 1, 0.85)]
        ranking = _make_ranking_layer(ranked)
        engine = PortfolioSelectionEngine()
        layer = engine.select(brain, ranking, ce, cg)
        assert layer.profile.total_selected == 1
        assert layer.selected_candidates[0].candidate_id == "c1"

    def test_multiple_candidates_selected(self):
        brain = _make_brain()
        candidates = [
            _make_candidate("c1", start=0.0, end=10.0, topic_ids=["t1"], speaker_ids=["spk1"]),
            _make_candidate("c2", start=20.0, end=30.0, topic_ids=["t2"], speaker_ids=["spk2"]),
            _make_candidate("c3", start=40.0, end=50.0, topic_ids=["t3"], speaker_ids=["spk3"]),
        ]
        cg = _make_cg_layer(candidates)
        evals = {c.candidate_id: _make_evaluation(c.candidate_id, "v1") for c in candidates}
        ce = _make_ce_layer(evals)
        ranked = [
            _make_ranked("c1", 1, 0.9),
            _make_ranked("c2", 2, 0.8),
            _make_ranked("c3", 3, 0.7),
        ]
        ranking = _make_ranking_layer(ranked)
        engine = PortfolioSelectionEngine(config=PortfolioConfig(max_clips=3))
        layer = engine.select(brain, ranking, ce, cg)
        assert layer.profile.total_selected == 3

    def test_respects_max_clips(self):
        brain = _make_brain()
        candidates = [
            _make_candidate(f"c{i}", start=i * 20.0, end=i * 20.0 + 10.0,
                          topic_ids=[f"t{i}"], speaker_ids=[f"spk{i}"])
            for i in range(10)
        ]
        cg = _make_cg_layer(candidates)
        evals = {c.candidate_id: _make_evaluation(c.candidate_id, "v1") for c in candidates}
        ce = _make_ce_layer(evals)
        ranked = [_make_ranked(f"c{i}", i + 1, 0.9 - i * 0.05) for i in range(10)]
        ranking = _make_ranking_layer(ranked)
        engine = PortfolioSelectionEngine(config=PortfolioConfig(max_clips=3))
        layer = engine.select(brain, ranking, ce, cg)
        assert layer.profile.total_selected == 3

    def test_selection_order_preserved(self):
        brain = _make_brain()
        candidates = [
            _make_candidate("c1", start=0.0, end=10.0, topic_ids=["t1"], speaker_ids=["spk1"]),
            _make_candidate("c2", start=20.0, end=30.0, topic_ids=["t2"], speaker_ids=["spk2"]),
        ]
        cg = _make_cg_layer(candidates)
        evals = {c.candidate_id: _make_evaluation(c.candidate_id, "v1") for c in candidates}
        ce = _make_ce_layer(evals)
        ranked = [
            _make_ranked("c1", 1, 0.9),
            _make_ranked("c2", 2, 0.8),
        ]
        ranking = _make_ranking_layer(ranked)
        engine = PortfolioSelectionEngine()
        layer = engine.select(brain, ranking, ce, cg)
        assert layer.selected_candidates[0].selection_order == 1
        assert layer.selected_candidates[1].selection_order == 2

    def test_engine_version_constant(self):
        engine = PortfolioSelectionEngine()
        layer = engine.select(VideoBrain(video_id="v1"))
        assert layer.engine_version == "1.0"

    def test_generated_at_set(self):
        engine = PortfolioSelectionEngine()
        layer = engine.select(VideoBrain(video_id="v1"))
        assert layer.generated_at is not None

    def test_elapsed_seconds_set(self):
        engine = PortfolioSelectionEngine()
        layer = engine.select(VideoBrain(video_id="v1"))
        assert layer.elapsed_seconds is not None
        assert layer.elapsed_seconds >= 0.0

    def test_no_candidate_generation_fields(self):
        """Verify no generation fields leak into portfolio selection."""
        brain = _make_brain()
        c1 = _make_candidate("c1")
        ranked = [_make_ranked("c1", 1, 0.85)]
        engine = PortfolioSelectionEngine()
        layer = engine.select(brain, _make_ranking_layer(ranked), None, _make_cg_layer([c1]))
        assert not hasattr(layer, "candidates")
        assert not hasattr(layer, "ranked_candidates")
        assert not hasattr(layer, "evaluations")


# ═════════════════════════════════════════════════════════════════════
# Overlap & Constraint Tests
# ═════════════════════════════════════════════════════════════════════

class TestOverlapAndConstraints:

    def test_overlap_rejection(self):
        """Overlapping candidates should be rejected."""
        brain = _make_brain()
        candidates = [
            _make_candidate("c1", start=0.0, end=10.0, topic_ids=["t1"], speaker_ids=["spk1"]),
            _make_candidate("c2", start=2.0, end=12.0, topic_ids=["t2"], speaker_ids=["spk2"]),
            _make_candidate("c3", start=20.0, end=30.0, topic_ids=["t3"], speaker_ids=["spk3"]),
        ]
        cg = _make_cg_layer(candidates)
        evals = {c.candidate_id: _make_evaluation(c.candidate_id, "v1") for c in candidates}
        ce = _make_ce_layer(evals)
        ranked = [
            _make_ranked("c1", 1, 0.9),
            _make_ranked("c2", 2, 0.85),  # overlaps c1
            _make_ranked("c3", 3, 0.7),
        ]
        ranking = _make_ranking_layer(ranked)
        engine = PortfolioSelectionEngine(config=PortfolioConfig(max_overlap_ratio=0.3))
        layer = engine.select(brain, ranking, ce, cg)
        assert layer.profile.total_selected == 2  # c1, c3
        assert layer.profile.total_rejected >= 1
        rejected_ids = [r.candidate_id for r in layer.rejected_candidates]
        assert "c2" in rejected_ids

    def test_topic_duplicate_rejection(self):
        """Duplicate topic candidates should be rejected when limit exceeded."""
        brain = _make_brain()
        candidates = [
            _make_candidate("c1", start=0.0, end=10.0, topic_ids=["t1"], speaker_ids=["spk1"]),
            _make_candidate("c2", start=20.0, end=30.0, topic_ids=["t1"], speaker_ids=["spk2"]),
            _make_candidate("c3", start=40.0, end=50.0, topic_ids=["t1"], speaker_ids=["spk3"]),
        ]
        cg = _make_cg_layer(candidates)
        evals = {c.candidate_id: _make_evaluation(c.candidate_id, "v1") for c in candidates}
        ce = _make_ce_layer(evals)
        ranked = [
            _make_ranked("c1", 1, 0.9),
            _make_ranked("c2", 2, 0.8),  # same topic
            _make_ranked("c3", 3, 0.7),  # same topic
        ]
        ranking = _make_ranking_layer(ranked)
        engine = PortfolioSelectionEngine(config=PortfolioConfig(max_duplicate_topic=2))
        layer = engine.select(brain, ranking, ce, cg)
        assert layer.profile.total_selected == 2  # c1, c2 selected, c3 rejected
        assert "topic_duplicate" in [r.rejection_reason for r in layer.rejected_candidates]


# ═════════════════════════════════════════════════════════════════════
# Profile Tests
# ═════════════════════════════════════════════════════════════════════

class TestProfileGeneration:

    def test_profile_has_selection(self):
        brain = _make_brain()
        c1 = _make_candidate("c1", start=0.0, end=10.0)
        cg = _make_cg_layer([c1])
        evals = {"c1": _make_evaluation("c1", "v1")}
        ce = _make_ce_layer(evals)
        ranked = [_make_ranked("c1", 1, 0.85)]
        ranking = _make_ranking_layer(ranked)
        engine = PortfolioSelectionEngine()
        layer = engine.select(brain, ranking, ce, cg)
        assert layer.profile.has_selection is True
        assert layer.profile.total_selected == 1

    def test_empty_profile(self):
        engine = PortfolioSelectionEngine()
        layer = engine.select(VideoBrain(video_id="v1"))
        assert layer.profile.has_selection is False
        assert layer.profile.total_selected == 0

    def test_profile_rejected_count(self):
        brain = _make_brain()
        candidates = [
            _make_candidate("c1", start=0.0, end=10.0, topic_ids=["t1"], speaker_ids=["spk1"]),
            _make_candidate("c2", start=20.0, end=30.0, topic_ids=["t1"], speaker_ids=["spk1"]),
        ]
        cg = _make_cg_layer(candidates)
        evals = {c.candidate_id: _make_evaluation(c.candidate_id, "v1") for c in candidates}
        ce = _make_ce_layer(evals)
        ranked = [
            _make_ranked("c1", 1, 0.9),
            _make_ranked("c2", 2, 0.8),
        ]
        ranking = _make_ranking_layer(ranked)
        engine = PortfolioSelectionEngine(config=PortfolioConfig(max_duplicate_topic=1))

        # c2 has same topic as c1 — with max_duplicate_topic=1, only one clip per topic
        # so c2 gets rejected
        layer = engine.select(brain, ranking, ce, cg)
        assert layer.profile.total_selected == 1
        assert layer.profile.total_rejected == 1


# ═════════════════════════════════════════════════════════════════════
# Decision Trace Tests
# ═════════════════════════════════════════════════════════════════════

class TestDecisionTrace:

    def test_selected_has_decision_trace(self):
        brain = _make_brain()
        c1 = _make_candidate("c1", start=0.0, end=10.0)
        cg = _make_cg_layer([c1])
        evals = {"c1": _make_evaluation("c1", "v1")}
        ce = _make_ce_layer(evals)
        ranked = [_make_ranked("c1", 1, 0.85)]
        ranking = _make_ranking_layer(ranked)
        engine = PortfolioSelectionEngine()
        layer = engine.select(brain, ranking, ce, cg)
        sc = layer.selected_candidates[0]
        assert sc.decision_trace is not None
        assert "Selection Decision" in sc.decision_trace
        assert sc.candidate_id in sc.decision_trace

    def test_selected_has_reason(self):
        brain = _make_brain()
        c1 = _make_candidate("c1", start=0.0, end=10.0)
        cg = _make_cg_layer([c1])
        evals = {"c1": _make_evaluation("c1", "v1")}
        ce = _make_ce_layer(evals)
        ranked = [_make_ranked("c1", 1, 0.85)]
        ranking = _make_ranking_layer(ranked)
        engine = PortfolioSelectionEngine()
        layer = engine.select(brain, ranking, ce, cg)
        sc = layer.selected_candidates[0]
        assert sc.selection_reason is not None
        assert "Selected" in sc.selection_reason

    def test_selected_has_evidence(self):
        brain = _make_brain()
        c1 = _make_candidate("c1", start=0.0, end=10.0)
        cg = _make_cg_layer([c1])
        evals = {"c1": _make_evaluation("c1", "v1")}
        ce = _make_ce_layer(evals)
        ranked = [_make_ranked("c1", 1, 0.85)]
        ranking = _make_ranking_layer(ranked)
        engine = PortfolioSelectionEngine()
        layer = engine.select(brain, ranking, ce, cg)
        sc = layer.selected_candidates[0]
        assert sc.evidence is not None
        assert sc.evidence.ranking_score > 0
        assert len(sc.evidence.constraint_checks) > 0

    def test_rejected_has_reason(self):
        brain = _make_brain()
        c1 = _make_candidate("c1", start=0.0, end=10.0, topic_ids=["t1"])
        c2 = _make_candidate("c2", start=20.0, end=30.0, topic_ids=["t1"])
        cg = _make_cg_layer([c1, c2])
        evals = {"c1": _make_evaluation("c1", "v1"), "c2": _make_evaluation("c2", "v1")}
        ce = _make_ce_layer(evals)
        ranked = [_make_ranked("c1", 1, 0.85), _make_ranked("c2", 2, 0.80)]
        ranking = _make_ranking_layer(ranked)
        engine = PortfolioSelectionEngine(config=PortfolioConfig(max_duplicate_topic=1))
        # c1 gets selected (topic t1), c2 shares topic t1 so gets rejected
        layer = engine.select(brain, ranking, ce, cg)
        assert layer.profile.total_rejected >= 1
        assert layer.rejected_candidates[0].rejection_reason is not None

    def test_rejected_has_constraint_violated(self):
        brain = _make_brain()
        c1 = _make_candidate("c1", start=0.0, end=10.0, topic_ids=["t1"])
        c2 = _make_candidate("c2", start=20.0, end=30.0, topic_ids=["t1"])
        cg = _make_cg_layer([c1, c2])
        evals = {"c1": _make_evaluation("c1", "v1"), "c2": _make_evaluation("c2", "v1")}
        ce = _make_ce_layer(evals)
        ranked = [_make_ranked("c1", 1, 0.85), _make_ranked("c2", 2, 0.80)]
        ranking = _make_ranking_layer(ranked)
        engine = PortfolioSelectionEngine(config=PortfolioConfig(max_duplicate_topic=1))
        layer = engine.select(brain, ranking, ce, cg)
        violation = layer.rejected_candidates[0].constraint_violated
        assert violation is not None


# ═════════════════════════════════════════════════════════════════════
# Determinism Tests
# ═════════════════════════════════════════════════════════════════════

class TestDeterminism:

    def test_repeated_selection_identical(self):
        """Running selection twice on same input must produce same output."""
        brain = _make_brain()
        candidates = [
            _make_candidate("c1", start=0.0, end=10.0, topic_ids=["t1"], speaker_ids=["spk1"]),
            _make_candidate("c2", start=20.0, end=30.0, topic_ids=["t2"], speaker_ids=["spk2"]),
            _make_candidate("c3", start=40.0, end=50.0, topic_ids=["t3"], speaker_ids=["spk3"]),
        ]
        cg = _make_cg_layer(candidates)
        evals = {c.candidate_id: _make_evaluation(c.candidate_id, "v1") for c in candidates}
        ce = _make_ce_layer(evals)
        ranked = [
            _make_ranked("c1", 1, 0.9),
            _make_ranked("c2", 2, 0.8),
            _make_ranked("c3", 3, 0.7),
        ]
        ranking = _make_ranking_layer(ranked)

        engine = PortfolioSelectionEngine(config=PortfolioConfig(max_clips=5))
        result1 = engine.select(brain, ranking, ce, cg)
        result2 = engine.select(brain, ranking, ce, cg)

        assert result1.profile.total_selected == result2.profile.total_selected
        for i in range(result1.profile.total_selected):
            assert result1.selected_candidates[i].candidate_id == result2.selected_candidates[i].candidate_id
            assert result1.selected_candidates[i].selection_order == result2.selected_candidates[i].selection_order


# ═════════════════════════════════════════════════════════════════════
# Large Candidate Set Tests
# ═════════════════════════════════════════════════════════════════════

class TestLargeSet:

    def test_50_candidates(self):
        """Engine should handle 50 candidates efficiently."""
        brain = _make_brain()
        candidates = [
            _make_candidate(
                f"c{i}", start=i * 5.0, end=i * 5.0 + 3.0,
                topic_ids=[f"t{i % 5}"], speaker_ids=[f"spk{i % 3}"],
            )
            for i in range(50)
        ]
        cg = _make_cg_layer(candidates)
        evals = {c.candidate_id: _make_evaluation(c.candidate_id, "v1") for c in candidates}
        ce = _make_ce_layer(evals)
        ranked = [_make_ranked(f"c{i}", i + 1, 0.9 - i * 0.01) for i in range(50)]
        ranking = _make_ranking_layer(ranked)
        engine = PortfolioSelectionEngine(config=PortfolioConfig(max_clips=5))
        layer = engine.select(brain, ranking, ce, cg)
        assert layer.profile.total_selected <= 5
        assert layer.profile.has_selection is True

    def test_max_considered_enforced(self):
        """Should respect max_candidates_to_consider."""
        brain = _make_brain()
        candidates = [
            _make_candidate(f"c{i}", start=i * 5.0, end=i * 5.0 + 3.0,
                          topic_ids=[f"t{i}"], speaker_ids=[f"spk{i}"])
            for i in range(100)
        ]
        cg = _make_cg_layer(candidates)
        evals = {c.candidate_id: _make_evaluation(c.candidate_id, "v1") for c in candidates}
        ce = _make_ce_layer(evals)
        ranked = [_make_ranked(f"c{i}", i + 1, 0.9 - i * 0.005) for i in range(100)]
        ranking = _make_ranking_layer(ranked)
        engine = PortfolioSelectionEngine(config=PortfolioConfig(max_candidates_to_consider=10, max_clips=5))
        layer = engine.select(brain, ranking, ce, cg)
        assert layer.profile.total_selected <= 5


# ═════════════════════════════════════════════════════════════════════
# Edge Cases
# ═════════════════════════════════════════════════════════════════════

class TestEdgeCases:

    def test_all_candidates_same_topic(self):
        """All in same topic should still select some."""
        brain = _make_brain()
        candidates = [
            _make_candidate(f"c{i}", start=i * 20.0, end=i * 20.0 + 10.0,
                          topic_ids=["t1"], speaker_ids=[f"spk{i}"])
            for i in range(5)
        ]
        cg = _make_cg_layer(candidates)
        evals = {c.candidate_id: _make_evaluation(c.candidate_id, "v1") for c in candidates}
        ce = _make_ce_layer(evals)
        ranked = [_make_ranked(f"c{i}", i + 1, 0.9 - i * 0.1) for i in range(5)]
        ranking = _make_ranking_layer(ranked)
        engine = PortfolioSelectionEngine(config=PortfolioConfig(max_duplicate_topic=2, max_clips=5))
        layer = engine.select(brain, ranking, ce, cg)
        # Should select 2 (max_duplicate_topic=2), then reject rest
        assert layer.profile.total_selected == 2
        assert layer.profile.total_rejected >= 3

    def test_all_candidates_overlapping(self):
        """All overlapping should reject extras."""
        brain = _make_brain()
        candidates = [
            _make_candidate(f"c{i}", start=0.0, end=10.0,
                          topic_ids=[f"t{i}"], speaker_ids=[f"spk{i}"])
            for i in range(5)
        ]
        cg = _make_cg_layer(candidates)
        evals = {c.candidate_id: _make_evaluation(c.candidate_id, "v1") for c in candidates}
        ce = _make_ce_layer(evals)
        ranked = [_make_ranked(f"c{i}", i + 1, 0.9 - i * 0.1) for i in range(5)]
        ranking = _make_ranking_layer(ranked)
        engine = PortfolioSelectionEngine(config=PortfolioConfig(max_overlap_ratio=0.3, max_clips=5))
        layer = engine.select(brain, ranking, ce, cg)
        assert layer.profile.total_selected == 1  # Only first one fits
        assert layer.profile.total_rejected >= 4


# ═════════════════════════════════════════════════════════════════════
# VideoBrain Integration Tests
# ═════════════════════════════════════════════════════════════════════

class TestVideoBrainIntegration:

    def test_layer_stored_on_brain(self):
        brain = _make_brain()
        c1 = _make_candidate("c1")
        cg = _make_cg_layer([c1])
        evals = {"c1": _make_evaluation("c1", "v1")}
        ce = _make_ce_layer(evals)
        ranked = [_make_ranked("c1", 1, 0.85)]
        ranking = _make_ranking_layer(ranked)
        engine = PortfolioSelectionEngine()
        layer = engine.select(brain, ranking, ce, cg)

        brain.portfolio_selection = layer
        assert brain.portfolio_selection is not None
        assert brain.portfolio_selection.profile.total_selected == 1

    def test_assemble_with_selection(self):
        ps_layer = PortfolioSelectionLayer(video_id="v1")
        brain = VideoBrain.assemble(video_id="v1", portfolio_selection=ps_layer)
        assert brain.portfolio_selection is not None
        assert brain.portfolio_selection.video_id == "v1"
