"""
services/candidate_ranking/tests/test_models.py

Unit tests for the Candidate Ranking domain models.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from services.candidate_ranking.models import (
    CandidateRankingLayer,
    CandidateRankingProfile,
    DimensionWeight,
    RankedCandidate,
    RankingConfig,
    RankingPolicy,
)


class TestDimensionWeight:

    def test_minimal(self):
        dw = DimensionWeight(weight=0.5)
        assert dw.weight == 0.5
        assert dw.rationale == ""

    def test_full(self):
        dw = DimensionWeight(
            weight=0.8,
            rationale="Critical for narrative scoring",
        )
        assert dw.weight == 0.8
        assert dw.rationale == "Critical for narrative scoring"

    def test_weight_range(self):
        with pytest.raises(ValidationError):
            DimensionWeight(weight=1.5)
        with pytest.raises(ValidationError):
            DimensionWeight(weight=-0.1)

    def test_serialize_roundtrip(self):
        dw = DimensionWeight(weight=0.75, rationale="Test")
        raw = dw.model_dump(mode="json")
        loaded = DimensionWeight.model_validate(raw)
        assert loaded.weight == 0.75
        assert loaded.rationale == "Test"


class TestRankingPolicy:

    def test_minimal(self):
        policy = RankingPolicy(
            policy_name="test_policy",
            dimension_weights={"dim_a": DimensionWeight(weight=0.5)},
        )
        assert policy.policy_name == "test_policy"
        assert policy.dimension_weights["dim_a"].weight == 0.5
        assert policy.description == ""

    def test_full(self):
        policy = RankingPolicy(
            policy_name="podcast",
            description="Podcast ranking policy",
            dimension_weights={
                "speaker_engagement": DimensionWeight(weight=0.9, rationale="Critical for podcasts"),
                "emotional_depth": DimensionWeight(weight=0.7),
            },
        )
        assert policy.policy_name == "podcast"
        assert len(policy.dimension_weights) == 2
        assert policy.dimension_weights["speaker_engagement"].rationale == "Critical for podcasts"

    def test_serialize_roundtrip(self):
        policy = RankingPolicy(
            policy_name="test",
            dimension_weights={"d1": DimensionWeight(weight=0.6)},
            description="desc",
        )
        raw = policy.model_dump(mode="json")
        loaded = RankingPolicy.model_validate(raw)
        assert loaded.policy_name == "test"
        assert loaded.dimension_weights["d1"].weight == 0.6


class TestRankedCandidate:

    def test_minimal(self):
        rc = RankedCandidate(
            candidate_id="c1",
            video_id="v1",
            rank=1,
            composite_score=0.85,
            policy_used="default",
            dimension_contributions={"narrative_importance": 0.25},
            dimension_scores={"narrative_importance": 0.9},
            dimension_confidences={"narrative_importance": 0.8},
        )
        assert rc.candidate_id == "c1"
        assert rc.rank == 1
        assert rc.composite_score == 0.85
        assert rc.policy_used == "default"
        assert rc.trade_offs == []
        assert rc.rejected_strengths == []

    def test_full(self):
        rc = RankedCandidate(
            candidate_id="c1",
            video_id="v1",
            rank=1,
            composite_score=0.7543,
            policy_used="podcast",
            dimension_contributions={"speaker_engagement": 0.4, "emotional_depth": 0.2},
            dimension_scores={"speaker_engagement": 0.8, "emotional_depth": 0.6},
            dimension_confidences={"speaker_engagement": 0.9, "emotional_depth": 0.7},
            trade_offs=["boundary_quality: weight=0.70 but score=0.30"],
            rejected_strengths=["content_density: score=0.80 but weight=0.10"],
            reasoning="Rank #1: composite=0.7543; driven by speaker_engagement",
            decision_trace="Ranking Decision for candidate=c1...",
        )
        assert len(rc.trade_offs) == 1
        assert len(rc.rejected_strengths) == 1
        assert "composite=0.7543" in rc.reasoning
        assert "Ranking Decision" in rc.decision_trace

    def test_serialize_roundtrip(self):
        rc = RankedCandidate(
            candidate_id="c1",
            video_id="v1",
            rank=1,
            composite_score=0.5,
            policy_used="default",
            dimension_contributions={"d1": 0.25},
            dimension_scores={"d1": 0.5},
            dimension_confidences={"d1": 1.0},
        )
        raw = rc.model_dump(mode="json")
        loaded = RankedCandidate.model_validate(raw)
        assert loaded.candidate_id == "c1"
        assert loaded.composite_score == 0.5


class TestCandidateRankingProfile:

    def test_minimal(self):
        profile = CandidateRankingProfile(video_id="v1")
        assert profile.video_id == "v1"
        assert profile.total_ranked == 0
        assert profile.has_ranking is False
        assert profile.top_candidate_id is None

    def test_full(self):
        profile = CandidateRankingProfile(
            video_id="v1",
            total_ranked=10,
            total_candidates=15,
            ranking_coverage_ratio=0.6667,
            policy_name="podcast",
            top_candidate_id="c3",
            top_composite_score=0.95,
            average_composite_score=0.65,
            score_std=0.15,
            has_ranking=True,
        )
        assert profile.total_ranked == 10
        assert profile.has_ranking is True
        assert profile.top_candidate_id == "c3"
        assert profile.ranking_coverage_ratio == 0.6667


class TestRankingConfig:

    def test_defaults(self):
        config = RankingConfig()
        assert config.enabled is True
        assert config.max_candidates_to_rank == 200
        assert config.policy_name is None

    def test_custom(self):
        config = RankingConfig(
            policy_name="podcast",
            max_candidates_to_rank=50,
        )
        assert config.policy_name == "podcast"
        assert config.max_candidates_to_rank == 50

    def test_invalid_max(self):
        with pytest.raises(ValidationError):
            RankingConfig(max_candidates_to_rank=0)

    def test_disabled(self):
        config = RankingConfig(enabled=False)
        assert config.enabled is False


class TestCandidateRankingLayer:

    def test_minimal(self):
        layer = CandidateRankingLayer(video_id="v1")
        assert layer.video_id == "v1"
        assert layer.schema_version == 1
        assert layer.ranked_candidates == []
        assert layer.total_ranked == 0
        assert layer.total_candidates_in == 0

    def test_with_candidates(self):
        rc = RankedCandidate(
            candidate_id="c1",
            video_id="v1",
            rank=1,
            composite_score=0.85,
            policy_used="default",
            dimension_contributions={"d1": 0.25},
            dimension_scores={"d1": 0.8},
            dimension_confidences={"d1": 0.9},
        )
        layer = CandidateRankingLayer(
            video_id="v1",
            ranked_candidates=[rc],
            total_ranked=1,
            total_candidates_in=5,
            policy_applied="default",
        )
        assert len(layer.ranked_candidates) == 1
        assert layer.total_ranked == 1
        assert layer.total_candidates_in == 5
        assert layer.policy_applied == "default"

    def test_profile_generated(self):
        layer = CandidateRankingLayer(video_id="v1")
        assert layer.profile.has_ranking is False

    def test_serialize_roundtrip(self):
        rc = RankedCandidate(
            candidate_id="c1",
            video_id="v1",
            rank=1,
            composite_score=0.85,
            policy_used="default",
            dimension_contributions={"d1": 0.25},
            dimension_scores={"d1": 0.8},
            dimension_confidences={"d1": 0.9},
        )
        layer = CandidateRankingLayer(
            video_id="v1",
            ranked_candidates=[rc],
            total_ranked=1,
            total_candidates_in=5,
            policy_applied="default",
            engine_version="1.0",
        )
        raw = layer.model_dump(mode="json")
        loaded = CandidateRankingLayer.model_validate(raw)
        assert loaded.video_id == "v1"
        assert loaded.total_ranked == 1
        assert loaded.ranked_candidates[0].candidate_id == "c1"

    def test_engine_version_constant(self):
        layer = CandidateRankingLayer(video_id="v1")
        assert layer.engine_version == "1.0"

    def test_generated_at_set(self):
        layer = CandidateRankingLayer(video_id="v1")
        assert layer.generated_at is not None

    def test_no_selection_fields(self):
        """Verify no portfolio selection fields leak into ranking."""
        layer = CandidateRankingLayer(video_id="v1")
        assert not hasattr(layer, "selected_clips")
        assert not hasattr(layer, "clip_selection")
        assert not hasattr(layer, "duplicate_groups")
