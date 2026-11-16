"""
services/portfolio_selection/tests/test_models.py

Unit tests for the Portfolio Selection domain models.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from services.portfolio_selection.models import (
    PortfolioConfig,
    PortfolioProfile,
    PortfolioSelectionLayer,
    RejectedCandidate,
    SelectedCandidate,
    SelectionConstraint,
    SelectionEvidence,
    SelectionObjective,
)


class TestSelectionConstraint:

    def test_minimal(self):
        sc = SelectionConstraint(name="max_clips")
        assert sc.name == "max_clips"
        assert sc.is_hard is True
        assert sc.enabled is True
        assert sc.max_value is None
        assert sc.min_value is None

    def test_full(self):
        sc = SelectionConstraint(
            name="max_clips",
            description="Maximum clips in portfolio",
            max_value=5.0,
            min_value=1.0,
            is_hard=True,
            enabled=True,
        )
        assert sc.max_value == 5.0
        assert sc.min_value == 1.0

    def test_soft_constraint(self):
        sc = SelectionConstraint(name="penalty", is_hard=False)
        assert sc.is_hard is False

    def test_serialize_roundtrip(self):
        sc = SelectionConstraint(name="test", max_value=10.0)
        raw = sc.model_dump(mode="json")
        loaded = SelectionConstraint.model_validate(raw)
        assert loaded.name == "test"
        assert loaded.max_value == 10.0


class TestSelectionObjective:

    def test_minimal(self):
        obj = SelectionObjective(name="quality")
        assert obj.name == "quality"
        assert obj.weight == 1.0
        assert obj.enabled is True

    def test_custom_weight(self):
        obj = SelectionObjective(name="diversity", weight=0.7)
        assert obj.weight == 0.7

    def test_disabled(self):
        obj = SelectionObjective(name="old_metric", enabled=False)
        assert obj.enabled is False

    def test_serialize_roundtrip(self):
        obj = SelectionObjective(name="test", weight=0.5, enabled=False)
        raw = obj.model_dump(mode="json")
        loaded = SelectionObjective.model_validate(raw)
        assert loaded.name == "test"
        assert loaded.weight == 0.5


class TestSelectionEvidence:

    def test_minimal(self):
        ev = SelectionEvidence()
        assert ev.objectives_satisfied == []
        assert ev.trade_offs_accepted == []
        assert ev.diversity_contribution == {}
        assert ev.ranking_score == 0.0

    def test_full(self):
        ev = SelectionEvidence(
            objectives_satisfied=["quality", "topic_diversity"],
            trade_offs_accepted=["emotional_diversity: 0.3"],
            diversity_contribution={"topic_diversity": 0.8},
            constraint_checks=["max_clips: PASS"],
            ranking_position=1,
            ranking_score=0.85,
        )
        assert len(ev.objectives_satisfied) == 2
        assert "emotional_diversity" in ev.trade_offs_accepted[0]


class TestSelectedCandidate:

    def test_minimal(self):
        sc = SelectedCandidate(candidate_id="c1", video_id="v1")
        assert sc.candidate_id == "c1"
        assert sc.video_id == "v1"
        assert sc.selection_order == 0
        assert sc.selection_confidence == 0.0

    def test_full(self):
        ev = SelectionEvidence(objectives_satisfied=["quality"])
        sc = SelectedCandidate(
            candidate_id="c1",
            video_id="v1",
            selection_order=1,
            rank=2,
            composite_score=0.85,
            selection_reason="Best mix of quality and diversity",
            selection_confidence=0.75,
            portfolio_impact="Strong quality contributor",
            evidence=ev,
            decision_trace="Selection Decision for candidate=c1...",
        )
        assert sc.selection_order == 1
        assert sc.composite_score == 0.85
        assert sc.selection_confidence == 0.75
        assert "Selection Decision" in sc.decision_trace

    def test_serialize_roundtrip(self):
        sc = SelectedCandidate(
            candidate_id="c1", video_id="v1",
            selection_order=1, rank=1, composite_score=0.9,
        )
        raw = sc.model_dump(mode="json")
        loaded = SelectedCandidate.model_validate(raw)
        assert loaded.candidate_id == "c1"
        assert loaded.composite_score == 0.9


class TestRejectedCandidate:

    def test_minimal(self):
        rc = RejectedCandidate(candidate_id="c1", video_id="v1")
        assert rc.candidate_id == "c1"
        assert rc.rejection_reason == ""

    def test_full(self):
        rc = RejectedCandidate(
            candidate_id="c1",
            video_id="v1",
            rank=3,
            composite_score=0.4,
            rejection_reason="overlap",
            rejection_detail="Overlap ratio=0.5 exceeds limit=0.3",
            constraint_violated="overlap",
        )
        assert rc.rank == 3
        assert rc.rejection_reason == "overlap"
        assert rc.constraint_violated == "overlap"


class TestPortfolioProfile:

    def test_minimal(self):
        profile = PortfolioProfile(video_id="v1")
        assert profile.video_id == "v1"
        assert profile.total_selected == 0
        assert profile.has_selection is False

    def test_full(self):
        profile = PortfolioProfile(
            video_id="v1",
            total_available=20,
            total_selected=5,
            total_rejected=15,
            selection_ratio=0.25,
            portfolio_quality_score=0.75,
            temporal_coverage={"coverage_ratio": 0.4},
            topic_diversity=0.8,
            speaker_diversity=0.6,
            story_coverage=0.7,
            emotional_diversity=0.5,
            visual_diversity=0.6,
            has_selection=True,
        )
        assert profile.total_selected == 5
        assert profile.selection_ratio == 0.25
        assert profile.has_selection is True


class TestPortfolioConfig:

    def test_defaults(self):
        config = PortfolioConfig()
        assert config.enabled is True
        assert config.max_clips == 5
        assert config.min_clips == 1
        assert config.max_overlap_ratio == 0.3
        assert config.max_duplicate_topic == 2
        assert config.max_candidates_to_consider == 200

    def test_custom(self):
        config = PortfolioConfig(
            max_clips=3,
            max_overlap_ratio=0.1,
            quality_weight=0.8,
            topic_diversity_weight=0.9,
        )
        assert config.max_clips == 3
        assert config.max_overlap_ratio == 0.1
        assert config.quality_weight == 0.8
        assert config.topic_diversity_weight == 0.9

    def test_invalid_max_clips(self):
        with pytest.raises(ValidationError):
            PortfolioConfig(max_clips=0)


class TestPortfolioSelectionLayer:

    def test_minimal(self):
        layer = PortfolioSelectionLayer(video_id="v1")
        assert layer.video_id == "v1"
        assert layer.schema_version == 1
        assert layer.selected_candidates == []
        assert layer.profile.total_selected == 0  # derived from profile

    def test_with_selections(self):
        sc = SelectedCandidate(candidate_id="c1", video_id="v1", selection_order=1, rank=1, composite_score=0.9)
        rc = RejectedCandidate(candidate_id="c2", video_id="v1", rank=2)
        layer = PortfolioSelectionLayer(
            video_id="v1",
            selected_candidates=[sc],
            rejected_candidates=[rc],
            constraints_applied=["max_clips"],
            objectives_applied=["quality", "diversity"],
        )
        assert len(layer.selected_candidates) == 1
        assert len(layer.rejected_candidates) == 1

    def test_profile_generated(self):
        layer = PortfolioSelectionLayer(video_id="v1")
        assert layer.profile.video_id == ""

    def test_serialize_roundtrip(self):
        sc = SelectedCandidate(candidate_id="c1", video_id="v1", selection_order=1, rank=1, composite_score=0.9)
        layer = PortfolioSelectionLayer(
            video_id="v1",
            selected_candidates=[sc],
            engine_version="1.0",
        )
        raw = layer.model_dump(mode="json")
        loaded = PortfolioSelectionLayer.model_validate(raw)
        assert loaded.video_id == "v1"
        assert loaded.selected_candidates[0].candidate_id == "c1"

    def test_engine_version_constant(self):
        layer = PortfolioSelectionLayer(video_id="v1")
        assert layer.engine_version == "1.0"

    def test_generated_at_set(self):
        layer = PortfolioSelectionLayer(video_id="v1")
        assert layer.generated_at is not None

    def test_no_ranking_fields(self):
        """Verify no ranking fields leak into portfolio selection."""
        layer = PortfolioSelectionLayer(video_id="v1")
        assert not hasattr(layer, "ranked_candidates")
        assert not hasattr(layer, "ranking_strategy")
        assert not hasattr(layer, "policy_applied")
        assert not hasattr(layer, "composite_scores")
