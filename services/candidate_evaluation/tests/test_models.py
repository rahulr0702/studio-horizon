"""
tests/test_ce_models.py

Unit tests for the Candidate Evaluation domain models.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from services.candidate_evaluation.models import (
    CandidateEvaluation,
    CandidateEvaluationLayer,
    CandidateEvaluationProfile,
    EvaluationConfig,
    EvaluationDimension,
    EvaluationEvidence,
)


class TestEvaluationDimension:

    def test_minimal(self):
        dim = EvaluationDimension(dimension_name="test_dim")
        assert dim.dimension_name == "test_dim"
        assert dim.score == 0.5
        assert dim.confidence == 0.0
        assert dim.positive_evidence == []
        assert dim.negative_evidence == []
        assert dim.missing_signals == []

    def test_full(self):
        dim = EvaluationDimension(
            dimension_name="narrative_importance",
            score=0.85,
            confidence=0.75,
            positive_evidence=["High importance beat"],
            negative_evidence=["Missing story layer"],
            supporting_signals={"importance": 0.85},
            missing_signals=["emotion_layer"],
            reasoning="Strong narrative beat with high importance",
        )
        assert dim.score == 0.85
        assert dim.confidence == 0.75
        assert len(dim.positive_evidence) == 1
        assert len(dim.missing_signals) == 1

    def test_score_range(self):
        with pytest.raises(ValidationError):
            EvaluationDimension(dimension_name="t", score=1.5)
        with pytest.raises(ValidationError):
            EvaluationDimension(dimension_name="t", score=-0.1)

    def test_confidence_range(self):
        with pytest.raises(ValidationError):
            EvaluationDimension(dimension_name="t", confidence=1.5)
        with pytest.raises(ValidationError):
            EvaluationDimension(dimension_name="t", confidence=-0.1)

    def test_serialize_roundtrip(self):
        dim = EvaluationDimension(
            dimension_name="test",
            score=0.7,
            confidence=0.6,
            positive_evidence=["evidence1"],
            supporting_signals={"sig1": 0.5},
        )
        raw = dim.model_dump(mode="json")
        loaded = EvaluationDimension.model_validate(raw)
        assert loaded.dimension_name == "test"
        assert loaded.score == 0.7
        assert loaded.confidence == 0.6


class TestEvaluationEvidence:

    def test_minimal(self):
        ev = EvaluationEvidence()
        assert ev.contributing_layers == []
        assert ev.missing_layers == []
        assert ev.strengths == []
        assert ev.weaknesses == []

    def test_full(self):
        ev = EvaluationEvidence(
            contributing_layers=["story", "emotion"],
            missing_layers=["speaker"],
            signal_summary={"importance": 0.8},
            strengths=["High narrative importance"],
            weaknesses=["Low speaker engagement"],
            uncertainty_factors=["Missing speaker layer"],
        )
        assert "story" in ev.contributing_layers
        assert len(ev.strengths) == 1
        assert len(ev.uncertainty_factors) == 1


class TestCandidateEvaluation:

    def test_minimal(self):
        eval_obj = CandidateEvaluation(candidate_id="c1", video_id="v1")
        assert eval_obj.candidate_id == "c1"
        assert eval_obj.video_id == "v1"
        assert eval_obj.dimensions == {}
        assert eval_obj.overall_confidence == 0.0

    def test_with_dimensions(self):
        dim = EvaluationDimension(dimension_name="test", score=0.8, confidence=0.7)
        eval_obj = CandidateEvaluation(
            candidate_id="c1",
            video_id="v1",
            dimensions={"test": dim},
            overall_confidence=0.7,
            assessment_summary="Good candidate",
        )
        assert eval_obj.dimensions["test"].score == 0.8
        assert eval_obj.overall_confidence == 0.7

    def test_dimension_extensibility(self):
        """New dimensions can be added without schema changes."""
        dim_a = EvaluationDimension(dimension_name="dim_a", score=0.8, confidence=0.7)
        dim_b = EvaluationDimension(dimension_name="dim_b", score=0.6, confidence=0.5)
        eval_obj = CandidateEvaluation(
            candidate_id="c1",
            video_id="v1",
            dimensions={"dim_a": dim_a, "dim_b": dim_b},
        )
        assert len(eval_obj.dimensions) == 2
        assert "dim_a" in eval_obj.dimensions
        assert "dim_b" in eval_obj.dimensions

    def test_serialize_roundtrip(self):
        dim = EvaluationDimension(dimension_name="test", score=0.8, confidence=0.7)
        eval_obj = CandidateEvaluation(
            candidate_id="c1",
            video_id="v1",
            dimensions={"test": dim},
            overall_confidence=0.7,
            assessment_summary="Test",
            reasoning_trace="Trace line 1\nTrace line 2",
        )
        raw = eval_obj.model_dump(mode="json")
        loaded = CandidateEvaluation.model_validate(raw)
        assert loaded.candidate_id == "c1"
        assert loaded.dimensions["test"].score == 0.8
        assert loaded.reasoning_trace == "Trace line 1\nTrace line 2"

    def test_metadata_optional(self):
        eval_obj = CandidateEvaluation(
            candidate_id="c1",
            video_id="v1",
            metadata={"custom_field": "value"},
        )
        assert eval_obj.metadata["custom_field"] == "value"


class TestCandidateEvaluationProfile:

    def test_minimal(self):
        profile = CandidateEvaluationProfile(video_id="v1")
        assert profile.video_id == "v1"
        assert profile.total_evaluated == 0
        assert profile.has_evaluations is False
        assert profile.average_dimension_scores == {}

    def test_full(self):
        profile = CandidateEvaluationProfile(
            video_id="v1",
            total_evaluated=10,
            total_candidates=15,
            evaluation_coverage_ratio=0.6667,
            dimensions_available=["narrative_importance", "emotional_depth"],
            dimension_coverage={"narrative_importance": 1.0, "emotional_depth": 0.8},
            average_dimension_scores={"narrative_importance": 0.75, "emotional_depth": 0.6},
            has_evaluations=True,
            layers_contributing=["story", "emotion"],
            layers_missing=["speaker"],
        )
        assert profile.total_evaluated == 10
        assert profile.has_evaluations is True
        assert profile.average_dimension_scores["narrative_importance"] == 0.75


class TestEvaluationConfig:

    def test_defaults(self):
        config = EvaluationConfig()
        assert config.enabled is True
        assert config.enable_narrative_importance is True
        assert config.enable_story_coherence is True
        assert config.enable_self_containment is True
        assert config.min_evidence_confidence == 0.1
        assert config.max_evaluations == 200

    def test_custom(self):
        config = EvaluationConfig(
            enable_narrative_importance=False,
            enable_emotional_depth=False,
            max_evaluations=50,
        )
        assert config.enable_narrative_importance is False
        assert config.enable_emotional_depth is False
        assert config.max_evaluations == 50
        # Other dimensions still enabled
        assert config.enable_story_coherence is True

    def test_invalid(self):
        with pytest.raises(ValidationError):
            EvaluationConfig(min_evidence_confidence=-0.1)
        with pytest.raises(ValidationError):
            EvaluationConfig(max_evaluations=0)


class TestCandidateEvaluationLayer:

    def test_minimal(self):
        layer = CandidateEvaluationLayer(video_id="v1")
        assert layer.video_id == "v1"
        assert layer.schema_version == 1
        assert layer.evaluations == {}
        assert layer.total_evaluations == 0

    def test_with_evaluations(self):
        eval_obj = CandidateEvaluation(candidate_id="c1", video_id="v1")
        layer = CandidateEvaluationLayer(
            video_id="v1",
            evaluations={"c1": eval_obj},
            total_evaluations=1,
        )
        assert len(layer.evaluations) == 1
        assert layer.total_evaluations == 1
        assert layer.evaluations["c1"].candidate_id == "c1"

    def test_profile_generated(self):
        layer = CandidateEvaluationLayer(video_id="v1")
        assert layer.profile.video_id == ""
        assert layer.profile.has_evaluations is False

    def test_serialize_roundtrip(self):
        eval_obj = CandidateEvaluation(candidate_id="c1", video_id="v1")
        layer = CandidateEvaluationLayer(
            video_id="v1",
            evaluations={"c1": eval_obj},
            total_evaluations=1,
            engine_version="1.0",
        )
        raw = layer.model_dump(mode="json")
        loaded = CandidateEvaluationLayer.model_validate(raw)
        assert loaded.video_id == "v1"
        assert loaded.total_evaluations == 1
        assert loaded.evaluations["c1"].candidate_id == "c1"

    def test_engine_version_constant(self):
        layer = CandidateEvaluationLayer(video_id="v1")
        assert layer.engine_version == "1.0"

    def test_generated_at_set(self):
        layer = CandidateEvaluationLayer(video_id="v1")
        assert layer.generated_at is not None

    def test_no_ranking_fields(self):
        """Verify no ranking/quality fields leak into evaluations."""
        layer = CandidateEvaluationLayer(video_id="v1")
        assert not hasattr(layer, "ranked_evaluations")
        assert not hasattr(layer, "ranked_clips")
        assert not hasattr(layer, "ranking_strategy")
        # Each evaluation should not have ranking fields
        eval_obj = CandidateEvaluation(candidate_id="c1", video_id="v1")
        assert not hasattr(eval_obj, "rank")
        assert not hasattr(eval_obj, "score")
        assert not hasattr(eval_obj, "virality")
