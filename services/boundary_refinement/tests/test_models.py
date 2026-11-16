"""
tests for services/boundary_refinement/models.py

Covers:
  - Model validation and defaults
  - RefinedClip property computation
  - BoundaryAdjustment construction
  - BoundaryEvidence structure
  - BoundaryProfile aggregation
  - RefinementConfig validation
  - BoundaryRefinementLayer creation
  - Serialization round-trip
  - Edge cases (zero duration, large values)
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from services.boundary_refinement.models import (
    BoundaryAdjustment,
    BoundaryEvidence,
    BoundaryProfile,
    BoundaryRefinementLayer,
    RefinedClip,
    RefinementConfig,
    SignalContribution,
)


class TestSignalContribution:

    def test_minimal(self):
        sig = SignalContribution(signal_type="sentence_boundary", time=10.5)
        assert sig.signal_type == "sentence_boundary"
        assert sig.time == 10.5
        assert sig.strength == 0.5
        assert sig.confidence == 0.5

    def test_invalid_time(self):
        with pytest.raises(ValidationError):
            SignalContribution(signal_type="test", time=-1.0)

    def test_invalid_strength(self):
        with pytest.raises(ValidationError):
            SignalContribution(signal_type="test", time=0.0, strength=1.5)

    def test_invalid_confidence(self):
        with pytest.raises(ValidationError):
            SignalContribution(signal_type="test", time=0.0, confidence=-0.1)

    def test_full_construction(self):
        sig = SignalContribution(
            signal_type="scene_cut",
            time=15.0,
            strength=0.9,
            confidence=0.8,
            source_layer="structure",
            detail="Hard cut at 15s",
        )
        assert sig.signal_type == "scene_cut"
        assert sig.source_layer == "structure"
        assert sig.detail == "Hard cut at 15s"


class TestBoundaryAdjustment:

    def test_default(self):
        adj = BoundaryAdjustment()
        assert adj.start_delta == 0.0
        assert adj.end_delta == 0.0
        assert adj.direction == "none"
        assert adj.confidence == 0.0

    def test_full_construction(self):
        adj = BoundaryAdjustment(
            start_delta=-1.5,
            end_delta=2.0,
            direction="extend_both",
            reason="Sentence boundary at start, scene cut at end",
            confidence=0.85,
            primary_signal="sentence_boundary",
        )
        assert adj.start_delta == -1.5
        assert adj.end_delta == 2.0
        assert adj.direction == "extend_both"
        assert adj.confidence == 0.85

    def test_taken_at_auto(self):
        adj = BoundaryAdjustment()
        assert adj.taken_at is not None
        assert isinstance(adj.taken_at, datetime)
        assert adj.taken_at.tzinfo is not None


class TestRefinedClip:

    def test_minimal(self):
        rc = RefinedClip(
            candidate_id="c1",
            video_id="v1",
            original_start=10.0,
            original_end=20.0,
            refined_start=10.0,
            refined_end=20.0,
        )
        assert rc.candidate_id == "c1"
        assert rc.original_duration == 10.0
        assert rc.refined_duration == 10.0
        assert rc.duration_delta == 0.0

    def test_refined_longer(self):
        rc = RefinedClip(
            candidate_id="c1",
            video_id="v1",
            original_start=10.0,
            original_end=20.0,
            refined_start=8.0,
            refined_end=22.0,
        )
        assert rc.original_duration == 10.0
        assert rc.refined_duration == 14.0
        assert rc.duration_delta == 4.0

    def test_refined_shorter(self):
        rc = RefinedClip(
            candidate_id="c1",
            video_id="v1",
            original_start=10.0,
            original_end=20.0,
            refined_start=12.0,
            refined_end=18.0,
        )
        assert rc.original_duration == 10.0
        assert rc.refined_duration == 6.0
        assert rc.duration_delta == -4.0
        assert rc.adjustment.direction == "none"

    def test_zero_duration(self):
        rc = RefinedClip(
            candidate_id="c1",
            video_id="v1",
            original_start=10.0,
            original_end=10.0,
            refined_start=10.0,
            refined_end=10.0,
        )
        assert rc.original_duration == 0.0
        assert rc.refined_duration == 0.0

    def test_invalid_start(self):
        with pytest.raises(ValidationError):
            RefinedClip(
                candidate_id="c1",
                video_id="v1",
                original_start=-1.0,
                original_end=10.0,
                refined_start=0.0,
                refined_end=10.0,
            )

    def test_adjustment_carried(self):
        adj = BoundaryAdjustment(
            start_delta=-2.0,
            end_delta=1.0,
            direction="extend_both",
            reason="Signal found",
            confidence=0.9,
        )
        rc = RefinedClip(
            candidate_id="c1",
            video_id="v1",
            original_start=10.0,
            original_end=20.0,
            refined_start=8.0,
            refined_end=21.0,
            adjustment=adj,
        )
        assert rc.adjustment.start_delta == -2.0
        assert rc.adjustment.direction == "extend_both"

    def test_evidence_carried(self):
        sig = SignalContribution(signal_type="scene_cut", time=15.0)
        evidence = BoundaryEvidence(
            signals_considered=[sig],
            signals_used=[sig],
            constraint_checks=["[PASS] max extension"],
            decision_trace="Trace",
        )
        rc = RefinedClip(
            candidate_id="c1",
            video_id="v1",
            original_start=10.0,
            original_end=20.0,
            refined_start=10.0,
            refined_end=20.0,
            evidence=evidence,
        )
        assert len(rc.evidence.signals_considered) == 1
        assert rc.evidence.decision_trace == "Trace"


class TestBoundaryEvidence:

    def test_default(self):
        ev = BoundaryEvidence()
        assert ev.signals_considered == []
        assert ev.signals_used == []
        assert ev.constraint_checks == []
        assert ev.trade_offs_accepted == []
        assert ev.rejected_alternatives == []
        assert ev.decision_trace == ""


class TestBoundaryProfile:

    def test_minimal(self):
        bp = BoundaryProfile(video_id="v1")
        assert bp.video_id == "v1"
        assert bp.total_refined == 0
        assert bp.has_refinement is False

    def test_full_construction(self):
        bp = BoundaryProfile(
            video_id="v1",
            total_refined=10,
            total_adjusted=7,
            total_unchanged=3,
            refinement_ratio=0.7,
            average_start_delta=-0.5,
            average_end_delta=0.8,
            average_confidence=0.75,
            average_duration_delta=0.3,
            has_refinement=True,
        )
        assert bp.total_refined == 10
        assert bp.refinement_ratio == 0.7
        assert bp.has_refinement is True


class TestRefinementConfig:

    def test_defaults(self):
        config = RefinementConfig()
        assert config.enabled is True
        assert config.max_start_extension == 3.0
        assert config.max_end_extension == 3.0
        assert config.sentence_boundary_weight == 1.0
        assert config.scene_cut_weight == 0.8
        assert config.min_clip_duration == 1.0

    def test_invalid_weight(self):
        with pytest.raises(ValidationError):
            RefinementConfig(sentence_boundary_weight=1.5)

    def test_negative_extension(self):
        with pytest.raises(ValidationError):
            RefinementConfig(max_start_extension=-1.0)

    def test_custom_values(self):
        config = RefinementConfig(
            max_start_extension=5.0,
            max_end_extension=2.0,
            min_clip_duration=3.0,
            max_clip_duration=60.0,
            enable_sentence_boundary_detection=False,
            enable_scene_cut_detection=True,
        )
        assert config.max_start_extension == 5.0
        assert config.enable_sentence_boundary_detection is False
        assert config.enable_scene_cut_detection is True


class TestBoundaryRefinementLayer:

    def test_minimal(self):
        layer = BoundaryRefinementLayer(video_id="v1")
        assert layer.video_id == "v1"
        assert layer.schema_version == 1
        assert layer.refined_clips == []

    def test_with_clips(self):
        rc = RefinedClip(
            candidate_id="c1",
            video_id="v1",
            original_start=10.0,
            original_end=20.0,
            refined_start=10.0,
            refined_end=20.0,
        )
        layer = BoundaryRefinementLayer(
            video_id="v1",
            refined_clips=[rc],
            profile=BoundaryProfile(video_id="v1", total_refined=1),
        )
        assert len(layer.refined_clips) == 1
        assert layer.profile.total_refined == 1

    def test_elapsed_seconds_auto(self):
        layer = BoundaryRefinementLayer(video_id="v1")
        assert layer.elapsed_seconds is None

    def test_generated_at_auto(self):
        layer = BoundaryRefinementLayer(video_id="v1")
        assert layer.generated_at is not None
        assert isinstance(layer.generated_at, datetime)
        assert layer.generated_at.tzinfo is not None

    def test_serialization_round_trip(self):
        rc = RefinedClip(
            candidate_id="c1",
            video_id="v1",
            original_start=10.0,
            original_end=20.0,
            refined_start=8.5,
            refined_end=22.3,
        )
        layer = BoundaryRefinementLayer(
            video_id="v1",
            refined_clips=[rc],
            constraints_applied=["max_extension"],
            signals_applied=["scene_cut", "sentence_boundary"],
            engine_version="1.0",
        )
        data = layer.model_dump(mode="json")
        restored = BoundaryRefinementLayer.model_validate(data)
        assert restored.video_id == "v1"
        assert len(restored.refined_clips) == 1
        assert restored.refined_clips[0].refined_start == 8.5
        assert restored.refined_clips[0].refined_end == 22.3
        assert restored.constraints_applied == ["max_extension"]
        assert restored.signals_applied == ["scene_cut", "sentence_boundary"]

    def test_empty_profile_defaults(self):
        layer = BoundaryRefinementLayer(video_id="v1")
        assert layer.profile.total_refined == 0
        assert layer.profile.has_refinement is False
