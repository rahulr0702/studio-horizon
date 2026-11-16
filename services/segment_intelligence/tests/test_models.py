"""
tests/test_models.py — Segment Intelligence model validation tests.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from services.segment_intelligence.models import (
    BoundaryType,
    SegmentBoundary,
    SegmentConfig,
    SegmentLayer,
    SegmentType,
    SemanticSegment,
)
from services.video_intelligence_graph.models import TimeRange


class TestBoundaryType:
    def test_members(self):
        assert BoundaryType.HARD.value == "hard"
        assert BoundaryType.SOFT.value == "soft"
        assert BoundaryType.STRUCTURAL.value == "structural"
        assert BoundaryType.VISUAL.value == "visual"
        assert BoundaryType.EMOTIONAL.value == "emotional"
        assert BoundaryType.SPEAKER.value == "speaker"
        assert BoundaryType.TIME.value == "time"
        assert len(BoundaryType) == 7

    def test_all_string_serializable(self):
        for bt in BoundaryType:
            assert isinstance(bt.value, str)


class TestSegmentType:
    def test_members(self):
        assert SegmentType.TOPIC.value == "topic"
        assert SegmentType.SPEAKER.value == "speaker"
        assert SegmentType.SCENE.value == "scene"
        assert SegmentType.EMOTION.value == "emotion"
        assert SegmentType.STORY_BEAT.value == "story_beat"
        assert SegmentType.STRUCTURAL.value == "structural"
        assert len(SegmentType) == 6

    def test_all_string_serializable(self):
        for st in SegmentType:
            assert isinstance(st.value, str)


class TestSegmentBoundary:
    def test_defaults(self):
        b = SegmentBoundary(time=10.0)
        assert b.time == 10.0
        assert b.boundary_types == []
        assert b.strength == 0.0
        assert b.signals == {}
        assert b.label is None

    def test_strength_range(self):
        with pytest.raises(ValidationError):
            SegmentBoundary(time=5.0, strength=-0.1)
        with pytest.raises(ValidationError):
            SegmentBoundary(time=5.0, strength=1.5)

    def test_time_ge_zero(self):
        with pytest.raises(ValidationError):
            SegmentBoundary(time=-1.0)

    def test_serialization_round_trip(self):
        b = SegmentBoundary(
            time=15.5,
            boundary_types=[BoundaryType.HARD, BoundaryType.SPEAKER],
            strength=0.85,
            signals={"speaker_change": 0.9, "scene_cut": 0.7},
            label="speaker change at 15.5s",
        )
        dumped = b.model_dump(mode="json")
        loaded = SegmentBoundary.model_validate(dumped)
        assert loaded.time == 15.5
        assert loaded.strength == 0.85
        assert BoundaryType.HARD in loaded.boundary_types
        assert loaded.signals["speaker_change"] == 0.9


class TestSemanticSegment:
    def test_minimal(self):
        seg = SemanticSegment(
            segment_id="v1_seg_0",
            video_id="v1",
            segment_index=0,
            time_range=TimeRange(start=0.0, end=10.0),
        )
        assert seg.segment_type == SegmentType.STRUCTURAL
        assert seg.duration == 10.0
        assert seg.boundary_types == []
        assert seg.confidence == 0.0
        assert seg.parent_segment_id is None
        assert seg.child_segment_ids == []
        assert seg.transcript_excerpt == ""

    def test_confidence_range(self):
        with pytest.raises(ValidationError):
            SemanticSegment(
                segment_id="v1_seg_0", video_id="v1", segment_index=0,
                time_range=TimeRange(start=0.0, end=10.0),
                confidence=-0.1,
            )
        with pytest.raises(ValidationError):
            SemanticSegment(
                segment_id="v1_seg_0", video_id="v1", segment_index=0,
                time_range=TimeRange(start=0.0, end=10.0),
                confidence=1.5,
            )

    def test_duration_property(self):
        seg = SemanticSegment(
            segment_id="v1_seg_0", video_id="v1", segment_index=0,
            time_range=TimeRange(start=5.0, end=15.0),
        )
        assert seg.duration == 10.0

    def test_hierarchy_fields(self):
        seg = SemanticSegment(
            segment_id="v1_seg_1", video_id="v1", segment_index=1,
            time_range=TimeRange(start=10.0, end=20.0),
            segment_type=SegmentType.SPEAKER,
            parent_segment_id="v1_parent_0",
            child_segment_ids=["v1_seg_1a"],
        )
        assert seg.parent_segment_id == "v1_parent_0"
        assert "v1_seg_1a" in seg.child_segment_ids

    def test_embedding_optional(self):
        seg = SemanticSegment(
            segment_id="v1_seg_0", video_id="v1", segment_index=0,
            time_range=TimeRange(start=0.0, end=10.0),
        )
        assert seg.embedding is None

    def test_serialization_round_trip(self):
        seg = SemanticSegment(
            segment_id="v1_seg_0", video_id="v1", segment_index=0,
            time_range=TimeRange(start=0.0, end=10.0),
            segment_type=SegmentType.TOPIC,
            boundary_types=[BoundaryType.SOFT],
            description="Introduction",
            confidence=0.85,
            signals={"semantic_shift": 0.75},
            transcript_excerpt="Welcome to the video",
            speaker="Host",
        )
        dumped = seg.model_dump(mode="json")
        loaded = SemanticSegment.model_validate(dumped)
        assert loaded.segment_id == "v1_seg_0"
        assert loaded.speaker == "Host"
        assert loaded.segment_type == SegmentType.TOPIC
        assert loaded.time_range.start == 0.0


class TestSegmentLayer:
    def test_defaults(self):
        layer = SegmentLayer(video_id="v1")
        assert layer.schema_version == 1
        assert layer.segments == []
        assert layer.boundaries == []
        assert layer.total_segments == 0
        assert layer.has_hierarchy is False
        assert layer.signal_weights == {}
        assert layer.engine_version == "1.0"
        assert layer.elapsed_seconds is None
        assert isinstance(layer.generated_at, datetime)
        assert layer.generated_at.tzinfo is not None

    def test_schema_version_ge_one(self):
        with pytest.raises(ValidationError):
            SegmentLayer(video_id="v1", schema_version=0)

    def test_elapsed_seconds_ge_zero(self):
        with pytest.raises(ValidationError):
            SegmentLayer(video_id="v1", elapsed_seconds=-0.1)

    def test_generated_at_auto_set(self):
        before = datetime.now(timezone.utc)
        layer = SegmentLayer(video_id="v1")
        after = datetime.now(timezone.utc)
        assert before <= layer.generated_at <= after

    def test_with_segments(self):
        segs = [
            SemanticSegment(
                segment_id="v1_seg_0", video_id="v1", segment_index=0,
                time_range=TimeRange(start=0.0, end=10.0),
            ),
            SemanticSegment(
                segment_id="v1_seg_1", video_id="v1", segment_index=1,
                time_range=TimeRange(start=10.0, end=20.0),
            ),
        ]
        layer = SegmentLayer(
            video_id="v1",
            segments=segs,
            total_segments=2,
            has_hierarchy=False,
            signal_weights={"semantic_shift": 0.35, "speaker_change": 0.25},
        )
        assert layer.total_segments == 2
        assert len(layer.segments) == 2
        assert layer.signal_weights["semantic_shift"] == 0.35

    def test_serialization_round_trip(self):
        seg = SemanticSegment(
            segment_id="v1_seg_0", video_id="v1", segment_index=0,
            time_range=TimeRange(start=0.0, end=10.0),
            segment_type=SegmentType.TOPIC,
        )
        boundary = SegmentBoundary(
            time=10.0, boundary_types=[BoundaryType.HARD], strength=0.9,
        )
        layer = SegmentLayer(
            video_id="v1",
            segments=[seg],
            boundaries=[boundary],
            total_segments=1,
            signal_weights={"semantic_shift": 0.35},
            elapsed_seconds=0.123,
        )
        dumped = layer.model_dump(mode="json")
        loaded = SegmentLayer.model_validate(dumped)
        assert loaded.video_id == "v1"
        assert len(loaded.segments) == 1
        assert loaded.segments[0].segment_type == SegmentType.TOPIC
        assert len(loaded.boundaries) == 1
        assert loaded.boundaries[0].strength == 0.9
        assert loaded.elapsed_seconds == 0.123


class TestSegmentConfig:
    def test_defaults(self):
        cfg = SegmentConfig()
        assert cfg.enabled is True
        assert cfg.min_boundary_strength == 0.15
        assert cfg.min_segment_duration == 1.0
        assert cfg.max_segment_duration == 600.0
        assert cfg.max_segments_per_video == 500
        assert cfg.semantic_similarity_threshold == 0.7
        assert cfg.pause_boundary_threshold_seconds == 2.0
        assert cfg.enable_hierarchy is True

    def test_bounds(self):
        for field in ("min_boundary_strength", "semantic_similarity_threshold"):
            with pytest.raises(ValidationError):
                SegmentConfig(**{field: -0.1})
            with pytest.raises(ValidationError):
                SegmentConfig(**{field: 1.1})

    def test_min_segment_duration_ge_zero(self):
        with pytest.raises(ValidationError):
            SegmentConfig(min_segment_duration=-1.0)

    def test_max_segments_ge_one(self):
        with pytest.raises(ValidationError):
            SegmentConfig(max_segments_per_video=0)
