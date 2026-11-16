"""
tests/test_story_models.py

Unit tests for the Story Intelligence domain models.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from services.story_intelligence.models import (
    NarrativeTransition,
    NarrativeTransitionType,
    StoryArc,
    StoryBeat,
    StoryConfig,
    StoryLayer,
    StoryPhase,
    StoryProfile,
)


class TestStoryPhase:

    def test_values(self):
        assert StoryPhase.HOOK.value == "hook"
        assert StoryPhase.CLIMAX.value == "climax"
        assert StoryPhase.RESOLUTION.value == "resolution"
        assert StoryPhase.UNKNOWN.value == "unknown"

    def test_all_string_serializable(self):
        for phase in StoryPhase:
            assert isinstance(phase.value, str)


class TestStoryBeat:

    def test_minimal(self):
        beat = StoryBeat(
            story_beat_id="b1",
            video_id="v1",
            beat_index=0,
            start=0.0,
            end=10.0,
        )
        assert beat.story_beat_id == "b1"
        assert beat.video_id == "v1"
        assert beat.beat_index == 0
        assert beat.start == 0.0
        assert beat.end == 10.0
        assert beat.duration == 10.0
        assert beat.narrative_phase == StoryPhase.UNKNOWN
        assert beat.importance == 0.0
        assert beat.segment_ids == []
        assert beat.topic_ids == []

    def test_full(self):
        beat = StoryBeat(
            story_beat_id="b1",
            video_id="v1",
            beat_index=0,
            segment_ids=["seg_0", "seg_1"],
            topic_ids=["topic_0"],
            speaker_ids=["spk_1", "spk_2"],
            scene_ids=["scene_0"],
            emotion_segment_ids=["em_0"],
            start=0.0,
            end=10.0,
            narrative_phase=StoryPhase.CLIMAX,
            importance=0.85,
            confidence=0.9,
            signals={"emotion_intensity": 0.8},
            evidence={"reason": "peak emotion"},
            metadata={"extra": "value"},
        )
        assert beat.narrative_phase == StoryPhase.CLIMAX
        assert beat.importance == 0.85
        assert "seg_0" in beat.segment_ids
        assert len(beat.speaker_ids) == 2

    def test_negative_start_raises(self):
        with pytest.raises(ValidationError):
            StoryBeat(
                story_beat_id="b1",
                video_id="v1",
                beat_index=0,
                start=-1.0,
                end=10.0,
            )

    def test_negative_beat_index_raises(self):
        with pytest.raises(ValidationError):
            StoryBeat(
                story_beat_id="b1",
                video_id="v1",
                beat_index=-1,
                start=0.0,
                end=10.0,
            )

    def test_importance_range(self):
        with pytest.raises(ValidationError):
            StoryBeat(
                story_beat_id="b1",
                video_id="v1",
                beat_index=0,
                start=0.0,
                end=10.0,
                importance=1.5,
            )

        with pytest.raises(ValidationError):
            StoryBeat(
                story_beat_id="b1",
                video_id="v1",
                beat_index=0,
                start=0.0,
                end=10.0,
                importance=-0.1,
            )

    def test_confidence_range(self):
        with pytest.raises(ValidationError):
            StoryBeat(
                story_beat_id="b1",
                video_id="v1",
                beat_index=0,
                start=0.0,
                end=10.0,
                confidence=1.5,
            )

    def test_serialize_roundtrip(self):
        beat = StoryBeat(
            story_beat_id="b1",
            video_id="v1",
            beat_index=0,
            start=0.0,
            end=10.0,
            narrative_phase=StoryPhase.REVELATION,
            importance=0.75,
        )
        raw = beat.model_dump(mode="json")
        loaded = StoryBeat.model_validate(raw)
        assert loaded.story_beat_id == "b1"
        assert loaded.narrative_phase == StoryPhase.REVELATION
        assert loaded.importance == 0.75


class TestNarrativeTransition:

    def test_minimal(self):
        t = NarrativeTransition(
            from_beat_index=0,
            to_beat_index=1,
        )
        assert t.from_beat_index == 0
        assert t.to_beat_index == 1
        assert t.transition_types == []
        assert t.transition_strength == 0.0

    def test_full(self):
        t = NarrativeTransition(
            from_beat_index=0,
            to_beat_index=1,
            transition_types=[NarrativeTransitionType.REVELATION, NarrativeTransitionType.TOPIC_SHIFT],
            transition_strength=0.85,
            signals={"emotion_delta": 0.3},
            evidence={"reason": "combined shift"},
        )
        assert NarrativeTransitionType.REVELATION in t.transition_types
        assert t.transition_strength == 0.85

    def test_serialize_roundtrip(self):
        t = NarrativeTransition(
            from_beat_index=0,
            to_beat_index=1,
            transition_types=[NarrativeTransitionType.EMOTION_ESCALATION],
            transition_strength=0.5,
        )
        raw = t.model_dump(mode="json")
        loaded = NarrativeTransition.model_validate(raw)
        assert loaded.from_beat_index == 0
        assert NarrativeTransitionType.EMOTION_ESCALATION in loaded.transition_types


class TestStoryArc:

    def test_minimal(self):
        arc = StoryArc(
            arc_index=0,
            start_beat_index=0,
            end_beat_index=5,
        )
        assert arc.arc_index == 0
        assert arc.start_beat_index == 0
        assert arc.end_beat_index == 5
        assert arc.beat_count == 0
        assert arc.importance == 0.0

    def test_full(self):
        arc = StoryArc(
            arc_index=0,
            label="Setup",
            arc_type="exposition",
            start_beat_index=0,
            end_beat_index=3,
            peak_beat_index=2,
            beat_count=4,
            importance=0.6,
            intensity_trend="rising",
            dominant_phase=StoryPhase.CONTEXT,
        )
        assert arc.label == "Setup"
        assert arc.peak_beat_index == 2
        assert arc.intensity_trend == "rising"
        assert arc.dominant_phase == StoryPhase.CONTEXT

    def test_serialize_roundtrip(self):
        arc = StoryArc(
            arc_index=0,
            start_beat_index=0,
            end_beat_index=5,
            peak_beat_index=3,
            beat_count=6,
            importance=0.5,
            dominant_phase=StoryPhase.CLIMAX,
        )
        raw = arc.model_dump(mode="json")
        loaded = StoryArc.model_validate(raw)
        assert loaded.dominant_phase == StoryPhase.CLIMAX
        assert loaded.beat_count == 6


class TestStoryProfile:

    def test_minimal(self):
        p = StoryProfile(video_id="v1")
        assert p.video_id == "v1"
        assert p.total_beats == 0
        assert p.overall_importance == 0.0

    def test_with_data(self):
        p = StoryProfile(
            video_id="v1",
            total_beats=10,
            total_arcs=2,
            overall_importance=0.85,
            peak_importance=0.92,
            average_importance=0.45,
            peak_beat_ids=["b1", "b2"],
            phase_distribution={"climax": 0.1, "context": 0.5, "resolution": 0.4},
            dominant_phase=StoryPhase.CONTEXT,
            has_narrative_arc=True,
            has_climax=True,
            narrative_complexity=0.5,
        )
        assert p.total_beats == 10
        assert p.has_narrative_arc is True
        assert p.has_climax is True


class TestStoryLayer:

    def test_minimal(self):
        layer = StoryLayer(video_id="v1")
        assert layer.video_id == "v1"
        assert layer.schema_version == 1
        assert layer.beats == []
        assert layer.arcs == []

    def test_with_beats(self):
        beat = StoryBeat(
            story_beat_id="b1",
            video_id="v1",
            beat_index=0,
            start=0.0,
            end=10.0,
        )
        layer = StoryLayer(
            video_id="v1",
            beats=[beat],
            total_beats=1,
        )
        assert len(layer.beats) == 1
        assert layer.total_beats == 1

    def test_schema_version_default(self):
        layer = StoryLayer(video_id="v1")
        assert layer.schema_version == 1

    def test_serialize_roundtrip(self):
        beats = [
            StoryBeat(
                story_beat_id=f"b{i}",
                video_id="v1",
                beat_index=i,
                start=i * 10.0,
                end=(i + 1) * 10.0,
                narrative_phase=StoryPhase.CONTEXT,
                importance=0.3,
            )
            for i in range(3)
        ]
        layer = StoryLayer(
            video_id="v1",
            beats=beats,
            total_beats=3,
        )
        raw = layer.model_dump(mode="json")
        loaded = StoryLayer.model_validate(raw)
        assert len(loaded.beats) == 3
        assert loaded.total_beats == 3


class TestStoryConfig:

    def test_defaults(self):
        config = StoryConfig()
        assert config.enabled is True
        assert config.min_beat_duration == 0.5
        assert config.max_beats == 200
        assert config.importance_emotion_weight == 0.25

    def test_custom(self):
        config = StoryConfig(
            min_beat_duration=1.0,
            max_beats=100,
            importance_emotion_weight=0.4,
            enable_arc_detection=False,
        )
        assert config.min_beat_duration == 1.0
        assert config.max_beats == 100
        assert config.importance_emotion_weight == 0.4
        assert config.enable_arc_detection is False

    def test_invalid(self):
        with pytest.raises(ValidationError):
            StoryConfig(min_beat_duration=-1.0)
        with pytest.raises(ValidationError):
            StoryConfig(importance_emotion_weight=2.0)
