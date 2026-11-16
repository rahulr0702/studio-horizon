"""
tests/test_emotion_models.py

Unit tests for the Emotion Intelligence models.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from services.emotion_intelligence.models import (
    EmotionConfig,
    EmotionLayer,
    EmotionProfile,
    EmotionSegment,
    EnergyState,
)
from services.video_intelligence_graph.models import TimeRange  # noqa: F401


class TestEnergyState:

    def test_values(self):
        assert EnergyState.CALM.value == "calm"
        assert EnergyState.NEUTRAL.value == "neutral"
        assert EnergyState.REFLECTIVE.value == "reflective"
        assert EnergyState.ENGAGED.value == "engaged"
        assert EnergyState.EXCITED.value == "excited"
        assert EnergyState.SUSPENSEFUL.value == "suspenseful"
        assert EnergyState.INTENSE.value == "intense"
        assert EnergyState.DRAMATIC.value == "dramatic"
        assert EnergyState.HUMOROUS.value == "humorous"
        assert EnergyState.CELEBRATORY.value == "celebratory"
        assert EnergyState.UNKNOWN.value == "unknown"

    def test_all_string_serializable(self):
        for es in EnergyState:
            assert isinstance(es.value, str)


class TestEmotionSegment:

    def test_minimal(self):
        seg = EmotionSegment(
            emotion_segment_id="e1",
            video_id="v1",
            segment_index=0,
            start=0.0,
            end=10.0,
        )
        assert seg.dominant_energy_state == EnergyState.UNKNOWN
        assert seg.emotional_intensity == 0.0
        assert seg.segment_id == ""
        assert seg.speaker_ids == []
        assert seg.supporting_evidence == {}
        assert seg.duration == 10.0

    def test_full(self):
        seg = EmotionSegment(
            emotion_segment_id="v1_emotion_0",
            video_id="v1",
            segment_index=0,
            segment_id="seg_0",
            speaker_ids=["speaker_0", "speaker_1"],
            topic_ids=["t1"],
            start=0.0,
            end=30.0,
            emotional_intensity=0.75,
            dominant_energy_state=EnergyState.INTENSE,
            energy_state_progression=[EnergyState.ENGAGED, EnergyState.INTENSE],
            confidence=0.85,
            supporting_evidence={"prosody_contribution": 0.2},
            metadata={"custom": "value"},
        )
        assert seg.emotional_intensity == 0.75
        assert seg.duration == 30.0
        assert len(seg.energy_state_progression) == 2
        assert seg.confidence == 0.85

    def test_negative_start_raises(self):
        with pytest.raises(ValidationError):
            EmotionSegment(
                emotion_segment_id="e1", video_id="v1",
                segment_index=0, start=-1.0, end=10.0,
            )

    def test_negative_segment_index_raises(self):
        with pytest.raises(ValidationError):
            EmotionSegment(
                emotion_segment_id="e1", video_id="v1",
                segment_index=-1, start=0.0, end=10.0,
            )

    def test_intensity_range(self):
        with pytest.raises(ValidationError):
            EmotionSegment(
                emotion_segment_id="e1", video_id="v1",
                segment_index=0, start=0.0, end=10.0,
                emotional_intensity=1.5,
            )

    def test_confidence_range(self):
        with pytest.raises(ValidationError):
            EmotionSegment(
                emotion_segment_id="e1", video_id="v1",
                segment_index=0, start=0.0, end=10.0,
                confidence=1.5,
            )

    def test_serialize_roundtrip(self):
        seg = EmotionSegment(
            emotion_segment_id="v1_emotion_0", video_id="v1",
            segment_index=0, start=0.0, end=20.0,
            emotional_intensity=0.6, dominant_energy_state=EnergyState.EXCITED,
            confidence=0.7,
        )
        raw = seg.model_dump(mode="json")
        restored = EmotionSegment.model_validate(raw)
        assert restored.emotion_segment_id == "v1_emotion_0"
        assert restored.emotional_intensity == 0.6
        assert restored.dominant_energy_state == EnergyState.EXCITED
        assert restored.duration == 20.0


class TestEmotionProfile:

    def test_minimal(self):
        p = EmotionProfile(video_id="v1")
        assert p.overall_intensity == 0.0
        assert p.peak_intensity == 0.0
        assert p.average_intensity == 0.0
        assert p.segment_count == 0
        assert p.has_intensity_variation is False
        assert p.dominant_energy_distribution == {}

    def test_with_data(self):
        p = EmotionProfile(
            video_id="v1",
            overall_intensity=0.85,
            peak_intensity=0.95,
            average_intensity=0.55,
            intensity_std=0.2,
            peak_segment_ids=["seg_2"],
            intensity_range_min=0.2,
            intensity_range_max=0.95,
            dominant_energy_distribution={"neutral": 0.5, "excited": 0.3, "intense": 0.2},
            segment_count=10,
            has_intensity_variation=True,
        )
        assert p.peak_intensity == 0.95
        assert p.average_intensity == 0.55
        assert len(p.peak_segment_ids) == 1
        assert p.dominant_energy_distribution["neutral"] == 0.5


class TestEmotionLayer:

    def test_minimal(self):
        layer = EmotionLayer(video_id="v1")
        assert layer.schema_version == 1
        assert layer.segments == []
        assert layer.total_segments == 0
        # Profile video_id is set independently from layer video_id
        assert layer.profile.video_id == ""
        assert layer.engine_version == "1.0"
        assert isinstance(layer.generated_at, datetime)

    def test_with_segments(self):
        seg = EmotionSegment(
            emotion_segment_id="e1", video_id="v1",
            segment_index=0, start=0.0, end=10.0,
            emotional_intensity=0.5,
        )
        profile = EmotionProfile(video_id="v1", overall_intensity=0.5, peak_intensity=0.5, average_intensity=0.5, segment_count=1)
        layer = EmotionLayer(
            video_id="v1",
            segments=[seg],
            timeline=[seg],
            profile=profile,
            total_segments=1,
        )
        assert len(layer.segments) == 1
        assert layer.total_segments == 1
        assert layer.profile.overall_intensity == 0.5

    def test_schema_version_default(self):
        layer = EmotionLayer(video_id="v1")
        assert layer.schema_version == 1

    def test_serialize_roundtrip(self):
        seg = EmotionSegment(
            emotion_segment_id="e1", video_id="v1",
            segment_index=0, start=0.0, end=10.0,
        )
        profile = EmotionProfile(video_id="v1")
        layer = EmotionLayer(
            video_id="v1",
            segments=[seg],
            timeline=[seg],
            profile=profile,
            total_segments=1,
            signal_weights={"emotion_weight": 0.5},
        )
        raw = layer.model_dump(mode="json")
        restored = EmotionLayer.model_validate(raw)
        assert restored.video_id == "v1"
        assert restored.total_segments == 1
        assert len(restored.segments) == 1


class TestEmotionConfig:

    def test_defaults(self):
        cfg = EmotionConfig()
        assert cfg.enabled is True
        assert cfg.min_segment_duration == 0.5
        assert cfg.max_segments == 200
        assert cfg.intensity_boost_multiplier == 1.0
        assert cfg.prosody_weight == 0.4
        assert cfg.audio_event_weight == 0.3
        assert cfg.content_baseline_weight == 0.3

    def test_custom(self):
        cfg = EmotionConfig(
            enabled=False,
            min_segment_duration=1.0,
            max_segments=50,
            intensity_boost_multiplier=1.2,
            prosody_weight=0.5,
            audio_event_weight=0.2,
            content_baseline_weight=0.3,
        )
        assert cfg.enabled is False
        assert cfg.min_segment_duration == 1.0
        assert cfg.max_segments == 50

    def test_invalid(self):
        with pytest.raises(ValidationError):
            EmotionConfig(min_segment_duration=-1.0)
        with pytest.raises(ValidationError):
            EmotionConfig(max_segments=-1)
        with pytest.raises(ValidationError):
            EmotionConfig(intensity_boost_multiplier=-0.1)
        with pytest.raises(ValidationError):
            EmotionConfig(prosody_weight=1.5)
