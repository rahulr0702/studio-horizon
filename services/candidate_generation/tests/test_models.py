"""
tests/test_cg_models.py

Unit tests for the Candidate Generation domain models.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from services.candidate_generation.models import (
    CandidateClip,
    CandidateGenerationLayer,
    GenerationConfig,
    GenerationProfile,
    GenerationStrategyType,
    StrategySummary,
)


class TestGenerationStrategyType:

    def test_values(self):
        assert GenerationStrategyType.STORY_HOOK.value == "story_hook"
        assert GenerationStrategyType.STORY_CLIMAX.value == "story_climax"
        assert GenerationStrategyType.EMOTION_PEAK.value == "emotion_peak"
        assert GenerationStrategyType.TOPIC_CHANGE.value == "topic_change"
        assert GenerationStrategyType.SPEAKER_DEBATE.value == "speaker_debate"
        assert GenerationStrategyType.SCENE_VISUAL_CHANGE.value == "scene_visual_change"
        assert GenerationStrategyType.HYBRID_CLIMAX_MULTI_SPEAKER.value == "hybrid_climax_multi_speaker"

    def test_all_string_serializable(self):
        for st in GenerationStrategyType:
            assert isinstance(st.value, str)


class TestCandidateClip:

    def test_minimal(self):
        clip = CandidateClip(
            candidate_id="c1",
            video_id="v1",
            start_time=0.0,
            end_time=10.0,
        )
        assert clip.candidate_id == "c1"
        assert clip.video_id == "v1"
        assert clip.start_time == 0.0
        assert clip.end_time == 10.0
        assert clip.duration == 10.0
        assert clip.generation_strategies_used == []
        assert clip.generation_confidence == 0.0

    def test_full(self):
        clip = CandidateClip(
            candidate_id="c1",
            video_id="v1",
            start_time=0.0,
            end_time=10.0,
            referenced_segment_ids=["seg_0", "seg_1"],
            referenced_story_beat_ids=["b0"],
            referenced_topic_ids=["t0"],
            referenced_speaker_ids=["spk_1"],
            referenced_scene_ids=["s0"],
            referenced_emotion_segment_ids=["em0"],
            generation_strategies_used=["story_hook", "emotion_peak"],
            generation_reason="Hook beat with emotional peak",
            supporting_evidence={"importance": 0.8, "emotion": 0.7},
            generation_confidence=0.75,
            metadata={"source": "custom"},
        )
        assert len(clip.referenced_segment_ids) == 2
        assert "story_hook" in clip.generation_strategies_used
        assert clip.generation_confidence == 0.75

    def test_negative_start_raises(self):
        with pytest.raises(ValidationError):
            CandidateClip(
                candidate_id="c1", video_id="v1",
                start_time=-1.0, end_time=10.0,
            )

    def test_confidence_range(self):
        with pytest.raises(ValidationError):
            CandidateClip(
                candidate_id="c1", video_id="v1",
                start_time=0.0, end_time=10.0,
                generation_confidence=1.5,
            )

    def test_serialize_roundtrip(self):
        clip = CandidateClip(
            candidate_id="c1", video_id="v1",
            start_time=0.0, end_time=10.0,
            generation_strategies_used=["story_climax"],
            generation_reason="Test",
            generation_confidence=0.8,
        )
        raw = clip.model_dump(mode="json")
        loaded = CandidateClip.model_validate(raw)
        assert loaded.candidate_id == "c1"
        assert loaded.generation_confidence == 0.8


class TestStrategySummary:

    def test_minimal(self):
        s = StrategySummary(strategy_type=GenerationStrategyType.STORY_HOOK)
        assert s.strategy_type == GenerationStrategyType.STORY_HOOK
        assert s.candidates_generated == 0

    def test_full(self):
        s = StrategySummary(
            strategy_type=GenerationStrategyType.EMOTION_PEAK,
            candidates_generated=5,
            explanation="5 emotional peaks found",
            signal_contributions={"emotion_intensity": 0.8},
        )
        assert s.candidates_generated == 5


class TestGenerationProfile:

    def test_minimal(self):
        p = GenerationProfile(video_id="v1")
        assert p.video_id == "v1"
        assert p.total_candidates == 0
        assert p.has_candidates is False

    def test_with_data(self):
        p = GenerationProfile(
            video_id="v1",
            total_candidates=10,
            strategies_used=["story_hook", "emotion_peak"],
            total_duration_seconds=120.0,
            average_candidate_duration=12.0,
            temporal_coverage_ratio=0.5,
            unique_segments_referenced=8,
            has_candidates=True,
        )
        assert p.total_candidates == 10
        assert p.has_candidates is True


class TestCandidateGenerationLayer:

    def test_minimal(self):
        layer = CandidateGenerationLayer(video_id="v1")
        assert layer.video_id == "v1"
        assert layer.schema_version == 1
        assert layer.candidates == []
        assert layer.total_candidates == 0

    def test_with_candidates(self):
        clip = CandidateClip(
            candidate_id="c1", video_id="v1",
            start_time=0.0, end_time=10.0,
        )
        layer = CandidateGenerationLayer(
            video_id="v1",
            candidates=[clip],
            total_candidates=1,
        )
        assert len(layer.candidates) == 1
        assert layer.total_candidates == 1

    def test_serialize_roundtrip(self):
        clips = [
            CandidateClip(
                candidate_id=f"c{i}", video_id="v1",
                start_time=i * 10.0, end_time=(i + 1) * 10.0,
                generation_strategies_used=["story_hook"],
            )
            for i in range(3)
        ]
        layer = CandidateGenerationLayer(
            video_id="v1",
            candidates=clips,
            total_candidates=3,
        )
        raw = layer.model_dump(mode="json")
        loaded = CandidateGenerationLayer.model_validate(raw)
        assert len(loaded.candidates) == 3
        assert loaded.total_candidates == 3

    def test_schema_version_default(self):
        layer = CandidateGenerationLayer(video_id="v1")
        assert layer.schema_version == 1


class TestGenerationConfig:

    def test_defaults(self):
        config = GenerationConfig()
        assert config.enabled is True
        assert config.min_candidate_duration == 1.0
        assert config.max_candidates_total == 100

    def test_custom(self):
        config = GenerationConfig(
            min_candidate_duration=2.0,
            max_candidates_total=50,
            enable_story_strategy=False,
            enable_hybrid_strategy=False,
            story_importance_threshold=0.5,
        )
        assert config.min_candidate_duration == 2.0
        assert config.max_candidates_total == 50
        assert config.enable_story_strategy is False
        assert config.enable_hybrid_strategy is False

    def test_invalid(self):
        with pytest.raises(ValidationError):
            GenerationConfig(min_candidate_duration=-1.0)
        with pytest.raises(ValidationError):
            GenerationConfig(max_candidates_total=0)
