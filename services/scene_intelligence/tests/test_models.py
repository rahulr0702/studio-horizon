"""
tests/test_scene_models.py

Unit tests for the Scene Intelligence models.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from services.scene_intelligence.models import (
    SceneConfig,
    SceneLayer,
    SceneProfile,
    SceneSegment,
    SceneTransition,
    SceneType,
)
from services.video_intelligence_graph.models import TimeRange  # noqa: F401


class TestSceneType:

    def test_values(self):
        assert SceneType.TALKING_HEAD.value == "talking_head"
        assert SceneType.INTERVIEW.value == "interview"
        assert SceneType.ZOOM_CALL.value == "zoom_call"
        assert SceneType.PRESENTATION.value == "presentation"
        assert SceneType.SLIDES.value == "slides"
        assert SceneType.SCREEN_RECORDING.value == "screen_recording"
        assert SceneType.CODE_EDITOR.value == "code_editor"
        assert SceneType.GAMEPLAY.value == "gameplay"
        assert SceneType.PRODUCT_DEMO.value == "product_demo"
        assert SceneType.WHITEBOARD.value == "whiteboard"
        assert SceneType.ANIMATION.value == "animation"
        assert SceneType.DOCUMENTARY_FOOTAGE.value == "documentary_footage"
        assert SceneType.OUTDOOR.value == "outdoor"
        assert SceneType.INDOOR.value == "indoor"
        assert SceneType.B_ROLL.value == "b_roll"
        assert SceneType.REACTION.value == "reaction"
        assert SceneType.SPLIT_SCREEN.value == "split_screen"
        assert SceneType.MULTI_CAMERA.value == "multi_camera"
        assert SceneType.PICTURE_IN_PICTURE.value == "picture_in_picture"
        assert SceneType.TITLE_CARD.value == "title_card"
        assert SceneType.TRANSITION.value == "transition"
        assert SceneType.UNKNOWN.value == "unknown"

    def test_all_string_serializable(self):
        for st in SceneType:
            assert isinstance(st.value, str)


class TestSceneTransition:

    def test_minimal(self):
        t = SceneTransition(time=5.0, transition_type="cut")
        assert t.time == 5.0
        assert t.strength == 0.5
        assert t.confidence == 0.5

    def test_full(self):
        t = SceneTransition(
            time=10.0, transition_type="fade",
            strength=0.8, confidence=0.9,
        )
        assert t.transition_type == "fade"
        assert t.strength == 0.8
        assert t.confidence == 0.9

    def test_validation(self):
        with pytest.raises(ValidationError):
            SceneTransition(time=-1.0, transition_type="cut")


class TestSceneSegment:

    def test_minimal(self):
        seg = SceneSegment(
            scene_id="s1",
            video_id="v1",
            scene_index=0,
            start=0.0,
            end=10.0,
        )
        assert seg.scene_type == SceneType.UNKNOWN
        assert seg.confidence == 0.0
        assert seg.segment_ids == []
        assert seg.topic_ids == []
        assert seg.speaker_ids == []
        assert seg.duration == 10.0

    def test_full(self):
        seg = SceneSegment(
            scene_id="v1_scene_0",
            video_id="v1",
            scene_index=0,
            scene_type=SceneType.INTERVIEW,
            start=0.0,
            end=120.0,
            confidence=0.85,
            dominant_visual_context="Interview",
            visual_complexity=0.55,
            detected_transitions=[
                SceneTransition(time=60.0, transition_type="dissolve"),
            ],
            segment_ids=["seg_0", "seg_1"],
            topic_ids=["t1"],
            speaker_ids=["speaker_0", "speaker_1"],
            metadata={"content_type": "interview"},
        )
        assert seg.duration == 120.0
        assert seg.dominant_visual_context == "Interview"
        assert len(seg.detected_transitions) == 1
        assert len(seg.speaker_ids) == 2

    def test_negative_start_raises(self):
        with pytest.raises(ValidationError):
            SceneSegment(
                scene_id="s1", video_id="v1",
                scene_index=0, start=-1.0, end=10.0,
            )

    def test_negative_scene_index_raises(self):
        with pytest.raises(ValidationError):
            SceneSegment(
                scene_id="s1", video_id="v1",
                scene_index=-1, start=0.0, end=10.0,
            )

    def test_confidence_range(self):
        with pytest.raises(ValidationError):
            SceneSegment(
                scene_id="s1", video_id="v1",
                scene_index=0, start=0.0, end=10.0,
                confidence=1.5,
            )

    def test_serialize_roundtrip(self):
        seg = SceneSegment(
            scene_id="v1_scene_0", video_id="v1",
            scene_index=0, scene_type=SceneType.TALKING_HEAD,
            start=0.0, end=30.0, confidence=0.8,
        )
        raw = seg.model_dump(mode="json")
        restored = SceneSegment.model_validate(raw)
        assert restored.scene_id == "v1_scene_0"
        assert restored.scene_type == SceneType.TALKING_HEAD
        assert restored.duration == 30.0


class TestSceneProfile:

    def test_minimal(self):
        p = SceneProfile(scene_type=SceneType.TALKING_HEAD)
        assert p.count == 0
        assert p.total_duration == 0.0
        assert p.scene_ids == []

    def test_with_data(self):
        p = SceneProfile(
            scene_type=SceneType.GAMEPLAY,
            count=3,
            total_duration=150.0,
            average_confidence=0.75,
            scene_ids=["s1", "s2", "s3"],
        )
        assert p.count == 3
        assert p.total_duration == 150.0
        assert p.average_confidence == 0.75


class TestSceneLayer:

    def test_minimal(self):
        layer = SceneLayer(video_id="v1")
        assert layer.schema_version == 1
        assert layer.scenes == []
        assert layer.total_scenes == 0
        assert layer.has_scene_changes is False
        assert layer.engine_version == "1.0"
        assert isinstance(layer.generated_at, datetime)

    def test_with_scenes(self):
        seg = SceneSegment(
            scene_id="s1", video_id="v1",
            scene_index=0, start=0.0, end=10.0,
        )
        layer = SceneLayer(
            video_id="v1",
            scenes=[seg],
            timeline=[seg],
            total_scenes=1,
            has_scene_changes=False,
        )
        assert len(layer.scenes) == 1
        assert layer.total_scenes == 1

    def test_schema_version_default(self):
        layer = SceneLayer(video_id="v1")
        assert layer.schema_version == 1

    def test_serialize_roundtrip(self):
        seg = SceneSegment(
            scene_id="v1_scene_0", video_id="v1",
            scene_index=0, start=0.0, end=10.0,
        )
        layer = SceneLayer(
            video_id="v1",
            scenes=[seg],
            timeline=[seg],
            total_scenes=1,
            signal_weights={"scene_weight": 0.5},
        )
        raw = layer.model_dump(mode="json")
        restored = SceneLayer.model_validate(raw)
        assert restored.video_id == "v1"
        assert restored.total_scenes == 1
        assert restored.scenes[0].scene_id == "v1_scene_0"


class TestSceneConfig:

    def test_defaults(self):
        cfg = SceneConfig()
        assert cfg.enabled is True
        assert cfg.min_scene_duration == 1.0
        assert cfg.max_scenes == 100
        assert cfg.enable_transition_detection is True

    def test_custom(self):
        cfg = SceneConfig(
            enabled=False,
            min_scene_duration=2.5,
            max_scenes=50,
            enable_transition_detection=False,
        )
        assert cfg.enabled is False
        assert cfg.min_scene_duration == 2.5
        assert cfg.max_scenes == 50
        assert cfg.enable_transition_detection is False

    def test_invalid(self):
        with pytest.raises(ValidationError):
            SceneConfig(min_scene_duration=-1.0)
        with pytest.raises(ValidationError):
            SceneConfig(max_scenes=-1)
