"""
tests/test_speaker_models.py

Unit tests for the Speaker Intelligence models.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from services.speaker_intelligence.models import (
    SpeakerConfig,
    SpeakerLayer,
    SpeakerProfile,
    SpeakerRole,
    SpeakerTurn,
)
from services.video_intelligence_graph.models import TimeRange  # noqa: F401


class TestSpeakerRole:

    def test_values(self):
        assert SpeakerRole.HOST.value == "host"
        assert SpeakerRole.GUEST.value == "guest"
        assert SpeakerRole.NARRATOR.value == "narrator"
        assert SpeakerRole.INTERVIEWER.value == "interviewer"
        assert SpeakerRole.INTERVIEWEE.value == "interviewee"
        assert SpeakerRole.MONOLOGUE.value == "monologue"
        assert SpeakerRole.UNKNOWN.value == "unknown"

    def test_all_string_serializable(self):
        for role in SpeakerRole:
            assert isinstance(role.value, str)


class TestSpeakerTurn:

    def test_minimal(self):
        turn = SpeakerTurn(
            turn_id="t1",
            speaker_id="speaker_0",
            start=0.0,
            end=10.0,
        )
        assert turn.turn_id == "t1"
        assert turn.speaker_id == "speaker_0"
        assert turn.duration == 10.0
        assert turn.identification_confidence == 0.0
        assert turn.transcript_segment_ids == []

    def test_full(self):
        turn = SpeakerTurn(
            turn_id="v1_turn_0",
            speaker_id="speaker_0",
            start=5.0,
            end=15.0,
            identification_confidence=0.95,
            transcript_segment_ids=["seg_0", "seg_1"],
            transcript_excerpt="Hello world",
        )
        assert turn.duration == 10.0
        assert turn.identification_confidence == 0.95
        assert len(turn.transcript_segment_ids) == 2

    def test_negative_start_raises(self):
        with pytest.raises(ValidationError):
            SpeakerTurn(turn_id="t1", speaker_id="s0", start=-1.0, end=10.0)

    def test_confidence_range(self):
        with pytest.raises(ValidationError):
            SpeakerTurn(turn_id="t1", speaker_id="s0", start=0.0, end=10.0, identification_confidence=1.5)

    def test_serialize_roundtrip(self):
        turn = SpeakerTurn(
            turn_id="v1_turn_0",
            speaker_id="speaker_0",
            start=5.0,
            end=15.0,
            identification_confidence=0.9,
            transcript_segment_ids=["seg_0"],
            transcript_excerpt="test",
        )
        raw = turn.model_dump(mode="json")
        restored = SpeakerTurn.model_validate(raw)
        assert restored.turn_id == "v1_turn_0"
        assert restored.duration == 10.0
        assert restored.identification_confidence == 0.9


class TestSpeakerProfile:

    def test_minimal(self):
        profile = SpeakerProfile(speaker_id="speaker_0", canonical_id="speaker_0")
        assert profile.role == SpeakerRole.UNKNOWN
        assert profile.turns == []
        assert profile.total_duration == 0.0
        assert profile.turn_count == 0
        assert profile.speaking_percentage == 0.0
        assert profile.metadata == {}

    def test_with_turns(self):
        turns = [
            SpeakerTurn(turn_id="t1", speaker_id="speaker_0", start=0.0, end=5.0),
            SpeakerTurn(turn_id="t2", speaker_id="speaker_0", start=10.0, end=20.0),
        ]
        profile = SpeakerProfile(
            speaker_id="speaker_0",
            canonical_id="speaker_0",
            label="SPEAKER_00",
            role=SpeakerRole.HOST,
            identification_confidence=0.95,
            role_confidence=0.85,
            turns=turns,
            total_duration=15.0,
            turn_count=2,
            speaking_percentage=50.0,
            metadata={"color": "#FF0000"},
        )
        assert profile.label == "SPEAKER_00"
        assert profile.role == SpeakerRole.HOST
        assert profile.identification_confidence == 0.95
        assert profile.role_confidence == 0.85
        assert profile.total_duration == 15.0
        assert profile.metadata["color"] == "#FF0000"

    def test_confidence_range(self):
        with pytest.raises(ValidationError):
            SpeakerProfile(
                speaker_id="speaker_0", canonical_id="speaker_0",
                identification_confidence=-0.1,
            )

    def test_speaking_percentage_range(self):
        with pytest.raises(ValidationError):
            SpeakerProfile(
                speaker_id="speaker_0", canonical_id="speaker_0",
                speaking_percentage=150.0,
            )


class TestSpeakerLayer:

    def test_minimal(self):
        layer = SpeakerLayer(video_id="v1")
        assert layer.schema_version == 1
        assert layer.speakers == []
        assert layer.total_speakers == 0
        assert layer.all_turns == []
        assert layer.total_turns == 0
        assert layer.engine_version == "1.0"
        assert isinstance(layer.generated_at, datetime)

    def test_with_profiles(self):
        profile = SpeakerProfile(speaker_id="speaker_0", canonical_id="speaker_0")
        layer = SpeakerLayer(
            video_id="v1",
            speakers=[profile],
            total_speakers=1,
        )
        assert len(layer.speakers) == 1
        assert layer.total_speakers == 1

    def test_serialize_roundtrip(self):
        turn = SpeakerTurn(turn_id="t1", speaker_id="speaker_0", start=0.0, end=10.0)
        profile = SpeakerProfile(
            speaker_id="speaker_0", canonical_id="speaker_0",
            turns=[turn], total_duration=10.0, turn_count=1,
        )
        layer = SpeakerLayer(
            video_id="v1",
            speakers=[profile],
            total_speakers=1,
            all_turns=[turn],
            total_turns=1,
        )
        raw = layer.model_dump(mode="json")
        restored = SpeakerLayer.model_validate(raw)
        assert restored.video_id == "v1"
        assert restored.total_speakers == 1
        assert restored.total_turns == 1
        assert restored.speakers[0].speaker_id == "speaker_0"


class TestSpeakerConfig:

    def test_defaults(self):
        cfg = SpeakerConfig()
        assert cfg.enabled is True
        assert cfg.min_turn_duration == 0.3
        assert cfg.max_speakers == 20

    def test_custom(self):
        cfg = SpeakerConfig(enabled=False, min_turn_duration=1.0, max_speakers=5)
        assert cfg.enabled is False
        assert cfg.min_turn_duration == 1.0
        assert cfg.max_speakers == 5

    def test_invalid(self):
        with pytest.raises(ValidationError):
            SpeakerConfig(min_turn_duration=-1.0)
