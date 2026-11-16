"""
tests/test_speaker_engine.py

Unit tests for the Speaker Intelligence Engine.

Tests deterministic speaker profiling in isolation — no external
services, no network, no ML models.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from services.content_type_router.models import (
    ContentClassification,
    ContentProcessingProfile,
    ContentRoutingResult,
    ContentType,
    ProcessingPriority,
    TopicDetectionStrategy,
)
from services.speaker_intelligence.engine import (
    SpeakerIntelligenceEngine,
    _build_profiles,
    _build_turns_from_segments,
    _classify_roles,
    _derive_signal_weights,
    _extract_raw_speakers,
    _normalize_speaker_ids,
)
from services.speaker_intelligence.models import (
    SpeakerConfig,
    SpeakerLayer,
    SpeakerProfile,
    SpeakerRole,
    SpeakerTurn,
)
from services.video_intelligence_graph.models import (
    GraphMetadata,
    TimeRange,
    TranscriptLayer,
    TranscriptSegment,
    VideoBrain,
)


def _make_transcript_seg(
    text: str,
    start: float,
    end: float,
    speaker: str | None = None,
) -> TranscriptSegment:
    return TranscriptSegment(text=text, start=start, end=end, speaker=speaker)


def _make_transcript(segments: list[TranscriptSegment]) -> TranscriptLayer:
    return TranscriptLayer(segments=segments, full_text=" ".join(s.text for s in segments), word_count=len(segments))


def _make_brain(
    video_id: str = "v1",
    segs: list[TranscriptSegment] | None = None,
    primary_type: ContentType = ContentType.EDUCATIONAL,
    conversation_weight: float = 0.5,
    speaker_tracking_priority: ProcessingPriority = ProcessingPriority.MEDIUM,
    duration_seconds: float = 100.0,
) -> VideoBrain:
    profile = ContentProcessingProfile(
        conversation_weight=conversation_weight,
        speaker_tracking_priority=speaker_tracking_priority,
    )
    routing = ContentRoutingResult(
        video_id=video_id,
        classification=ContentClassification(primary_type=primary_type),
        processing_profile=profile,
    )
    metadata = GraphMetadata(
        video_id=video_id,
        duration_seconds=duration_seconds,
    )
    transcript = _make_transcript(segs or [])
    return VideoBrain(
        video_id=video_id,
        metadata=metadata,
        transcript=transcript,
        routing=routing,
    )


# ── Extract raw speakers ─────────────────────────────────────────────

class TestExtractRawSpeakers:

    def test_none(self):
        assert _extract_raw_speakers(None) == {}

    def test_no_speakers(self):
        segs = [
            _make_transcript_seg("hello", 0.0, 5.0, speaker=None),
            _make_transcript_seg("world", 5.0, 10.0, speaker=None),
        ]
        transcript = _make_transcript(segs)
        result = _extract_raw_speakers(transcript)
        assert result == {}

    def test_single_speaker(self):
        segs = [
            _make_transcript_seg("hello", 0.0, 5.0, speaker="SPEAKER_00"),
            _make_transcript_seg("world", 5.0, 10.0, speaker="SPEAKER_00"),
        ]
        transcript = _make_transcript(segs)
        result = _extract_raw_speakers(transcript)
        assert "SPEAKER_00" in result
        assert len(result["SPEAKER_00"]) == 2

    def test_multiple_speakers(self):
        segs = [
            _make_transcript_seg("hi", 0.0, 5.0, speaker="SPEAKER_00"),
            _make_transcript_seg("hello", 5.0, 10.0, speaker="SPEAKER_01"),
        ]
        transcript = _make_transcript(segs)
        result = _extract_raw_speakers(transcript)
        assert len(result) == 2
        assert "SPEAKER_00" in result
        assert "SPEAKER_01" in result


# ── Normalize IDs ────────────────────────────────────────────────────

class TestNormalizeSpeakerIds:

    def test_single(self):
        result = _normalize_speaker_ids({"SPEAKER_00": []})
        assert result == {"SPEAKER_00": "speaker_0"}

    def test_multiple(self):
        result = _normalize_speaker_ids({
            "SPEAKER_02": [],
            "SPEAKER_00": [],
            "SPEAKER_01": [],
        })
        assert result == {
            "SPEAKER_00": "speaker_0",
            "SPEAKER_01": "speaker_1",
            "SPEAKER_02": "speaker_2",
        }

    def test_stable_ordering(self):
        result_a = _normalize_speaker_ids({"SPEAKER_05": [], "SPEAKER_00": []})
        result_b = _normalize_speaker_ids({"SPEAKER_05": [], "SPEAKER_00": []})
        assert result_a == result_b


# ── Build turns ──────────────────────────────────────────────────────

class TestBuildTurns:

    def test_empty(self):
        assert _build_turns_from_segments([], {}, SpeakerConfig()) == []

    def test_merges_consecutive_same_speaker(self):
        segs = [
            _make_transcript_seg("hello", 0.0, 5.0, speaker="SPEAKER_00"),
            _make_transcript_seg("world", 5.0, 10.0, speaker="SPEAKER_00"),
        ]
        canonical = {"SPEAKER_00": "speaker_0"}
        turns = _build_turns_from_segments(segs, canonical, SpeakerConfig())
        assert len(turns) == 1
        assert turns[0].speaker_id == "speaker_0"
        assert turns[0].duration == 10.0
        assert len(turns[0].transcript_segment_ids) == 2

    def test_splits_different_speakers(self):
        segs = [
            _make_transcript_seg("hi", 0.0, 5.0, speaker="SPEAKER_00"),
            _make_transcript_seg("hello", 5.0, 10.0, speaker="SPEAKER_01"),
        ]
        canonical = {"SPEAKER_00": "speaker_0", "SPEAKER_01": "speaker_1"}
        turns = _build_turns_from_segments(segs, canonical, SpeakerConfig())
        assert len(turns) == 2

    def test_filters_below_min_duration(self):
        segs = [
            _make_transcript_seg("hi", 0.0, 0.2, speaker="SPEAKER_00"),
        ]
        canonical = {"SPEAKER_00": "speaker_0"}
        config = SpeakerConfig(min_turn_duration=0.5)
        turns = _build_turns_from_segments(segs, canonical, config)
        assert len(turns) == 0

    def test_ignores_no_speaker_segments(self):
        segs = [
            _make_transcript_seg("hello", 0.0, 5.0, speaker="SPEAKER_00"),
            _make_transcript_seg("(silence)", 5.0, 10.0, speaker=None),
            _make_transcript_seg("world", 10.0, 15.0, speaker="SPEAKER_00"),
        ]
        canonical = {"SPEAKER_00": "speaker_0"}
        turns = _build_turns_from_segments(segs, canonical, SpeakerConfig())
        assert len(turns) == 2  # two separate turns for SPEAKER_00


# ── Role classification ──────────────────────────────────────────────

class TestClassifyRoles:

    def _make_profile(self, speaker_id: str, duration: float) -> SpeakerProfile:
        return SpeakerProfile(
            speaker_id=speaker_id, canonical_id=speaker_id,
            total_duration=duration, turn_count=1,
        )

    def test_empty(self):
        _classify_roles([], ContentType.EDUCATIONAL, 0.5)
        # should not raise

    def test_single_speaker_is_monologue(self):
        profiles = [self._make_profile("speaker_0", 50.0)]
        _classify_roles(profiles, ContentType.EDUCATIONAL, 0.5)
        assert profiles[0].role == SpeakerRole.MONOLOGUE
        assert profiles[0].role_confidence == 0.95

    def test_interview_role_assignment(self):
        profiles = [
            self._make_profile("speaker_0", 60.0),
            self._make_profile("speaker_1", 20.0),
        ]
        _classify_roles(profiles, ContentType.INTERVIEW, 0.7)
        assert profiles[0].role == SpeakerRole.INTERVIEWER
        assert profiles[1].role == SpeakerRole.INTERVIEWEE

    def test_lecture_role_assignment(self):
        profiles = [
            self._make_profile("speaker_0", 80.0),
            self._make_profile("speaker_1", 10.0),
        ]
        _classify_roles(profiles, ContentType.LECTURE, 0.5)
        assert profiles[0].role == SpeakerRole.NARRATOR
        assert profiles[1].role == SpeakerRole.GUEST

    def test_conversational_host_guest(self):
        profiles = [
            self._make_profile("speaker_0", 50.0),
            self._make_profile("speaker_1", 30.0),
        ]
        _classify_roles(profiles, ContentType.PODCAST, 0.7)
        assert profiles[0].role == SpeakerRole.HOST
        assert profiles[1].role == SpeakerRole.GUEST

    def test_non_conversational_narrator_guest(self):
        profiles = [
            self._make_profile("speaker_0", 50.0),
            self._make_profile("speaker_1", 30.0),
        ]
        _classify_roles(profiles, ContentType.EDUCATIONAL, 0.3)
        assert profiles[0].role == SpeakerRole.NARRATOR
        assert profiles[1].role == SpeakerRole.GUEST


# ── Derive signal weights ────────────────────────────────────────────

class TestDeriveSignalWeights:

    def test_no_routing(self):
        brain = VideoBrain(video_id="v1")
        weights = _derive_signal_weights(brain)
        assert weights["conversation_weight"] == 0.5
        assert weights["speaker_tracking_priority"] == 0.5

    def test_with_routing(self):
        brain = _make_brain(conversation_weight=0.8,
                            speaker_tracking_priority=ProcessingPriority.HIGH)
        weights = _derive_signal_weights(brain)
        assert weights["conversation_weight"] == 0.8
        assert weights["speaker_tracking_priority"] == 1.0

    def test_low_priority(self):
        brain = _make_brain(speaker_tracking_priority=ProcessingPriority.LOW)
        weights = _derive_signal_weights(brain)
        assert weights["speaker_tracking_priority"] == 0.2


# ── Build profiles ───────────────────────────────────────────────────

class TestBuildProfiles:

    def test_single_speaker(self):
        turns = [SpeakerTurn(turn_id="t1", speaker_id="speaker_0", start=0.0, end=50.0)]
        canonical = {"SPEAKER_00": "speaker_0"}
        profiles = _build_profiles(turns, canonical, 100.0, ContentType.EDUCATIONAL, 0.5)
        assert len(profiles) == 1
        assert profiles[0].canonical_id == "speaker_0"
        assert profiles[0].total_duration == 50.0
        assert profiles[0].speaking_percentage == 50.0
        assert profiles[0].role == SpeakerRole.MONOLOGUE

    def test_multiple_speakers(self):
        turns = [
            SpeakerTurn(turn_id="t1", speaker_id="speaker_0", start=0.0, end=30.0),
            SpeakerTurn(turn_id="t2", speaker_id="speaker_1", start=30.0, end=60.0),
        ]
        canonical = {"SPEAKER_00": "speaker_0", "SPEAKER_01": "speaker_1"}
        profiles = _build_profiles(turns, canonical, 100.0, ContentType.PODCAST, 0.7)
        assert len(profiles) == 2
        assert profiles[0].speaker_id == "speaker_0"
        assert profiles[1].speaker_id == "speaker_1"


# ── Integration: engine end-to-end ───────────────────────────────────

class TestSpeakerIntelligenceEngine:

    def test_no_transcript(self):
        brain = VideoBrain(video_id="v1")
        engine = SpeakerIntelligenceEngine()
        layer = engine.profile(brain)
        assert layer.total_speakers == 0
        assert layer.total_turns == 0

    def test_no_speakers_in_transcript(self):
        segs = [
            _make_transcript_seg("hello", 0.0, 5.0),
            _make_transcript_seg("world", 5.0, 10.0),
        ]
        brain = _make_brain(segs=segs)
        engine = SpeakerIntelligenceEngine()
        layer = engine.profile(brain)
        assert layer.total_speakers == 0

    def test_single_speaker_profiles(self):
        segs = [
            _make_transcript_seg("hello", 0.0, 5.0, speaker="SPEAKER_00"),
            _make_transcript_seg("world", 5.0, 10.0, speaker="SPEAKER_00"),
        ]
        brain = _make_brain(segs=segs)
        engine = SpeakerIntelligenceEngine()
        layer = engine.profile(brain)
        assert layer.total_speakers == 1
        assert layer.speakers[0].canonical_id == "speaker_0"
        assert layer.speakers[0].role == SpeakerRole.MONOLOGUE
        assert layer.speakers[0].identification_confidence == 0.9

    def test_two_speakers_roles_assigned(self):
        segs = [
            _make_transcript_seg("welcome to the show", 0.0, 10.0, speaker="SPEAKER_00"),
            _make_transcript_seg("thank you for having me", 10.0, 20.0, speaker="SPEAKER_01"),
            _make_transcript_seg("let us discuss topic", 20.0, 30.0, speaker="SPEAKER_00"),
        ]
        brain = _make_brain(segs=segs, primary_type=ContentType.PODCAST, conversation_weight=0.8)
        engine = SpeakerIntelligenceEngine()
        layer = engine.profile(brain)
        assert layer.total_speakers == 2
        # Speaker 0 has more airtime -> HOST
        host = [s for s in layer.speakers if s.speaker_id == "speaker_0"][0]
        guest = [s for s in layer.speakers if s.speaker_id == "speaker_1"][0]
        assert host.role == SpeakerRole.HOST
        assert guest.role == SpeakerRole.GUEST
        assert host.role_confidence > 0
        assert guest.role_confidence > 0

    def test_turns_merge_consecutive(self):
        segs = [
            _make_transcript_seg("first", 0.0, 5.0, speaker="SPEAKER_00"),
            _make_transcript_seg("second", 5.0, 10.0, speaker="SPEAKER_00"),
            _make_transcript_seg("third", 10.0, 15.0, speaker="SPEAKER_01"),
        ]
        brain = _make_brain(segs=segs)
        engine = SpeakerIntelligenceEngine()
        layer = engine.profile(brain)
        assert layer.total_turns == 2  # merged first two, third separate
        assert len(layer.all_turns) == 2

    def test_canonical_id_normalization(self):
        segs = [
            _make_transcript_seg("hi", 0.0, 5.0, speaker="SPEAKER_05"),
            _make_transcript_seg("bye", 5.0, 10.0, speaker="SPEAKER_00"),
        ]
        brain = _make_brain(segs=segs)
        engine = SpeakerIntelligenceEngine()
        layer = engine.profile(brain)
        ids = sorted(s.speaker_id for s in layer.speakers)
        assert ids == ["speaker_0", "speaker_1"]

    def test_signal_weights_stored(self):
        segs = [
            _make_transcript_seg("hi", 0.0, 5.0, speaker="SPEAKER_00"),
        ]
        brain = _make_brain(segs=segs, conversation_weight=0.9)
        engine = SpeakerIntelligenceEngine()
        layer = engine.profile(brain)
        assert "conversation_weight" in layer.signal_weights
        assert layer.signal_weights["conversation_weight"] == 0.9

    def test_generated_at_set(self):
        segs = [
            _make_transcript_seg("test", 0.0, 5.0, speaker="SPEAKER_00"),
        ]
        brain = _make_brain(segs=segs)
        engine = SpeakerIntelligenceEngine()
        layer = engine.profile(brain)
        assert isinstance(layer.generated_at, datetime)
        assert layer.generated_at.tzinfo is not None

    def test_elapsed_seconds_set(self):
        segs = [
            _make_transcript_seg("test", 0.0, 5.0, speaker="SPEAKER_00"),
        ]
        brain = _make_brain(segs=segs)
        engine = SpeakerIntelligenceEngine()
        layer = engine.profile(brain)
        assert layer.elapsed_seconds is not None
        assert layer.elapsed_seconds >= 0.0

    def test_interview_role_assignment(self):
        segs = [
            _make_transcript_seg("tell me about yourself", 0.0, 10.0, speaker="SPEAKER_00"),
            _make_transcript_seg("I am a software engineer", 10.0, 25.0, speaker="SPEAKER_01"),
            _make_transcript_seg("interesting, tell me more", 25.0, 30.0, speaker="SPEAKER_00"),
        ]
        brain = _make_brain(segs=segs, primary_type=ContentType.INTERVIEW, conversation_weight=0.7)
        engine = SpeakerIntelligenceEngine()
        layer = engine.profile(brain)
        host = [s for s in layer.speakers if s.speaker_id == "speaker_0"][0]
        guest = [s for s in layer.speakers if s.speaker_id == "speaker_1"][0]
        assert host.role == SpeakerRole.INTERVIEWER
        assert guest.role == SpeakerRole.INTERVIEWEE

    def test_profile_metadata_is_extensible(self):
        segs = [
            _make_transcript_seg("hi", 0.0, 5.0, speaker="SPEAKER_00"),
        ]
        brain = _make_brain(segs=segs)
        engine = SpeakerIntelligenceEngine()
        layer = engine.profile(brain)
        # metadata is empty by default but present (extensible dict)
        assert isinstance(layer.speakers[0].metadata, dict)

    def test_speaker_turns_have_transcript_excerpts(self):
        segs = [
            _make_transcript_seg("hello world", 0.0, 5.0, speaker="SPEAKER_00"),
            _make_transcript_seg("how are you", 5.0, 10.0, speaker="SPEAKER_00"),
        ]
        brain = _make_brain(segs=segs)
        engine = SpeakerIntelligenceEngine()
        layer = engine.profile(brain)
        assert len(layer.all_turns) == 1
        assert "hello" in layer.all_turns[0].transcript_excerpt
