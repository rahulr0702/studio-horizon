"""
tests/test_emotion_engine.py

Unit tests for the Emotion Intelligence Engine.

Tests deterministic emotional energy estimation in isolation — no
external services, no network, no ML models.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from services.content_type_router.models import (
    ContentClassification,
    ContentProcessingProfile,
    ContentRoutingResult,
    ContentType,
)
from services.emotion_intelligence.engine import (
    EmotionIntelligenceEngine,
    _build_profile,
    _collect_segments,
    _compute_audio_event_contribution,
    _compute_narrative_position_modulator,
    _compute_prosody_contribution,
    _compute_scene_contribution,
    _compute_speaker_contribution,
    _determine_energy_state,
    _get_content_baseline,
    _get_segment_times,
    _get_speaker_ids_for_segment,
    CONTENT_INTENSITY_BASELINE,
)
from services.emotion_intelligence.models import (
    EmotionConfig,
    EmotionLayer,
    EmotionProfile,
    EmotionSegment,
    EnergyState,
)
from services.scene_intelligence.models import (
    SceneLayer,
    SceneSegment,
    SceneType,
)
from services.speaker_intelligence.models import (
    SpeakerLayer,
    SpeakerProfile,
    SpeakerTurn,
)
from services.video_intelligence_graph.models import (
    AudioEvent,
    GraphMetadata,
    ProsodyPoint,
    TimeRange,
    TranscriptLayer,
    TranscriptSegment,
    VideoBrain,
)
from services.segment_intelligence.models import (
    SegmentLayer,
    SemanticSegment,
    SegmentType,
)


def _make_semantic_seg(
    segment_id: str = "seg_0",
    start: float = 0.0,
    end: float = 10.0,
    speaker: str | None = None,
) -> SemanticSegment:
    return SemanticSegment(
        segment_id=segment_id,
        video_id="v1",
        segment_index=0,
        segment_type=SegmentType.SCENE,
        time_range=TimeRange(start=start, end=end),
        speaker=speaker,
    )


def _make_seg_layer(segments: list[SemanticSegment]) -> SegmentLayer:
    return SegmentLayer(
        video_id="v1",
        segments=segments,
        total_segments=len(segments),
        engine_version="1.0",
    )


def _make_prosody(
    time: float,
    pitch: float | None = None,
    energy: float | None = None,
    rate: float | None = None,
) -> ProsodyPoint:
    return ProsodyPoint(time=time, pitch_hz=pitch, energy_db=energy, speaking_rate_wps=rate)


def _make_brain(
    video_id: str = "v1",
    seg_layer: SegmentLayer | None = None,
    prosody_points: list[ProsodyPoint] | None = None,
    audio_events: list[AudioEvent] | None = None,
    speaker_layer: SpeakerLayer | None = None,
    scene_layer: SceneLayer | None = None,
    primary_type: ContentType = ContentType.EDUCATIONAL,
    emotion_weight: float = 0.3,
    duration_seconds: float = 100.0,
    feature_status: str = "completed",
) -> VideoBrain:
    profile = ContentProcessingProfile(
        emotion_weight=emotion_weight,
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
    from services.video_intelligence_graph.models import FeatureLayer
    features = FeatureLayer(
        analysis_status=feature_status,
        prosody=prosody_points or [],
        audio_events=audio_events or [],
    )
    return VideoBrain(
        video_id=video_id,
        metadata=metadata,
        features=features,
        routing=routing,
        segments=seg_layer,
        speakers=speaker_layer,
        scenes=scene_layer,
    )


# ── _get_segment_times ───────────────────────────────────────────────

class TestGetSegmentTimes:

    def test_from_semantic_segment(self):
        seg = _make_semantic_seg(start=5.0, end=15.0)
        s, e = _get_segment_times(seg)
        assert s == 5.0
        assert e == 15.0

    def test_fallback_to_float_attrs(self):
        seg = type("Obj", (), {"start": 1.0, "end": 3.0})()
        s, e = _get_segment_times(seg)
        assert s == 1.0
        assert e == 3.0


# ── _collect_segments ────────────────────────────────────────────────

class TestCollectSegments:

    def test_no_segments(self):
        brain = VideoBrain(video_id="v1")
        assert _collect_segments(brain) == []

    def test_from_segment_layer(self):
        segs = [_make_semantic_seg("s1", 0.0, 10.0)]
        brain = _make_brain(seg_layer=_make_seg_layer(segs))
        result = _collect_segments(brain)
        assert len(result) == 1


# ── _get_content_baseline ────────────────────────────────────────────

class TestGetContentBaseline:

    def test_known_type(self):
        assert _get_content_baseline(ContentType.CODING) == 0.10
        assert _get_content_baseline(ContentType.GAMING) == 0.55
        assert _get_content_baseline(ContentType.REACTION) == 0.60
        assert _get_content_baseline(ContentType.MUSIC) == 0.70

    def test_unknown_type(self):
        assert _get_content_baseline(None) == 0.30

    def test_all_types_have_baselines(self):
        for ct in ContentType:
            baseline = _get_content_baseline(ct)
            assert 0.0 <= baseline <= 1.0


# ── _compute_prosody_contribution ────────────────────────────────────

class TestComputeProsodyContribution:

    def test_no_prosody_points(self):
        assert _compute_prosody_contribution([], 0.0, 10.0) == 0.0

    def test_single_point(self):
        pts = [_make_prosody(5.0, pitch=150.0, energy=-20.0, rate=3.0)]
        assert _compute_prosody_contribution(pts, 0.0, 10.0) == 0.0

    def test_low_variation(self):
        pts = [
            _make_prosody(1.0, pitch=120.0, energy=-30.0, rate=2.0),
            _make_prosody(5.0, pitch=125.0, energy=-28.0, rate=2.5),
            _make_prosody(9.0, pitch=122.0, energy=-29.0, rate=2.2),
        ]
        contrib = _compute_prosody_contribution(pts, 0.0, 10.0)
        assert contrib > 0.0
        assert contrib <= 0.3

    def test_high_variation(self):
        pts = [
            _make_prosody(1.0, pitch=100.0, energy=-40.0, rate=1.0),
            _make_prosody(3.0, pitch=200.0, energy=-10.0, rate=4.0),
            _make_prosody(5.0, pitch=180.0, energy=-15.0, rate=3.5),
            _make_prosody(7.0, pitch=250.0, energy=-5.0, rate=5.0),
            _make_prosody(9.0, pitch=220.0, energy=-8.0, rate=4.5),
        ]
        contrib = _compute_prosody_contribution(pts, 0.0, 10.0)
        assert contrib > 0.05
        assert contrib <= 0.3

    def test_out_of_range_points_ignored(self):
        pts = [
            _make_prosody(15.0, pitch=120.0, energy=-30.0, rate=2.0),
            _make_prosody(25.0, pitch=125.0, energy=-28.0, rate=2.5),
        ]
        contrib = _compute_prosody_contribution(pts, 0.0, 10.0)
        assert contrib == 0.0


# ── _compute_audio_event_contribution ───────────────────────────────

class TestComputeAudioEventContribution:

    def test_no_events(self):
        contrib, types = _compute_audio_event_contribution([], 0.0, 10.0)
        assert contrib == 0.0
        assert types == set()

    def test_laughter(self):
        events = [AudioEvent(event_type="laughter", start=2.0, end=5.0, confidence=0.9)]
        contrib, types = _compute_audio_event_contribution(events, 0.0, 10.0)
        assert types == {"laughter"}
        assert contrib > 0.0

    def test_applause(self):
        events = [AudioEvent(event_type="applause", start=8.0, end=10.0, confidence=1.0)]
        contrib, types = _compute_audio_event_contribution(events, 0.0, 10.0)
        assert "applause" in types
        assert contrib == 0.20

    def test_silence(self):
        events = [AudioEvent(event_type="silence", start=3.0, end=8.0, confidence=0.8)]
        contrib, types = _compute_audio_event_contribution(events, 0.0, 10.0)
        assert contrib == pytest.approx(-0.04, rel=1e-3)  # -0.05 * 0.8

    def test_music(self):
        events = [AudioEvent(event_type="music", start=0.0, end=10.0, confidence=0.7)]
        contrib, types = _compute_audio_event_contribution(events, 0.0, 10.0)
        assert contrib == pytest.approx(0.07, rel=1e-3)  # 0.10 * 0.7

    def test_out_of_range(self):
        events = [AudioEvent(event_type="laughter", start=15.0, end=20.0, confidence=1.0)]
        contrib, types = _compute_audio_event_contribution(events, 0.0, 10.0)
        assert contrib == 0.0
        assert types == set()


# ── _compute_speaker_contribution ────────────────────────────────────

class TestComputeSpeakerContribution:

    def test_no_speaker_layer(self):
        contrib, count = _compute_speaker_contribution(None, 0.0, 10.0)
        assert contrib == 0.0
        assert count == 0

    def test_single_speaker(self):
        turns = [SpeakerTurn(turn_id="t1", speaker_id="speaker_0", start=0.0, end=10.0)]
        profiles = [SpeakerProfile(speaker_id="speaker_0", canonical_id="speaker_0", turns=turns)]
        sl = SpeakerLayer(video_id="v1", speakers=profiles, all_turns=turns, total_speakers=1, total_turns=1)
        contrib, count = _compute_speaker_contribution(sl, 0.0, 10.0)
        assert contrib == 0.0
        assert count == 1

    def test_two_speakers(self):
        t1 = SpeakerTurn(turn_id="t1", speaker_id="speaker_0", start=0.0, end=5.0)
        t2 = SpeakerTurn(turn_id="t2", speaker_id="speaker_1", start=5.0, end=10.0)
        p1 = SpeakerProfile(speaker_id="speaker_0", canonical_id="speaker_0", turns=[t1])
        p2 = SpeakerProfile(speaker_id="speaker_1", canonical_id="speaker_1", turns=[t2])
        sl = SpeakerLayer(video_id="v1", speakers=[p1, p2], all_turns=[t1, t2], total_speakers=2, total_turns=2)
        contrib, count = _compute_speaker_contribution(sl, 0.0, 10.0)
        assert contrib > 0.0  # multiple speakers
        assert count == 2

    def test_no_overlap(self):
        turns = [SpeakerTurn(turn_id="t1", speaker_id="speaker_0", start=20.0, end=30.0)]
        profiles = [SpeakerProfile(speaker_id="speaker_0", canonical_id="speaker_0", turns=turns)]
        sl = SpeakerLayer(video_id="v1", speakers=profiles, all_turns=turns, total_speakers=1, total_turns=1)
        contrib, count = _compute_speaker_contribution(sl, 0.0, 10.0)
        assert contrib == 0.0
        assert count == 0


# ── _compute_scene_contribution ──────────────────────────────────────

class TestComputeSceneContribution:

    def test_no_scene_layer(self):
        assert _compute_scene_contribution(None, 0.0, 10.0) == 0.0

    def test_talking_head(self):
        seg = SceneSegment(scene_id="s1", video_id="v1", scene_index=0,
                           scene_type=SceneType.TALKING_HEAD, start=0.0, end=10.0)
        sl = SceneLayer(video_id="v1", scenes=[seg], timeline=[seg], total_scenes=1)
        assert _compute_scene_contribution(sl, 0.0, 10.0) == -0.05

    def test_gameplay(self):
        seg = SceneSegment(scene_id="s1", video_id="v1", scene_index=0,
                           scene_type=SceneType.GAMEPLAY, start=0.0, end=10.0)
        sl = SceneLayer(video_id="v1", scenes=[seg], timeline=[seg], total_scenes=1)
        assert _compute_scene_contribution(sl, 0.0, 10.0) == 0.15

    def test_no_overlap(self):
        seg = SceneSegment(scene_id="s1", video_id="v1", scene_index=0,
                           scene_type=SceneType.GAMEPLAY, start=20.0, end=30.0)
        sl = SceneLayer(video_id="v1", scenes=[seg], timeline=[seg], total_scenes=1)
        assert _compute_scene_contribution(sl, 0.0, 10.0) == 0.0


# ── _compute_narrative_position_modulator ────────────────────────────

class TestNarrativePositionModulator:

    def test_single_segment(self):
        assert _compute_narrative_position_modulator(0, 1) == 1.0

    def test_opening(self):
        mod = _compute_narrative_position_modulator(0, 20)
        assert mod == 0.80

    def test_peak_zone(self):
        mod = _compute_narrative_position_modulator(6, 20)
        assert mod == 1.10

    def test_closing(self):
        mod = _compute_narrative_position_modulator(19, 20)
        assert mod == 0.85

    def test_build_up(self):
        mod = _compute_narrative_position_modulator(3, 20)
        assert 0.90 <= mod <= 1.10

    def test_cool_down(self):
        mod = _compute_narrative_position_modulator(15, 20)
        assert 0.85 <= mod <= 1.10


# ── _determine_energy_state ──────────────────────────────────────────

class TestDetermineEnergyState:

    def test_laughter_overrides(self):
        state, conf = _determine_energy_state(0.5, {"laughter"}, 1, 5)
        assert state == EnergyState.HUMOROUS

    def test_applause_overrides(self):
        state, conf = _determine_energy_state(0.6, {"applause"}, 1, 5)
        assert state == EnergyState.CELEBRATORY

    def test_music_dramatic(self):
        state, conf = _determine_energy_state(0.65, {"music"}, 1, 5)
        assert state == EnergyState.DRAMATIC

    def test_music_suspenseful(self):
        state, conf = _determine_energy_state(0.4, {"music"}, 1, 1)
        assert state == EnergyState.SUSPENSEFUL

    def test_calm(self):
        state, conf = _determine_energy_state(0.05, set(), 1, 5)
        assert state == EnergyState.CALM

    def test_neutral(self):
        state, conf = _determine_energy_state(0.2, set(), 1, 5)
        assert state == EnergyState.NEUTRAL

    def test_reflective(self):
        state, conf = _determine_energy_state(0.32, set(), 1, 5)
        assert state == EnergyState.REFLECTIVE

    def test_reflective_with_two_speakers(self):
        state, conf = _determine_energy_state(0.32, set(), 2, 5)
        assert state == EnergyState.ENGAGED

    def test_excited(self):
        state, conf = _determine_energy_state(0.6, set(), 1, 5)
        assert state == EnergyState.EXCITED

    def test_intense(self):
        state, conf = _determine_energy_state(0.7, set(), 1, 5)
        assert state == EnergyState.INTENSE

    def test_dramatic_threshold(self):
        # 0.84 < 0.85 (DRAMATIC threshold) → DRAMATIC
        state, conf = _determine_energy_state(0.84, set(), 1, 5)
        assert state == EnergyState.DRAMATIC

    def test_celebratory_peak(self):
        state, conf = _determine_energy_state(0.95, set(), 1, 5)
        assert state == EnergyState.CELEBRATORY


# ── _get_speaker_ids_for_segment ─────────────────────────────────────

class TestGetSpeakerIdsForSegment:

    def test_no_speaker_layer(self):
        assert _get_speaker_ids_for_segment(None, 0.0, 10.0) == []

    def test_with_speakers(self):
        turns = [SpeakerTurn(turn_id="t1", speaker_id="speaker_0", start=0.0, end=10.0)]
        profiles = [SpeakerProfile(speaker_id="speaker_0", canonical_id="speaker_0", turns=turns)]
        sl = SpeakerLayer(video_id="v1", speakers=profiles, all_turns=turns, total_speakers=1, total_turns=1)
        ids = _get_speaker_ids_for_segment(sl, 0.0, 10.0)
        assert ids == ["speaker_0"]

    def test_no_overlap(self):
        turns = [SpeakerTurn(turn_id="t1", speaker_id="speaker_0", start=20.0, end=30.0)]
        profiles = [SpeakerProfile(speaker_id="speaker_0", canonical_id="speaker_0", turns=turns)]
        sl = SpeakerLayer(video_id="v1", speakers=profiles, all_turns=turns, total_speakers=1, total_turns=1)
        ids = _get_speaker_ids_for_segment(sl, 0.0, 10.0)
        assert ids == []


# ── _build_profile ───────────────────────────────────────────────────

class TestBuildProfile:

    def test_empty_segments(self):
        profile = _build_profile([])
        assert profile.segment_count == 0

    def test_single_segment(self):
        segs = [
            EmotionSegment(
                emotion_segment_id="e1", video_id="v1",
                segment_index=0, segment_id="s1",
                start=0.0, end=10.0,
                emotional_intensity=0.5,
                dominant_energy_state=EnergyState.NEUTRAL,
            ),
        ]
        profile = _build_profile(segs)
        assert profile.segment_count == 1
        assert profile.peak_intensity == 0.5
        assert profile.average_intensity == 0.5
        assert profile.intensity_range_min == 0.5
        assert profile.has_intensity_variation is False

    def test_multiple_segments(self):
        segs = [
            EmotionSegment(
                emotion_segment_id="e1", video_id="v1",
                segment_index=0, segment_id="s1",
                start=0.0, end=10.0,
                emotional_intensity=0.2,
                dominant_energy_state=EnergyState.CALM,
            ),
            EmotionSegment(
                emotion_segment_id="e2", video_id="v1",
                segment_index=1, segment_id="s2",
                start=10.0, end=20.0,
                emotional_intensity=0.8,
                dominant_energy_state=EnergyState.INTENSE,
            ),
        ]
        profile = _build_profile(segs)
        assert profile.segment_count == 2
        assert profile.peak_intensity == 0.8
        assert profile.average_intensity == 0.5
        assert profile.peak_segment_ids == ["s2"]
        assert profile.has_intensity_variation is True

    def test_energy_distribution(self):
        segs = [
            EmotionSegment(emotion_segment_id="e1", video_id="v1", segment_index=0, start=0.0, end=5.0,
                           emotional_intensity=0.2, dominant_energy_state=EnergyState.NEUTRAL),
            EmotionSegment(emotion_segment_id="e2", video_id="v1", segment_index=1, start=5.0, end=10.0,
                           emotional_intensity=0.7, dominant_energy_state=EnergyState.INTENSE),
            EmotionSegment(emotion_segment_id="e3", video_id="v1", segment_index=2, start=10.0, end=15.0,
                           emotional_intensity=0.2, dominant_energy_state=EnergyState.NEUTRAL),
        ]
        profile = _build_profile(segs)
        assert "neutral" in profile.dominant_energy_distribution
        assert "intense" in profile.dominant_energy_distribution
        assert profile.dominant_energy_distribution["neutral"] == pytest.approx(2/3, rel=0.01)
        assert profile.dominant_energy_distribution["intense"] == pytest.approx(1/3, rel=0.01)


# ── Integration: engine end-to-end ───────────────────────────────────

class TestEmotionIntelligenceEngine:

    def test_no_segments(self):
        brain = VideoBrain(video_id="v1")
        engine = EmotionIntelligenceEngine()
        layer = engine.analyze(brain)
        assert layer.total_segments == 0
        assert layer.profile.segment_count == 0

    def test_empty_segment_layer(self):
        brain = _make_brain(seg_layer=_make_seg_layer([]))
        engine = EmotionIntelligenceEngine()
        layer = engine.analyze(brain)
        assert layer.total_segments == 0

    def test_single_segment_produces_emotion(self):
        segs = [_make_semantic_seg("s1", 0.0, 30.0)]
        brain = _make_brain(seg_layer=_make_seg_layer(segs))
        engine = EmotionIntelligenceEngine()
        layer = engine.analyze(brain)
        assert layer.total_segments == 1
        assert layer.segments[0].emotional_intensity > 0
        assert layer.segments[0].dominant_energy_state != EnergyState.UNKNOWN

    def test_multiple_segments(self):
        segs = [
            _make_semantic_seg("s1", 0.0, 10.0),
            _make_semantic_seg("s2", 10.0, 20.0),
            _make_semantic_seg("s3", 20.0, 30.0),
        ]
        brain = _make_brain(seg_layer=_make_seg_layer(segs))
        engine = EmotionIntelligenceEngine()
        layer = engine.analyze(brain)
        assert layer.total_segments == 3

    def test_segment_ids_generated(self):
        segs = [_make_semantic_seg("s1", 0.0, 10.0)]
        brain = _make_brain(seg_layer=_make_seg_layer(segs))
        engine = EmotionIntelligenceEngine()
        layer = engine.analyze(brain)
        assert layer.segments[0].emotion_segment_id == "v1_emotion_0"
        assert layer.segments[0].segment_id == "s1"

    def test_confidence_non_zero_with_signals(self):
        segs = [_make_semantic_seg("s1", 0.0, 30.0)]
        prosody = [
            _make_prosody(5.0, pitch=120.0, energy=-25.0, rate=2.0),
            _make_prosody(15.0, pitch=150.0, energy=-20.0, rate=3.0),
            _make_prosody(25.0, pitch=130.0, energy=-22.0, rate=2.5),
        ]
        brain = _make_brain(seg_layer=_make_seg_layer(segs), prosody_points=prosody)
        engine = EmotionIntelligenceEngine()
        layer = engine.analyze(brain)
        assert layer.segments[0].confidence > 0

    def test_signal_weights_stored(self):
        segs = [_make_semantic_seg("s1", 0.0, 10.0)]
        brain = _make_brain(seg_layer=_make_seg_layer(segs), emotion_weight=0.7)
        engine = EmotionIntelligenceEngine()
        layer = engine.analyze(brain)
        assert "emotion_weight" in layer.signal_weights
        assert layer.signal_weights["emotion_weight"] == 0.7

    def test_generated_at_set(self):
        segs = [_make_semantic_seg("s1", 0.0, 10.0)]
        brain = _make_brain(seg_layer=_make_seg_layer(segs))
        engine = EmotionIntelligenceEngine()
        layer = engine.analyze(brain)
        assert isinstance(layer.generated_at, datetime)
        assert layer.generated_at.tzinfo is not None

    def test_elapsed_seconds_set(self):
        segs = [_make_semantic_seg("s1", 0.0, 10.0)]
        brain = _make_brain(seg_layer=_make_seg_layer(segs))
        engine = EmotionIntelligenceEngine()
        layer = engine.analyze(brain)
        assert layer.elapsed_seconds is not None
        assert layer.elapsed_seconds >= 0.0

    def test_content_type_affects_intensity(self):
        segs = [_make_semantic_seg("s1", 0.0, 30.0)]
        # Non-opening segment: add a short first seg so the test subject is at index 1
        segs2 = [_make_semantic_seg("s0", 0.0, 5.0), _make_semantic_seg("s1", 5.0, 35.0)]
        brain_low = _make_brain(seg_layer=_make_seg_layer(segs2), primary_type=ContentType.CODING)
        brain_high = _make_brain(seg_layer=_make_seg_layer(segs2), primary_type=ContentType.REACTION)
        engine = EmotionIntelligenceEngine()
        low = engine.analyze(brain_low)
        high = engine.analyze(brain_high)
        # Second segment should have content-type influence
        assert low.segments[1].emotional_intensity < high.segments[1].emotional_intensity

    def test_laughter_signals_evident(self):
        # Audio events contribute directly; use second segment to avoid
        # opening position modulator dampening the intensity
        segs = [_make_semantic_seg("s0", 0.0, 5.0), _make_semantic_seg("s1", 5.0, 35.0)]
        events = [AudioEvent(event_type="laughter", start=5.0, end=35.0, confidence=1.0)]
        brain = _make_brain(seg_layer=_make_seg_layer(segs), audio_events=events)
        engine = EmotionIntelligenceEngine()
        layer = engine.analyze(brain)
        assert layer.segments[1].dominant_energy_state == EnergyState.HUMOROUS

    def test_applause_signals_evident(self):
        segs = [_make_semantic_seg("s0", 0.0, 5.0), _make_semantic_seg("s1", 5.0, 35.0)]
        events = [AudioEvent(event_type="applause", start=5.0, end=35.0, confidence=1.0)]
        brain = _make_brain(seg_layer=_make_seg_layer(segs), audio_events=events)
        engine = EmotionIntelligenceEngine()
        layer = engine.analyze(brain)
        assert layer.segments[1].dominant_energy_state == EnergyState.CELEBRATORY

    def test_not_run_features_do_not_contribute_audio_signals(self):
        segs = [_make_semantic_seg("s0", 0.0, 5.0), _make_semantic_seg("s1", 5.0, 35.0)]
        events = [AudioEvent(event_type="laughter", start=5.0, end=35.0, confidence=1.0)]
        prosody = [
            _make_prosody(time=10.0, pitch=200.0, energy=-20.0, rate=2.0),
            _make_prosody(time=11.0, pitch=300.0, energy=-10.0, rate=3.0),
        ]
        brain = _make_brain(
            seg_layer=_make_seg_layer(segs),
            prosody_points=prosody,
            audio_events=events,
            feature_status="not_run",
        )
        assert brain.features.analysis_status == "not_run"

        layer = EmotionIntelligenceEngine().analyze(brain)
        segment = layer.segments[1]

        assert segment.supporting_evidence["audio_event_contribution"] == 0.0
        assert segment.supporting_evidence["prosody_contribution"] == 0.0
        assert segment.supporting_evidence["event_types"] == []
        assert segment.supporting_evidence["prosody_points_in_segment"] == 0
        assert segment.dominant_energy_state != EnergyState.HUMOROUS

    def test_multiple_speakers_increases_intensity(self):
        segs = [_make_semantic_seg("s1", 0.0, 30.0)]
        t1 = SpeakerTurn(turn_id="t1", speaker_id="speaker_0", start=0.0, end=15.0)
        t2 = SpeakerTurn(turn_id="t2", speaker_id="speaker_1", start=15.0, end=30.0)
        p1 = SpeakerProfile(speaker_id="speaker_0", canonical_id="speaker_0", turns=[t1])
        p2 = SpeakerProfile(speaker_id="speaker_1", canonical_id="speaker_1", turns=[t2])
        sl = SpeakerLayer(video_id="v1", speakers=[p1, p2], all_turns=[t1, t2], total_speakers=2, total_turns=2)
        brain = _make_brain(seg_layer=_make_seg_layer(segs), speaker_layer=sl)
        engine = EmotionIntelligenceEngine()
        layer = engine.analyze(brain)
        # Multiple speakers contribute directly; check evidence records it
        assert layer.segments[0].supporting_evidence["speaker_contribution"] > 0
        assert layer.segments[0].metadata["speaker_count"] == 2

    def test_scene_type_modulates_intensity(self):
        segs = [_make_semantic_seg("s1", 0.0, 30.0)]
        scene_seg = SceneSegment(scene_id="s1", video_id="v1", scene_index=0,
                                 scene_type=SceneType.GAMEPLAY, start=0.0, end=30.0)
        sl = SceneLayer(video_id="v1", scenes=[scene_seg], timeline=[scene_seg], total_scenes=1)
        brain = _make_brain(seg_layer=_make_seg_layer(segs), scene_layer=sl)
        engine = EmotionIntelligenceEngine()
        layer = engine.analyze(brain)
        # GAMEPLAY scene adds +0.15 direct contribution
        assert "scene_contribution" in layer.segments[0].supporting_evidence
        assert layer.segments[0].supporting_evidence["scene_contribution"] == 0.15

    def test_profile_generated(self):
        segs = [
            _make_semantic_seg("s1", 0.0, 10.0),
            _make_semantic_seg("s2", 10.0, 20.0),
        ]
        brain = _make_brain(seg_layer=_make_seg_layer(segs))
        engine = EmotionIntelligenceEngine()
        layer = engine.analyze(brain)
        assert layer.profile.segment_count == 2
        assert layer.profile.peak_intensity > 0

    def test_min_segment_duration_filters(self):
        segs = [
            _make_semantic_seg("s1", 0.0, 0.3),
            _make_semantic_seg("s2", 0.3, 10.0),
        ]
        brain = _make_brain(seg_layer=_make_seg_layer(segs))
        engine = EmotionIntelligenceEngine(config=EmotionConfig(min_segment_duration=1.0))
        layer = engine.analyze(brain)
        assert layer.total_segments == 1

    def test_max_segments_limit(self):
        segs = [_make_semantic_seg(f"s{i}", float(i), float(i + 1)) for i in range(300)]
        brain = _make_brain(seg_layer=_make_seg_layer(segs))
        engine = EmotionIntelligenceEngine(config=EmotionConfig(max_segments=5))
        layer = engine.analyze(brain)
        assert layer.total_segments <= 5

    def test_graceful_degradation_no_features(self):
        segs = [_make_semantic_seg("s1", 0.0, 10.0)]
        brain = VideoBrain(
            video_id="v1",
            segments=_make_seg_layer(segs),
        )
        engine = EmotionIntelligenceEngine()
        layer = engine.analyze(brain)
        assert layer.total_segments == 1
        assert layer.segments[0].emotional_intensity >= 0.0

    def test_timeline_sorted(self):
        segs = [
            _make_semantic_seg("s1", 5.0, 10.0),
            _make_semantic_seg("s2", 0.0, 5.0),
        ]
        brain = _make_brain(seg_layer=_make_seg_layer(segs))
        engine = EmotionIntelligenceEngine()
        layer = engine.analyze(brain)
        assert layer.timeline[0].start == 0.0
        assert layer.timeline[1].start == 5.0

    def test_engine_version_constant(self):
        segs = [_make_semantic_seg("s1", 0.0, 10.0)]
        brain = _make_brain(seg_layer=_make_seg_layer(segs))
        engine = EmotionIntelligenceEngine()
        layer = engine.analyze(brain)
        assert layer.engine_version == "1.0"

    def test_video_id_inherited(self):
        segs = [_make_semantic_seg("s1", 0.0, 10.0)]
        brain = _make_brain(video_id="custom_video", seg_layer=_make_seg_layer(segs))
        engine = EmotionIntelligenceEngine()
        layer = engine.analyze(brain)
        assert layer.video_id == "custom_video"

    def test_prosody_points_in_evidence(self):
        segs = [_make_semantic_seg("s1", 0.0, 10.0)]
        prosody = [
            _make_prosody(2.0, pitch=100.0, energy=-35.0, rate=2.0),
            _make_prosody(5.0, pitch=200.0, energy=-10.0, rate=4.0),
            _make_prosody(8.0, pitch=180.0, energy=-15.0, rate=3.5),
        ]
        brain = _make_brain(seg_layer=_make_seg_layer(segs), prosody_points=prosody)
        engine = EmotionIntelligenceEngine()
        layer = engine.analyze(brain)
        assert layer.segments[0].supporting_evidence["prosody_points_in_segment"] == 3
        assert layer.segments[0].supporting_evidence["prosody_contribution"] > 0

    def test_narrative_arc_opening_lower_intensity(self):
        # Opening segment (index 0) should have lower intensity than middle segment
        segs = [
            _make_semantic_seg("s1", 0.0, 10.0),
            _make_semantic_seg("s2", 10.0, 20.0),
            _make_semantic_seg("s3", 20.0, 30.0),
            _make_semantic_seg("s4", 30.0, 40.0),
            _make_semantic_seg("s5", 40.0, 50.0),
        ]
        brain = _make_brain(seg_layer=_make_seg_layer(segs))
        engine = EmotionIntelligenceEngine()
        layer = engine.analyze(brain)
        # Segment 0 (opening): 0.8x
        # Segment 2 (middle, ratio=0.5): 1.1x (peak zone)
        assert layer.segments[0].emotional_intensity < layer.segments[2].emotional_intensity
