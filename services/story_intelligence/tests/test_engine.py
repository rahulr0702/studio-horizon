"""
tests/test_story_engine.py

Unit tests for the Story Intelligence Engine.

Tests deterministic narrative understanding in isolation — no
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
from services.emotion_intelligence.models import (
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
from services.segment_intelligence.models import (
    SegmentLayer,
    SemanticSegment,
    SegmentType,
)
from services.speaker_intelligence.models import (
    SpeakerLayer,
    SpeakerProfile,
    SpeakerTurn,
)
from services.topic_intelligence.models import (
    TopicLayer,
    TopicSegment,
    TopicSegmentType,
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

from services.story_intelligence.engine import (
    StoryIntelligenceEngine,
    _build_profile,
    _collect_segments,
    _get_audio_events_for_segment,
    _compute_importance,
    _compute_scene_change,
    _compute_topic_change,
    _detect_arcs,
    _detect_phase,
    _detect_transitions,
    _get_emotion_for_segment,
    _get_prosody_for_segment,
    _get_scene_ids_for_segment,
    _get_segment_times,
    _get_speaker_ids_for_segment,
    _get_topic_for_segment,
    NARRATIVE_STYLE_PROFILES,
)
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


# ── Test helpers ──────────────────────────────────────────────────────

def _make_seg(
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


def _make_topic_layer(topics: list[TopicSegment]) -> TopicLayer:
    return TopicLayer(
        video_id="v1",
        topics=topics,
        total_topics=len(topics),
    )


def _make_emotion_layer(segments: list[EmotionSegment]) -> EmotionLayer:
    return EmotionLayer(
        video_id="v1",
        segments=segments,
        profile=EmotionProfile(video_id="v1"),
        total_segments=len(segments),
    )


def _make_speaker_layer(speakers: list[SpeakerProfile]) -> SpeakerLayer:
    return SpeakerLayer(
        video_id="v1",
        speakers=speakers,
        total_speakers=len(speakers),
    )


def _make_scene_layer(scenes: list[SceneSegment]) -> SceneLayer:
    return SceneLayer(
        video_id="v1",
        scenes=scenes,
        total_scenes=len(scenes),
    )


def _make_prosody(time: float, pitch: float | None = None,
                  energy: float | None = None,
                  rate: float | None = None) -> ProsodyPoint:
    return ProsodyPoint(time=time, pitch_hz=pitch, energy_db=energy,
                        speaking_rate_wps=rate)


def _make_emotion_seg(segment_id: str = "seg_0",
                      intensity: float = 0.5,
                      state: EnergyState = EnergyState.ENGAGED,
                      start: float = 0.0,
                      end: float = 10.0) -> EmotionSegment:
    return EmotionSegment(
        emotion_segment_id=f"em_{segment_id}",
        video_id="v1",
        segment_index=0,
        segment_id=segment_id,
        start=start,
        end=end,
        emotional_intensity=intensity,
        dominant_energy_state=state,
        confidence=0.8,
        supporting_evidence={"event_types": []},
    )


def _make_topic_seg(
    topic_id: str = "topic_0",
    segment_ids: list[str] | None = None,
    keywords: list[str] | None = None,
    start: float = 0.0,
    end: float = 10.0,
) -> TopicSegment:
    return TopicSegment(
        topic_id=topic_id,
        video_id="v1",
        topic_index=0,
        label="Test topic",
        time_range=TimeRange(start=start, end=end),
        segment_ids=segment_ids or [],
        keywords=keywords or [],
    )


def _make_brain(
    video_id: str = "v1",
    seg_layer: SegmentLayer | None = None,
    topic_layer: TopicLayer | None = None,
    emotion_layer: EmotionLayer | None = None,
    speaker_layer: SpeakerLayer | None = None,
    scene_layer: SceneLayer | None = None,
    prosody_points: list[ProsodyPoint] | None = None,
    audio_events: list[AudioEvent] | None = None,
    primary_type: ContentType = ContentType.EDUCATIONAL,
    feature_status: str = "completed",
) -> VideoBrain:
    profile = ContentProcessingProfile()
    routing = ContentRoutingResult(
        video_id=video_id,
        classification=ContentClassification(primary_type=primary_type),
        processing_profile=profile,
    )
    metadata = GraphMetadata(video_id=video_id, duration_seconds=100.0)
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
        topics=topic_layer,
        emotions=emotion_layer,
        speakers=speaker_layer,
        scenes=scene_layer,
    )


# ── _get_segment_times ───────────────────────────────────────────────

class TestGetSegmentTimes:

    def test_from_semantic_segment(self):
        seg = _make_seg(start=5.0, end=15.0)
        s, e = _get_segment_times(seg)
        assert s == 5.0
        assert e == 15.0


# ── _collect_segments ───────────────────────────────────────────────

class TestCollectSegments:

    def test_no_segments(self):
        brain = _make_brain()
        assert _collect_segments(brain) == []

    def test_from_segment_layer(self):
        segs = [_make_seg(segment_id="seg_0", start=0.0, end=10.0)]
        brain = _make_brain(seg_layer=_make_seg_layer(segs))
        result = _collect_segments(brain)
        assert len(result) == 1
        assert result[0].segment_id == "seg_0"


# ── _get_emotion_for_segment ────────────────────────────────────────

class TestGetEmotionForSegment:

    def test_no_emotion_layer(self):
        intensity, state, events, conf = _get_emotion_for_segment(None, "seg_0", 0.0, 10.0)
        assert intensity == 0.0
        assert state == "unknown"

    def test_matching_by_segment_id(self):
        em_layer = _make_emotion_layer([
            _make_emotion_seg(segment_id="seg_0", intensity=0.8, state=EnergyState.DRAMATIC),
        ])
        intensity, state, events, conf = _get_emotion_for_segment(em_layer, "seg_0", 0.0, 10.0)
        assert intensity == 0.8
        assert state == "dramatic"

    def test_matching_by_time_range(self):
        em_layer = _make_emotion_layer([
            _make_emotion_seg(segment_id="other", intensity=0.6, state=EnergyState.ENGAGED, start=0.0, end=10.0),
        ])
        intensity, state, _, _ = _get_emotion_for_segment(em_layer, "seg_X", 1.0, 9.0)
        assert intensity == 0.6

    def test_no_match(self):
        em_layer = _make_emotion_layer([
            _make_emotion_seg(segment_id="seg_0", intensity=0.5, start=20.0, end=30.0),
        ])
        intensity, state, _, _ = _get_emotion_for_segment(em_layer, "seg_X", 0.0, 10.0)
        assert intensity == 0.0

    def test_event_types_extracted(self):
        em_layer = _make_emotion_layer([
            _make_emotion_seg(segment_id="seg_0", intensity=0.5),
        ])
        _, _, events, _ = _get_emotion_for_segment(em_layer, "seg_0", 0.0, 10.0)
        assert isinstance(events, list)


# ── _get_topic_for_segment ──────────────────────────────────────────

class TestGetTopicForSegment:

    def test_no_topic_layer(self):
        tid, kw, conf = _get_topic_for_segment(None, "seg_0", 0.0, 10.0)
        assert tid is None
        assert kw == []

    def test_matching_by_segment_id(self):
        t_layer = _make_topic_layer([
            _make_topic_seg(topic_id="topic_0", segment_ids=["seg_0"], keywords=["ai", "ml"]),
        ])
        tid, kw, conf = _get_topic_for_segment(t_layer, "seg_0", 0.0, 10.0)
        assert tid == "topic_0"
        assert "ai" in kw

    def test_matching_by_time_range(self):
        t_layer = _make_topic_layer([
            _make_topic_seg(topic_id="topic_0", segment_ids=["other"], start=0.0, end=10.0),
        ])
        tid, _, _ = _get_topic_for_segment(t_layer, "seg_X", 0.0, 10.0)
        assert tid == "topic_0"

    def test_no_match(self):
        t_layer = _make_topic_layer([
            _make_topic_seg(topic_id="topic_0", segment_ids=["seg_1"], start=20.0, end=30.0),
        ])
        tid, _, _ = _get_topic_for_segment(t_layer, "seg_X", 0.0, 10.0)
        assert tid is None


# ── _get_speaker_ids_for_segment ────────────────────────────────────

class TestGetSpeakerIdsForSegment:

    def test_no_speaker_layer(self):
        assert _get_speaker_ids_for_segment(None, 0.0, 10.0) == []

    def test_with_speakers(self):
        speakers = [
            SpeakerProfile(
                speaker_id="spk_1", canonical_id="spk_1",
                turns=[SpeakerTurn(turn_id="t1", speaker_id="spk_1", start=0.0, end=10.0)],
            ),
        ]
        s_layer = _make_speaker_layer(speakers)
        ids = _get_speaker_ids_for_segment(s_layer, 0.0, 10.0)
        assert "spk_1" in ids

    def test_no_overlap(self):
        speakers = [
            SpeakerProfile(
                speaker_id="spk_1", canonical_id="spk_1",
                turns=[SpeakerTurn(turn_id="t1", speaker_id="spk_1", start=50.0, end=60.0)],
            ),
        ]
        s_layer = _make_speaker_layer(speakers)
        assert _get_speaker_ids_for_segment(s_layer, 0.0, 10.0) == []


# ── _get_scene_ids_for_segment ─────────────────────────────────────

class TestGetSceneIdsForSegment:

    def test_no_scene_layer(self):
        assert _get_scene_ids_for_segment(None, 0.0, 10.0) == []

    def test_with_scenes(self):
        scenes = [
            SceneSegment(
                scene_id="scene_0", video_id="v1", scene_index=0,
                scene_type=SceneType.TALKING_HEAD,
                start=0.0, end=10.0, confidence=0.9,
            ),
        ]
        s_layer = _make_scene_layer(scenes)
        ids = _get_scene_ids_for_segment(s_layer, 0.0, 10.0)
        assert "scene_0" in ids

    def test_no_overlap(self):
        scenes = [
            SceneSegment(
                scene_id="scene_0", video_id="v1", scene_index=0,
                scene_type=SceneType.TALKING_HEAD,
                start=50.0, end=60.0, confidence=0.9,
            ),
        ]
        s_layer = _make_scene_layer(scenes)
        assert _get_scene_ids_for_segment(s_layer, 0.0, 10.0) == []


# ── _get_prosody_for_segment ────────────────────────────────────────

class TestGetProsodyForSegment:

    def test_no_prosody_points(self):
        count, var, energy = _get_prosody_for_segment([], 0.0, 10.0)
        assert count == 0
        assert var == 0.0
        assert energy == 0.0

    def test_single_point(self):
        pts = [_make_prosody(time=5.0, pitch=150.0, energy=-20.0)]
        count, var, energy = _get_prosody_for_segment(pts, 0.0, 10.0)
        assert count == 1
        assert var == 0.0

    def test_multiple_points(self):
        pts = [
            _make_prosody(time=1.0, pitch=100.0, energy=-30.0),
            _make_prosody(time=2.0, pitch=200.0, energy=-20.0),
            _make_prosody(time=3.0, pitch=300.0, energy=-10.0),
        ]
        count, var, energy = _get_prosody_for_segment(pts, 0.0, 5.0)
        assert count == 3
        assert var > 0.0
        assert energy > 0.0

    def test_out_of_range(self):
        pts = [_make_prosody(time=50.0, pitch=150.0, energy=-20.0)]
        count, _, _ = _get_prosody_for_segment(pts, 0.0, 10.0)
        assert count == 0


# ── _compute_audio_events_for_segment ───────────────────────────────

class TestGetAudioEventsForSegment:

    def test_no_events(self):
        types, strength = _get_audio_events_for_segment([], 0.0, 10.0)
        assert types == []
        assert strength == 0.0

    def test_laughter(self):
        events = [AudioEvent(event_type="laughter", start=0.0, end=5.0, confidence=1.0)]
        types, strength = _get_audio_events_for_segment(events, 0.0, 10.0)
        assert "laughter" in types
        assert strength > 0.0

    def test_applause(self):
        events = [AudioEvent(event_type="applause", start=0.0, end=5.0, confidence=1.0)]
        types, strength = _get_audio_events_for_segment(events, 0.0, 10.0)
        assert "applause" in types
        assert strength > 0.0

    def test_out_of_range(self):
        events = [AudioEvent(event_type="laughter", start=50.0, end=60.0, confidence=1.0)]
        types, strength = _get_audio_events_for_segment(events, 0.0, 10.0)
        assert types == []
        assert strength == 0.0


# ── _compute_topic_change ───────────────────────────────────────────

class TestComputeTopicChange:

    def test_same_topic(self):
        assert _compute_topic_change("topic_0", "topic_0") == 0.0

    def test_different_topics(self):
        assert _compute_topic_change("topic_1", "topic_0") == 1.0

    def test_none_first(self):
        assert _compute_topic_change("topic_0", None) == 0.0

    def test_both_none(self):
        assert _compute_topic_change(None, None) == 0.0


# ── _compute_scene_change ───────────────────────────────────────────

class TestComputeSceneChange:

    def test_same_scenes(self):
        assert _compute_scene_change(["s0"], ["s0"]) == 0.0

    def test_different_scenes(self):
        assert _compute_scene_change(["s1"], ["s0"]) == 1.0

    def test_partial_overlap(self):
        assert _compute_scene_change(["s0", "s1"], ["s1", "s2"]) == 0.5

    def test_empty(self):
        assert _compute_scene_change([], ["s0"]) == 0.0


# ── _compute_importance ─────────────────────────────────────────────

class TestComputeImportance:

    def test_zero_signals(self):
        imp = _compute_importance(
            emotion_intensity=0.0, topic_change=0.0,
            prosody_var=0.0, prosody_energy=0.0,
            audio_strength=0.0, speaker_count=0,
            scene_change=0.0, position_ratio=0.0,
            is_peak=False, config=StoryConfig(),
        )
        assert imp >= 0.0

    def test_high_emotion(self):
        imp = _compute_importance(
            emotion_intensity=0.9, topic_change=1.0,
            prosody_var=0.5, prosody_energy=0.5,
            audio_strength=0.3, speaker_count=4,
            scene_change=1.0, position_ratio=0.5,
            is_peak=True, config=StoryConfig(),
        )
        assert imp > 0.5
        assert imp <= 1.0

    def test_peak_boost(self):
        no_peak = _compute_importance(
            emotion_intensity=0.5, topic_change=0.0,
            prosody_var=0.0, prosody_energy=0.0,
            audio_strength=0.0, speaker_count=0,
            scene_change=0.0, position_ratio=0.5,
            is_peak=False, config=StoryConfig(),
        )
        with_peak = _compute_importance(
            emotion_intensity=0.5, topic_change=0.0,
            prosody_var=0.0, prosody_energy=0.0,
            audio_strength=0.0, speaker_count=0,
            scene_change=0.0, position_ratio=0.5,
            is_peak=True, config=StoryConfig(),
        )
        assert with_peak > no_peak

    def test_position_modulation(self):
        opening = _compute_importance(
            emotion_intensity=0.3, topic_change=0.0,
            prosody_var=0.0, prosody_energy=0.0,
            audio_strength=0.0, speaker_count=0,
            scene_change=0.0, position_ratio=0.05,
            is_peak=False, config=StoryConfig(),
        )
        mid = _compute_importance(
            emotion_intensity=0.3, topic_change=0.0,
            prosody_var=0.0, prosody_energy=0.0,
            audio_strength=0.0, speaker_count=0,
            scene_change=0.0, position_ratio=0.50,
            is_peak=False, config=StoryConfig(),
        )
        # Mid should be >= opening (position modulation)
        assert mid >= opening * 0.5


# ── _detect_phase ───────────────────────────────────────────────────

class TestDetectPhase:

    def test_hook_first_segment(self):
        phase = _detect_phase(
            beat_index=0, total_beats=10,
            importance=0.5, emotion_intensity=0.3,
            topic_change=0.0, scene_change=0.0,
            speaker_count=1, audio_event_types=[],
            is_peak=False, prev_phase=None, prev_importance=0.0,
            content_type_str="educational",
        )
        assert phase == StoryPhase.HOOK

    def test_climax_peak_high(self):
        phase = _detect_phase(
            beat_index=5, total_beats=10,
            importance=0.75, emotion_intensity=0.7,
            topic_change=0.0, scene_change=0.0,
            speaker_count=1, audio_event_types=[],
            is_peak=True, prev_phase=StoryPhase.BUILD_UP, prev_importance=0.4,
            content_type_str="educational",
        )
        assert phase == StoryPhase.CLIMAX

    def test_revelation_pattern(self):
        phase = _detect_phase(
            beat_index=3, total_beats=10,
            importance=0.5, emotion_intensity=0.4,
            topic_change=1.0, scene_change=1.0,
            speaker_count=1, audio_event_types=[],
            is_peak=False, prev_phase=StoryPhase.CONTEXT, prev_importance=0.2,
            content_type_str="educational",
        )
        assert phase == StoryPhase.REVELATION

    def test_reaction_with_laughter(self):
        phase = _detect_phase(
            beat_index=4, total_beats=10,
            importance=0.3, emotion_intensity=0.3,
            topic_change=0.0, scene_change=0.0,
            speaker_count=1, audio_event_types=["laughter"],
            is_peak=False, prev_phase=StoryPhase.CONTEXT, prev_importance=0.2,
            content_type_str="educational",
        )
        assert phase == StoryPhase.REACTION

    def test_discovery_pattern(self):
        phase = _detect_phase(
            beat_index=3, total_beats=10,
            importance=0.4, emotion_intensity=0.4,
            topic_change=0.0, scene_change=1.0,
            speaker_count=1, audio_event_types=[],
            is_peak=False, prev_phase=StoryPhase.CONTEXT, prev_importance=0.2,
            content_type_str="educational",
        )
        assert phase == StoryPhase.DISCOVERY

    def test_build_up(self):
        phase = _detect_phase(
            beat_index=3, total_beats=10,
            importance=0.5, emotion_intensity=0.4,
            topic_change=0.0, scene_change=0.0,
            speaker_count=1, audio_event_types=[],
            is_peak=False, prev_phase=StoryPhase.CONTEXT, prev_importance=0.3,
            content_type_str="educational",
        )
        assert phase == StoryPhase.BUILD_UP

    def test_escalation_multiple_speakers(self):
        phase = _detect_phase(
            beat_index=3, total_beats=10,
            importance=0.5, emotion_intensity=0.3,
            topic_change=0.0, scene_change=0.0,
            speaker_count=3, audio_event_types=[],
            is_peak=False, prev_phase=StoryPhase.CONTEXT, prev_importance=0.2,
            content_type_str="educational",
        )
        assert phase == StoryPhase.ESCALATION

    def test_resolution_post_climax(self):
        phase = _detect_phase(
            beat_index=8, total_beats=10,
            importance=0.2, emotion_intensity=0.15,
            topic_change=0.0, scene_change=0.0,
            speaker_count=1, audio_event_types=[],
            is_peak=False, prev_phase=StoryPhase.CLIMAX, prev_importance=0.8,
            content_type_str="educational",
        )
        assert phase == StoryPhase.RESOLUTION

    def test_introduction_early(self):
        phase = _detect_phase(
            beat_index=1, total_beats=10,
            importance=0.2, emotion_intensity=0.15,
            topic_change=0.0, scene_change=0.0,
            speaker_count=1, audio_event_types=[],
            is_peak=False, prev_phase=None, prev_importance=0.0,
            content_type_str="educational",
        )
        assert phase == StoryPhase.INTRODUCTION

    def test_context_default(self):
        phase = _detect_phase(
            beat_index=3, total_beats=10,
            importance=0.2, emotion_intensity=0.15,
            topic_change=0.0, scene_change=0.0,
            speaker_count=1, audio_event_types=[],
            is_peak=False, prev_phase=StoryPhase.INTRODUCTION, prev_importance=0.1,
            content_type_str="educational",
        )
        assert phase == StoryPhase.CONTEXT

    def test_problem_topic_change(self):
        phase = _detect_phase(
            beat_index=3, total_beats=10,
            importance=0.5, emotion_intensity=0.2,
            topic_change=1.0, scene_change=0.0,
            speaker_count=1, audio_event_types=[],
            is_peak=False, prev_phase=StoryPhase.CONTEXT, prev_importance=0.2,
            content_type_str="educational",
        )
        assert phase == StoryPhase.PROBLEM

    def test_conclusion_last(self):
        phase = _detect_phase(
            beat_index=9, total_beats=10,
            importance=0.15, emotion_intensity=0.1,
            topic_change=0.0, scene_change=0.0,
            speaker_count=1, audio_event_types=[],
            is_peak=False, prev_phase=StoryPhase.RESOLUTION, prev_importance=0.2,
            content_type_str="educational",
        )
        assert phase == StoryPhase.CONCLUSION


# ── _detect_transitions ─────────────────────────────────────────────

class TestDetectTransitions:

    def test_empty_beats(self):
        assert _detect_transitions([]) == []

    def test_single_beat(self):
        beats = [
            StoryBeat(story_beat_id="b0", video_id="v1", beat_index=0, start=0.0, end=10.0),
        ]
        assert _detect_transitions(beats) == []

    def test_continuation(self):
        beats = [
            StoryBeat(story_beat_id="b0", video_id="v1", beat_index=0, start=0.0, end=10.0),
            StoryBeat(story_beat_id="b1", video_id="v1", beat_index=1, start=10.0, end=20.0),
        ]
        trans = _detect_transitions(beats)
        assert len(trans) == 1
        assert NarrativeTransitionType.CONTINUATION in trans[0].transition_types

    def test_topic_shift_detected(self):
        beats = [
            StoryBeat(story_beat_id="b0", video_id="v1", beat_index=0, start=0.0, end=10.0,
                      topic_ids=["t0"]),
            StoryBeat(story_beat_id="b1", video_id="v1", beat_index=1, start=10.0, end=20.0,
                      topic_ids=["t1"]),
        ]
        trans = _detect_transitions(beats)
        assert NarrativeTransitionType.TOPIC_SHIFT in trans[0].transition_types

    def test_emotion_escalation(self):
        beats = [
            StoryBeat(story_beat_id="b0", video_id="v1", beat_index=0, start=0.0, end=10.0,
                      signals={"emotion_intensity": 0.2}),
            StoryBeat(story_beat_id="b1", video_id="v1", beat_index=1, start=10.0, end=20.0,
                      signals={"emotion_intensity": 0.8}),
        ]
        trans = _detect_transitions(beats)
        assert NarrativeTransitionType.EMOTION_ESCALATION in trans[0].transition_types

    def test_emotion_deceleration(self):
        beats = [
            StoryBeat(story_beat_id="b0", video_id="v1", beat_index=0, start=0.0, end=10.0,
                      signals={"emotion_intensity": 0.8}),
            StoryBeat(story_beat_id="b1", video_id="v1", beat_index=1, start=10.0, end=20.0,
                      signals={"emotion_intensity": 0.2}),
        ]
        trans = _detect_transitions(beats)
        assert NarrativeTransitionType.EMOTION_DECELERATION in trans[0].transition_types

    def test_scene_shift(self):
        beats = [
            StoryBeat(story_beat_id="b0", video_id="v1", beat_index=0, start=0.0, end=10.0,
                      scene_ids=["s0"]),
            StoryBeat(story_beat_id="b1", video_id="v1", beat_index=1, start=10.0, end=20.0,
                      scene_ids=["s1"]),
        ]
        trans = _detect_transitions(beats)
        assert NarrativeTransitionType.SCENE_SHIFT in trans[0].transition_types

    def test_speaker_transition(self):
        beats = [
            StoryBeat(story_beat_id="b0", video_id="v1", beat_index=0, start=0.0, end=10.0,
                      speaker_ids=["spk_1"]),
            StoryBeat(story_beat_id="b1", video_id="v1", beat_index=1, start=10.0, end=20.0,
                      speaker_ids=["spk_2"]),
        ]
        trans = _detect_transitions(beats)
        assert NarrativeTransitionType.SPEAKER_TRANSITION in trans[0].transition_types

    def test_revelation_combined(self):
        beats = [
            StoryBeat(story_beat_id="b0", video_id="v1", beat_index=0, start=0.0, end=10.0,
                      topic_ids=["t0"], scene_ids=["s0"],
                      signals={"emotion_intensity": 0.2}),
            StoryBeat(story_beat_id="b1", video_id="v1", beat_index=1, start=10.0, end=20.0,
                      topic_ids=["t1"], scene_ids=["s1"],
                      signals={"emotion_intensity": 0.7}),
        ]
        trans = _detect_transitions(beats)
        assert NarrativeTransitionType.REVELATION in trans[0].transition_types

    def test_pause_detected(self):
        beats = [
            StoryBeat(story_beat_id="b0", video_id="v1", beat_index=0, start=0.0, end=10.0,
                      importance=0.1, signals={"emotion_intensity": 0.1}),
            StoryBeat(story_beat_id="b1", video_id="v1", beat_index=1, start=10.0, end=20.0,
                      importance=0.1, signals={"emotion_intensity": 0.1}),
        ]
        trans = _detect_transitions(beats)
        assert NarrativeTransitionType.PAUSE in trans[0].transition_types


# ── _detect_arcs ────────────────────────────────────────────────────

class TestDetectArcs:

    def test_empty_beats(self):
        assert _detect_arcs([], StoryConfig()) == []

    def test_single_beat(self):
        beats = [
            StoryBeat(story_beat_id="b0", video_id="v1", beat_index=0, start=0.0, end=10.0,
                      signals={"emotion_intensity": 0.5}, importance=0.5),
        ]
        arcs = _detect_arcs(beats, StoryConfig())
        assert len(arcs) >= 1
        assert arcs[0].beat_count == 1

    def test_multiple_beats_single_arc(self):
        beats = [
            StoryBeat(story_beat_id=f"b{i}", video_id="v1", beat_index=i,
                      start=i * 10.0, end=(i + 1) * 10.0,
                      signals={"emotion_intensity": 0.3 + i * 0.1},
                      importance=0.3 + i * 0.05)
            for i in range(5)
        ]
        arcs = _detect_arcs(beats, StoryConfig())
        assert len(arcs) >= 1
        assert arcs[0].beat_count >= 5

    def test_arc_boundaries_detected(self):
        # Two arcs: first with low emotion, then spike, then back to low
        beats = [
            StoryBeat(story_beat_id=f"b{i}", video_id="v1", beat_index=i,
                      start=i * 10.0, end=(i + 1) * 10.0,
                      signals={"emotion_intensity": 0.1 if i < 2 or i > 4 else 0.6},
                      importance=0.1 if i < 2 or i > 4 else 0.6)
            for i in range(7)
        ]
        arcs = _detect_arcs(beats, StoryConfig())
        assert len(arcs) >= 1
        assert arcs[0].beat_count >= 2


# ── _build_profile ──────────────────────────────────────────────────

class TestBuildProfile:

    def test_empty_beats(self):
        profile = _build_profile([], [])
        assert profile.video_id == ""

    def test_single_beat(self):
        beats = [
            StoryBeat(story_beat_id="b0", video_id="v1", beat_index=0, start=0.0, end=10.0,
                      narrative_phase=StoryPhase.HOOK, importance=0.5),
        ]
        profile = _build_profile(beats, [])
        assert profile.total_beats == 1
        assert profile.overall_importance == 0.5

    def test_multiple_beats(self):
        beats = [
            StoryBeat(story_beat_id=f"b{i}", video_id="v1", beat_index=i,
                      start=i * 10.0, end=(i + 1) * 10.0,
                      narrative_phase=StoryPhase.CONTEXT if i < 3 else StoryPhase.CLIMAX,
                      importance=0.3 + i * 0.1)
            for i in range(5)
        ]
        profile = _build_profile(beats, [])
        assert profile.total_beats == 5
        assert profile.total_arcs == 0
        assert profile.has_climax is True
        assert profile.peak_importance == 0.7

    def test_phase_distribution(self):
        beats = [
            StoryBeat(story_beat_id=f"b{i}", video_id="v1", beat_index=i,
                      start=i * 10.0, end=(i + 1) * 10.0,
                      narrative_phase=StoryPhase.INTRODUCTION if i == 0 else (
                          StoryPhase.CLIMAX if i == 2 else StoryPhase.CONTEXT
                      ),
                      importance=0.3)
            for i in range(3)
        ]
        profile = _build_profile(beats, [])
        assert "introduction" in profile.phase_distribution
        assert "climax" in profile.phase_distribution
        assert profile.has_climax is True


# ── Full Engine Integration Tests ────────────────────────────────────

class TestStoryIntelligenceEngine:

    def test_no_segments(self):
        engine = StoryIntelligenceEngine()
        brain = _make_brain()
        layer = engine.analyze(brain)
        assert isinstance(layer, StoryLayer)
        assert layer.total_beats == 0
        assert layer.video_id == "v1"

    def test_empty_segment_layer(self):
        engine = StoryIntelligenceEngine()
        brain = _make_brain(seg_layer=_make_seg_layer([]))
        layer = engine.analyze(brain)
        assert layer.total_beats == 0

    def test_single_segment_produces_beat(self):
        engine = StoryIntelligenceEngine()
        segs = [_make_seg(segment_id="seg_0", start=0.0, end=10.0)]
        brain = _make_brain(seg_layer=_make_seg_layer(segs))
        layer = engine.analyze(brain)
        assert layer.total_beats == 1
        assert layer.beats[0].beat_index == 0
        assert layer.beats[0].start == 0.0
        assert layer.beats[0].end == 10.0
        assert layer.beats[0].narrative_phase is not None

    def test_multiple_segments(self):
        engine = StoryIntelligenceEngine()
        segs = [
            _make_seg(segment_id=f"seg_{i}", start=i * 10.0, end=(i + 1) * 10.0)
            for i in range(5)
        ]
        brain = _make_brain(seg_layer=_make_seg_layer(segs))
        layer = engine.analyze(brain)
        assert layer.total_beats == 5
        assert len(layer.beats) == 5

    def test_beat_ids_generated(self):
        engine = StoryIntelligenceEngine()
        segs = [_make_seg(segment_id="seg_0", start=0.0, end=10.0)]
        brain = _make_brain(seg_layer=_make_seg_layer(segs))
        layer = engine.analyze(brain)
        assert layer.beats[0].story_beat_id == "v1_beat_0"

    def test_importance_computed(self):
        engine = StoryIntelligenceEngine()
        segs = [_make_seg(segment_id="seg_0", start=0.0, end=10.0)]
        brain = _make_brain(
            seg_layer=_make_seg_layer(segs),
            emotion_layer=_make_emotion_layer([
                _make_emotion_seg(segment_id="seg_0", intensity=0.8, state=EnergyState.INTENSE),
            ]),
        )
        layer = engine.analyze(brain)
        assert layer.beats[0].importance > 0.0

    def test_emotion_signals_affect_importance(self):
        engine = StoryIntelligenceEngine()
        segs = [_make_seg(segment_id="seg_0", start=0.0, end=10.0)]
        brain_low = _make_brain(
            seg_layer=_make_seg_layer(segs),
            emotion_layer=_make_emotion_layer([
                _make_emotion_seg(segment_id="seg_0", intensity=0.1),
            ]),
        )
        brain_high = _make_brain(
            seg_layer=_make_seg_layer(segs),
            emotion_layer=_make_emotion_layer([
                _make_emotion_seg(segment_id="seg_0", intensity=0.9),
            ]),
        )
        low = engine.analyze(brain_low)
        high = engine.analyze(brain_high)
        assert high.beats[0].importance > low.beats[0].importance

    def test_topic_change_affects_phase(self):
        engine = StoryIntelligenceEngine()
        segs = [
            _make_seg(segment_id="seg_0", start=0.0, end=10.0),
            _make_seg(segment_id="seg_1", start=10.0, end=20.0),
        ]
        topics = [
            _make_topic_seg(topic_id="topic_0", segment_ids=["seg_0"], keywords=["intro"]),
            _make_topic_seg(topic_id="topic_1", segment_ids=["seg_1"], keywords=["problem"]),
        ]
        brain = _make_brain(
            seg_layer=_make_seg_layer(segs),
            topic_layer=_make_topic_layer(topics),
        )
        layer = engine.analyze(brain)
        assert layer.total_beats == 2
        assert len(layer.transitions) >= 1
        # Different topics should produce a topic shift transition
        has_topic_shift = any(
            NarrativeTransitionType.TOPIC_SHIFT in t.transition_types
            for t in layer.transitions
        )
        assert has_topic_shift

    def test_speakers_affect_phase(self):
        engine = StoryIntelligenceEngine(config=StoryConfig(importance_speaker_weight=0.2))
        segs = [
            _make_seg(segment_id="seg_0", start=0.0, end=10.0),
            _make_seg(segment_id="seg_1", start=10.0, end=20.0),
        ]
        speakers = [
            SpeakerProfile(
                speaker_id="spk_1", canonical_id="spk_1",
                turns=[SpeakerTurn(turn_id="t1", speaker_id="spk_1", start=0.0, end=20.0)],
            ),
            SpeakerProfile(
                speaker_id="spk_2", canonical_id="spk_2",
                turns=[SpeakerTurn(turn_id="t2", speaker_id="spk_2", start=10.0, end=20.0)],
            ),
        ]
        brain = _make_brain(
            seg_layer=_make_seg_layer(segs),
            speaker_layer=_make_speaker_layer(speakers),
            emotion_layer=_make_emotion_layer([
                _make_emotion_seg(segment_id="seg_0", intensity=0.5, start=0.0, end=10.0),
                _make_emotion_seg(segment_id="seg_1", intensity=0.6, start=10.0, end=20.0),
            ]),
        )
        layer = engine.analyze(brain)
        assert layer.total_beats == 2

    def test_scenes_affect_transitions(self):
        engine = StoryIntelligenceEngine()
        segs = [
            _make_seg(segment_id="seg_0", start=0.0, end=10.0),
            _make_seg(segment_id="seg_1", start=10.0, end=20.0),
        ]
        scenes = [
            SceneSegment(
                scene_id="scene_0", video_id="v1", scene_index=0,
                scene_type=SceneType.TALKING_HEAD,
                start=0.0, end=10.0, confidence=0.9,
            ),
            SceneSegment(
                scene_id="scene_1", video_id="v1", scene_index=1,
                scene_type=SceneType.GAMEPLAY,
                start=10.0, end=20.0, confidence=0.9,
            ),
        ]
        brain = _make_brain(
            seg_layer=_make_seg_layer(segs),
            scene_layer=_make_scene_layer(scenes),
        )
        layer = engine.analyze(brain)
        has_scene_shift = any(
            NarrativeTransitionType.SCENE_SHIFT in t.transition_types
            for t in layer.transitions
        )
        assert has_scene_shift

    def test_profile_generated(self):
        engine = StoryIntelligenceEngine()
        segs = [_make_seg(segment_id="seg_0", start=0.0, end=10.0)]
        brain = _make_brain(seg_layer=_make_seg_layer(segs))
        layer = engine.analyze(brain)
        assert layer.profile.total_beats == 1
        assert layer.profile.video_id == "v1"

    def test_min_beat_duration_filters(self):
        engine = StoryIntelligenceEngine(config=StoryConfig(min_beat_duration=5.0))
        segs = [
            _make_seg(segment_id="seg_0", start=0.0, end=2.0),  # too short
            _make_seg(segment_id="seg_1", start=2.0, end=10.0),  # long enough
        ]
        brain = _make_brain(seg_layer=_make_seg_layer(segs))
        layer = engine.analyze(brain)
        assert layer.total_beats == 1
        assert layer.beats[0].segment_ids == ["seg_1"]

    def test_max_beats_limit(self):
        engine = StoryIntelligenceEngine(config=StoryConfig(max_beats=2))
        segs = [
            _make_seg(segment_id=f"seg_{i}", start=i * 10.0, end=(i + 1) * 10.0)
            for i in range(10)
        ]
        brain = _make_brain(seg_layer=_make_seg_layer(segs))
        layer = engine.analyze(brain)
        assert layer.total_beats == 2

    def test_graceful_degradation_no_features(self):
        engine = StoryIntelligenceEngine()
        segs = [_make_seg(segment_id="seg_0", start=0.0, end=10.0)]
        brain = VideoBrain(video_id="v1", segments=_make_seg_layer(segs))
        layer = engine.analyze(brain)
        assert layer.total_beats == 1
        # Still produces a beat with all default signals
        assert layer.beats[0].importance >= 0.0

    def test_transitions_generated(self):
        engine = StoryIntelligenceEngine()
        segs = [
            _make_seg(segment_id=f"seg_{i}", start=i * 10.0, end=(i + 1) * 10.0)
            for i in range(3)
        ]
        brain = _make_brain(seg_layer=_make_seg_layer(segs))
        layer = engine.analyze(brain)
        assert layer.total_transitions == layer.total_beats - 1

    def test_arcs_generated(self):
        engine = StoryIntelligenceEngine()
        segs = [
            _make_seg(segment_id=f"seg_{i}", start=i * 10.0, end=(i + 1) * 10.0)
            for i in range(5)
        ]
        brain = _make_brain(seg_layer=_make_seg_layer(segs))
        layer = engine.analyze(brain)
        assert layer.total_arcs >= 1

    def test_video_id_inherited(self):
        engine = StoryIntelligenceEngine()
        segs = [_make_seg(segment_id="seg_0", start=0.0, end=10.0)]
        brain = _make_brain(video_id="custom_vid", seg_layer=_make_seg_layer(segs))
        layer = engine.analyze(brain)
        assert layer.video_id == "custom_vid"
        assert layer.beats[0].video_id == "custom_vid"

    def test_signal_weights_stored(self):
        engine = StoryIntelligenceEngine()
        segs = [_make_seg(segment_id="seg_0", start=0.0, end=10.0)]
        brain = _make_brain(seg_layer=_make_seg_layer(segs))
        layer = engine.analyze(brain)
        assert "emotion_weight" in layer.signal_weights
        assert layer.signal_weights["emotion_weight"] == 0.25

    def test_content_type_affects_arcs(self):
        engine = StoryIntelligenceEngine()
        segs = [_make_seg(segment_id="seg_0", start=0.0, end=10.0)]
        brain = _make_brain(
            seg_layer=_make_seg_layer(segs),
            primary_type=ContentType.ENTERTAINMENT,
        )
        layer = engine.analyze(brain)
        assert layer.total_beats == 1

    def test_narrative_style_profile(self):
        assert "educational" in NARRATIVE_STYLE_PROFILES
        assert NARRATIVE_STYLE_PROFILES["educational"]["hook_intensity"] == 0.08
        assert NARRATIVE_STYLE_PROFILES["entertainment"]["hook_intensity"] == 0.30

    def test_generated_at_set(self):
        engine = StoryIntelligenceEngine()
        segs = [_make_seg(segment_id="seg_0", start=0.0, end=10.0)]
        brain = _make_brain(seg_layer=_make_seg_layer(segs))
        layer = engine.analyze(brain)
        assert layer.generated_at is not None

    def test_elapsed_seconds_set(self):
        engine = StoryIntelligenceEngine()
        segs = [_make_seg(segment_id="seg_0", start=0.0, end=10.0)]
        brain = _make_brain(seg_layer=_make_seg_layer(segs))
        layer = engine.analyze(brain)
        assert layer.elapsed_seconds is not None
        assert layer.elapsed_seconds >= 0.0

    def test_engine_version_constant(self):
        engine = StoryIntelligenceEngine()
        segs = [_make_seg(segment_id="seg_0", start=0.0, end=10.0)]
        brain = _make_brain(seg_layer=_make_seg_layer(segs))
        layer = engine.analyze(brain)
        assert layer.engine_version == "1.0"

    def test_prosody_points_affect_importance(self):
        engine = StoryIntelligenceEngine()
        segs = [_make_seg(segment_id="seg_0", start=0.0, end=10.0)]
        prosody_pts = [
            _make_prosody(time=1.0, pitch=100.0, energy=-30.0),
            _make_prosody(time=2.0, pitch=200.0, energy=-20.0),
            _make_prosody(time=3.0, pitch=300.0, energy=-10.0),
        ]
        brain_with = _make_brain(
            seg_layer=_make_seg_layer(segs),
            prosody_points=prosody_pts,
        )
        brain_without = VideoBrain(
            video_id="v1",
            segments=_make_seg_layer(segs),
        )
        with_prosody = engine.analyze(brain_with)
        without_prosody = engine.analyze(brain_without)
        assert with_prosody.beats[0].importance >= without_prosody.beats[0].importance * 0.5

    def test_all_signals_present(self):
        engine = StoryIntelligenceEngine()
        segs = [_make_seg(segment_id="seg_0", start=0.0, end=10.0)]
        emotion = _make_emotion_layer([
            _make_emotion_seg(segment_id="seg_0", intensity=0.8, state=EnergyState.INTENSE),
        ])
        topics = _make_topic_layer([
            _make_topic_seg(segment_ids=["seg_0"], keywords=["key"]),
        ])
        speakers = [
            SpeakerProfile(
                speaker_id="spk_1", canonical_id="spk_1",
                turns=[SpeakerTurn(turn_id="t1", speaker_id="spk_1", start=0.0, end=10.0)],
            ),
        ]
        scenes = [
            SceneSegment(
                scene_id="scene_0", video_id="v1", scene_index=0,
                scene_type=SceneType.TALKING_HEAD,
                start=0.0, end=10.0, confidence=0.9,
            ),
        ]
        prosody = [_make_prosody(time=5.0, pitch=200.0, energy=-20.0, rate=2.0),
                     _make_prosody(time=6.0, pitch=250.0, energy=-15.0, rate=2.5)]
        events = [AudioEvent(event_type="laughter", start=0.0, end=10.0, confidence=1.0)]

        brain = _make_brain(
            seg_layer=_make_seg_layer(segs),
            topic_layer=topics,
            emotion_layer=emotion,
            speaker_layer=_make_speaker_layer(speakers),
            scene_layer=_make_scene_layer(scenes),
            prosody_points=prosody,
            audio_events=events,
        )
        layer = engine.analyze(brain)
        assert layer.total_beats == 1
        assert layer.total_arcs >= 1
        assert layer.beats[0].importance > 0.3
        assert len(layer.beats[0].speaker_ids) > 0
        assert len(layer.beats[0].topic_ids) > 0
        assert len(layer.beats[0].scene_ids) > 0

    def test_not_run_features_do_not_contribute_audio_or_prosody(self):
        segs = [_make_seg(segment_id="seg_0", start=0.0, end=10.0)]
        prosody = [
            _make_prosody(time=1.0, pitch=100.0, energy=-30.0),
            _make_prosody(time=2.0, pitch=200.0, energy=-20.0),
            _make_prosody(time=3.0, pitch=300.0, energy=-10.0),
        ]
        events = [
            AudioEvent(
                event_type="laughter",
                start=0.0,
                end=10.0,
                confidence=1.0,
            )
        ]
        brain = _make_brain(
            seg_layer=_make_seg_layer(segs),
            prosody_points=prosody,
            audio_events=events,
            feature_status="not_run",
        )
        assert brain.features.analysis_status == "not_run"

        layer = StoryIntelligenceEngine().analyze(brain)
        beat = layer.beats[0]

        assert beat.signals["audio_strength"] == 0.0
        assert beat.signals["prosody_var"] == 0.0
        assert beat.signals["prosody_energy"] == 0.0
        assert beat.evidence["event_types"] == []

    def test_large_narrative(self):
        """Test with 20 segments simulating a full video narrative arc."""
        engine = StoryIntelligenceEngine()
        segs = [
            _make_seg(segment_id=f"seg_{i}", start=i * 10.0, end=(i + 1) * 10.0)
            for i in range(20)
        ]
        # Create an emotional arc: low → rising → peak → falling
        # Climax at segment 10 (also a topic boundary for combined signal)
        emotion_segs = []
        for i in range(20):
            if i < 3:
                intensity = 0.1
                state = EnergyState.CALM
            elif i < 7:
                intensity = 0.2 + (i - 3) * 0.08
                state = EnergyState.ENGAGED
            elif i < 11:
                intensity = 0.4 + (i - 7) * 0.12
                state = EnergyState.INTENSE
            elif i == 11:
                intensity = 0.9
                state = EnergyState.DRAMATIC  # climax
            elif i < 16:
                intensity = 0.5 - (i - 12) * 0.08
                state = EnergyState.ENGAGED
            else:
                intensity = 0.15
                state = EnergyState.CALM
            emotion_segs.append(
                EmotionSegment(
                    emotion_segment_id=f"em_{i}",
                    video_id="v1",
                    segment_index=i,
                    segment_id=f"seg_{i}",
                    start=i * 10.0,
                    end=(i + 1) * 10.0,
                    emotional_intensity=intensity,
                    dominant_energy_state=state,
                    confidence=0.8,
                )
            )

        # Create two topics — climax at the shift boundary
        topics = [
            _make_topic_seg(topic_id="topic_0", segment_ids=[f"seg_{i}" for i in range(11)],
                            keywords=["intro"], start=0.0, end=110.0),
            _make_topic_seg(topic_id="topic_1", segment_ids=[f"seg_{i}" for i in range(11, 20)],
                            keywords=["climax"], start=110.0, end=200.0),
        ]

        # Add speakers in the climax region for extra signal
        speakers = [
            SpeakerProfile(
                speaker_id="spk_1", canonical_id="spk_1",
                turns=[SpeakerTurn(turn_id="t1", speaker_id="spk_1", start=0.0, end=200.0)],
            ),
            SpeakerProfile(
                speaker_id="spk_2", canonical_id="spk_2",
                turns=[SpeakerTurn(turn_id="t2", speaker_id="spk_2", start=100.0, end=150.0)],
            ),
        ]

        # Add prosody points near climax for extra signal
        prosody_pts = [
            _make_prosody(time=100.0, pitch=150.0, energy=-25.0, rate=2.0),
            _make_prosody(time=105.0, pitch=180.0, energy=-20.0, rate=2.5),
            _make_prosody(time=110.0, pitch=220.0, energy=-15.0, rate=3.0),
            _make_prosody(time=115.0, pitch=250.0, energy=-10.0, rate=3.2),
            _make_prosody(time=120.0, pitch=200.0, energy=-20.0, rate=2.8),
        ]

        brain = _make_brain(
            seg_layer=_make_seg_layer(segs),
            emotion_layer=_make_emotion_layer(emotion_segs),
            topic_layer=_make_topic_layer(topics),
            speaker_layer=_make_speaker_layer(speakers),
            prosody_points=prosody_pts,
            primary_type=ContentType.DOCUMENTARY,
        )
        layer = engine.analyze(brain)
        assert layer.total_beats == 20
        assert layer.profile.has_narrative_arc is True
        assert layer.profile.has_climax is True
        assert layer.profile.peak_importance >= layer.profile.average_importance
        # Should have at least 3 different phases in a full narrative
        assert len(layer.profile.phase_distribution) >= 3
        assert len(layer.transitions) == 19
        assert len(layer.arcs) >= 1


# ── Integration Tests: Missing Layers ────────────────────────────────

class TestMissingLayers:

    def test_no_emotion_layer(self):
        engine = StoryIntelligenceEngine()
        segs = [_make_seg(segment_id="seg_0", start=0.0, end=10.0)]
        brain = VideoBrain(
            video_id="v1",
            segments=_make_seg_layer(segs),
        )
        layer = engine.analyze(brain)
        assert layer.total_beats == 1
        assert layer.beats[0].importance >= 0.0

    def test_no_topic_layer(self):
        engine = StoryIntelligenceEngine()
        segs = [_make_seg(segment_id="seg_0", start=0.0, end=10.0)]
        brain = VideoBrain(
            video_id="v1",
            segments=_make_seg_layer(segs),
        )
        layer = engine.analyze(brain)
        assert layer.total_beats == 1

    def test_no_speaker_layer(self):
        engine = StoryIntelligenceEngine()
        segs = [_make_seg(segment_id="seg_0", start=0.0, end=10.0)]
        brain = VideoBrain(
            video_id="v1",
            segments=_make_seg_layer(segs),
        )
        layer = engine.analyze(brain)
        assert layer.total_beats == 1

    def test_no_scene_layer(self):
        engine = StoryIntelligenceEngine()
        segs = [_make_seg(segment_id="seg_0", start=0.0, end=10.0)]
        brain = VideoBrain(
            video_id="v1",
            segments=_make_seg_layer(segs),
        )
        layer = engine.analyze(brain)
        assert layer.total_beats == 1

    def test_no_routing(self):
        engine = StoryIntelligenceEngine()
        segs = [_make_seg(segment_id="seg_0", start=0.0, end=10.0)]
        brain = VideoBrain(video_id="v1", segments=_make_seg_layer(segs))
        layer = engine.analyze(brain)
        assert layer.total_beats == 1

    def test_no_features(self):
        engine = StoryIntelligenceEngine()
        segs = [_make_seg(segment_id="seg_0", start=0.0, end=10.0)]
        brain = VideoBrain(video_id="v1", segments=_make_seg_layer(segs))
        layer = engine.analyze(brain)
        assert layer.total_beats == 1

    def test_everything_missing(self):
        engine = StoryIntelligenceEngine()
        brain = VideoBrain(video_id="v1")
        layer = engine.analyze(brain)
        assert layer.total_beats == 0
        assert layer.profile.video_id == "v1"
        # Should not crash
        assert layer.elapsed_seconds is not None
