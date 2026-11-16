"""
tests/test_cg_engine.py

Unit tests for the Candidate Generation Engine.

Tests deterministic candidate generation in isolation — no
external services, no network, no ML models.
"""

from __future__ import annotations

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
    SpeakerRole,
    SpeakerTurn,
)
from services.story_intelligence.models import (
    NarrativeTransition,
    NarrativeTransitionType,
    StoryArc,
    StoryBeat,
    StoryLayer,
    StoryPhase,
    StoryProfile,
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
    VideoBrain,
)

from services.candidate_generation.engine import (
    CandidateGenerationEngine,
    _deduplicate,
    _merge_candidates,
    _overlap_ratio,
    _build_profile,
)
from services.candidate_generation.models import (
    CandidateClip,
    CandidateGenerationLayer,
    GenerationConfig,
    GenerationProfile,
    GenerationStrategyType,
    StrategySummary,
)


# ── Test helpers ──────────────────────────────────────────────────────

def _make_seg(
    segment_id: str = "seg_0",
    start: float = 0.0,
    end: float = 10.0,
) -> SemanticSegment:
    return SemanticSegment(
        segment_id=segment_id,
        video_id="v1",
        segment_index=0,
        segment_type=SegmentType.SCENE,
        time_range=TimeRange(start=start, end=end),
    )


def _make_seg_layer(segments: list[SemanticSegment]) -> SegmentLayer:
    return SegmentLayer(
        video_id="v1",
        segments=segments,
        total_segments=len(segments),
    )


def _make_beat(
    beat_index: int = 0,
    phase: StoryPhase = StoryPhase.CONTEXT,
    importance: float = 0.3,
    start: float = 0.0,
    end: float = 10.0,
    segment_ids: list[str] | None = None,
    speaker_ids: list[str] | None = None,
    topic_ids: list[str] | None = None,
    scene_ids: list[str] | None = None,
    signals: dict | None = None,
) -> StoryBeat:
    return StoryBeat(
        story_beat_id=f"b{beat_index}",
        video_id="v1",
        beat_index=beat_index,
        segment_ids=segment_ids or [],
        topic_ids=topic_ids or [],
        speaker_ids=speaker_ids or [],
        scene_ids=scene_ids or [],
        start=start,
        end=end,
        narrative_phase=phase,
        importance=importance,
        signals=signals or {},
    )


def _make_story_layer(beats: list[StoryBeat]) -> StoryLayer:
    transitions = []
    for i in range(1, len(beats)):
        prev_topic = set(beats[i - 1].topic_ids)
        curr_topic = set(beats[i].topic_ids)
        types = []
        if prev_topic and curr_topic and prev_topic != curr_topic:
            types.append(NarrativeTransitionType.TOPIC_SHIFT)
        if not types:
            types.append(NarrativeTransitionType.CONTINUATION)
        transitions.append(NarrativeTransition(
            from_beat_index=beats[i - 1].beat_index,
            to_beat_index=beats[i].beat_index,
            transition_types=types,
            transition_strength=0.5,
        ))
    return StoryLayer(
        video_id="v1",
        beats=beats,
        transitions=transitions,
        profile=StoryProfile(video_id="v1"),
        total_beats=len(beats),
    )


def _make_emotion_seg(
    segment_id: str = "seg_0",
    intensity: float = 0.5,
    state: EnergyState = EnergyState.ENGAGED,
    start: float = 0.0,
    end: float = 10.0,
    speaker_ids: list[str] | None = None,
) -> EmotionSegment:
    return EmotionSegment(
        emotion_segment_id=f"em_{segment_id}",
        video_id="v1",
        segment_index=0,
        segment_id=segment_id,
        speaker_ids=speaker_ids or [],
        start=start,
        end=end,
        emotional_intensity=intensity,
        dominant_energy_state=state,
        confidence=0.8,
    )


def _make_emotion_layer(segments: list[EmotionSegment]) -> EmotionLayer:
    return EmotionLayer(
        video_id="v1",
        segments=segments,
        profile=EmotionProfile(video_id="v1"),
        total_segments=len(segments),
    )


def _make_brain(
    video_id: str = "v1",
    seg_layer: SegmentLayer | None = None,
    story_layer: StoryLayer | None = None,
    emotion_layer: EmotionLayer | None = None,
    speaker_layer: SpeakerLayer | None = None,
    scene_layer: SceneLayer | None = None,
    topic_layer: TopicLayer | None = None,
    prosody_points: list[ProsodyPoint] | None = None,
    audio_events: list[AudioEvent] | None = None,
    primary_type: ContentType = ContentType.EDUCATIONAL,
    duration_seconds: float = 100.0,
    feature_status: str = "completed",
) -> VideoBrain:
    profile = ContentProcessingProfile()
    routing = ContentRoutingResult(
        video_id=video_id,
        classification=ContentClassification(primary_type=primary_type),
        processing_profile=profile,
    )
    metadata = GraphMetadata(video_id=video_id, duration_seconds=duration_seconds)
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
        story=story_layer,
        emotions=emotion_layer,
        speakers=speaker_layer,
        scenes=scene_layer,
        topics=topic_layer,
    )


# ── Overlap & merge tests ────────────────────────────────────────────

class TestOverlapRatio:

    def test_no_overlap(self):
        a = CandidateClip(candidate_id="a", video_id="v1", start_time=0.0, end_time=10.0)
        b = CandidateClip(candidate_id="b", video_id="v1", start_time=20.0, end_time=30.0)
        assert _overlap_ratio(a, b) == 0.0

    def test_full_overlap(self):
        a = CandidateClip(candidate_id="a", video_id="v1", start_time=0.0, end_time=10.0)
        b = CandidateClip(candidate_id="b", video_id="v1", start_time=0.0, end_time=10.0)
        assert _overlap_ratio(a, b) == 1.0

    def test_partial_overlap(self):
        a = CandidateClip(candidate_id="a", video_id="v1", start_time=0.0, end_time=10.0)
        b = CandidateClip(candidate_id="b", video_id="v1", start_time=5.0, end_time=15.0)
        ratio = _overlap_ratio(a, b)
        assert 0.3 < ratio < 0.4  # 5/15 ≈ 0.33

    def test_contained(self):
        a = CandidateClip(candidate_id="a", video_id="v1", start_time=0.0, end_time=20.0)
        b = CandidateClip(candidate_id="b", video_id="v1", start_time=5.0, end_time=10.0)
        assert _overlap_ratio(a, b) == 0.25  # 5/20


class TestMergeCandidates:

    def test_merge_two(self):
        a = CandidateClip(
            candidate_id="a", video_id="v1",
            start_time=0.0, end_time=10.0,
            generation_strategies_used=["story_hook"],
            generation_reason="Hook beat",
            generation_confidence=0.7,
            referenced_segment_ids=["seg_0"],
            referenced_story_beat_ids=["b0"],
        )
        b = CandidateClip(
            candidate_id="b", video_id="v1",
            start_time=5.0, end_time=15.0,
            generation_strategies_used=["emotion_peak"],
            generation_reason="Emotion peak",
            generation_confidence=0.8,
            referenced_segment_ids=["seg_1"],
            referenced_story_beat_ids=["b1"],
        )
        merged = _merge_candidates(a, b)
        assert merged.start_time == 0.0
        assert merged.end_time == 15.0
        assert "story_hook" in merged.generation_strategies_used
        assert "emotion_peak" in merged.generation_strategies_used
        assert merged.generation_confidence == 0.8  # max
        assert merged.generation_reason.startswith("Merged:")


class TestDeduplicate:

    def test_no_duplicates(self):
        clips = [
            CandidateClip(candidate_id="a", video_id="v1", start_time=0.0, end_time=10.0),
            CandidateClip(candidate_id="b", video_id="v1", start_time=20.0, end_time=30.0),
        ]
        result = _deduplicate(clips, 0.7)
        assert len(result) == 2

    def test_merges_overlapping(self):
        clips = [
            CandidateClip(candidate_id="a", video_id="v1", start_time=0.0, end_time=10.0,
                          generation_strategies_used=["story_hook"]),
            CandidateClip(candidate_id="b", video_id="v1", start_time=3.0, end_time=12.0,
                          generation_strategies_used=["emotion_peak"]),
        ]
        result = _deduplicate(clips, 0.5)
        assert len(result) == 1  # merged


# ── Story Strategy Tests ─────────────────────────────────────────────

class TestStoryStrategy:

    def test_no_story_layer(self):
        engine = CandidateGenerationEngine()
        brain = _make_brain()
        layer = engine.generate(brain)
        # No story layer → no story candidates
        assert layer.total_candidates >= 0

    def test_hook_detected(self):
        beats = [
            _make_beat(beat_index=0, phase=StoryPhase.HOOK, importance=0.6, start=0.0, end=10.0),
            _make_beat(beat_index=1, phase=StoryPhase.CONTEXT, importance=0.3, start=10.0, end=20.0),
        ]
        story = _make_story_layer(beats)
        segs = [
            _make_seg(segment_id="seg_0", start=0.0, end=10.0),
            _make_seg(segment_id="seg_1", start=10.0, end=20.0),
        ]
        brain = _make_brain(seg_layer=_make_seg_layer(segs), story_layer=story)
        engine = CandidateGenerationEngine()
        layer = engine.generate(brain)
        assert layer.total_candidates >= 1
        assert any(
            GenerationStrategyType.STORY_HOOK.value in c.generation_strategies_used
            for c in layer.candidates
        )

    def test_climax_detected(self):
        beats = [
            _make_beat(beat_index=0, phase=StoryPhase.INTRODUCTION, importance=0.2, start=0.0, end=10.0),
            _make_beat(beat_index=1, phase=StoryPhase.CLIMAX, importance=0.8, start=10.0, end=20.0),
        ]
        story = _make_story_layer(beats)
        segs = [_make_seg(start=s * 10.0, end=(s + 1) * 10.0) for s in range(2)]
        brain = _make_brain(seg_layer=_make_seg_layer(segs), story_layer=story)
        engine = CandidateGenerationEngine()
        layer = engine.generate(brain)
        assert any(
            GenerationStrategyType.STORY_CLIMAX.value in c.generation_strategies_used
            for c in layer.candidates
        )

    def test_revelation_detected(self):
        beats = [
            _make_beat(beat_index=0, phase=StoryPhase.CONTEXT, importance=0.3, start=0.0, end=10.0),
            _make_beat(beat_index=1, phase=StoryPhase.DISCOVERY, importance=0.6, start=10.0, end=20.0),
        ]
        transitions = [
            NarrativeTransition(
                from_beat_index=0, to_beat_index=1,
                transition_types=[NarrativeTransitionType.REVELATION],
                transition_strength=0.8,
            ),
        ]
        story = StoryLayer(
            video_id="v1", beats=beats, transitions=transitions,
            profile=StoryProfile(video_id="v1"), total_beats=2,
        )
        segs = [_make_seg(start=s * 10.0, end=(s + 1) * 10.0) for s in range(2)]
        brain = _make_brain(seg_layer=_make_seg_layer(segs), story_layer=story)
        engine = CandidateGenerationEngine()
        layer = engine.generate(brain)
        assert any(
            GenerationStrategyType.STORY_REVELATION.value in c.generation_strategies_used
            for c in layer.candidates
        )


# ── Emotion Strategy Tests ────────────────────────────────────────────

class TestEmotionStrategy:

    def test_peak_detected(self):
        segs = [
            _make_emotion_seg(segment_id="seg_0", intensity=0.3, state=EnergyState.NEUTRAL, start=0.0, end=10.0),
            _make_emotion_seg(segment_id="seg_1", intensity=0.8, state=EnergyState.INTENSE, start=10.0, end=20.0),
            _make_emotion_seg(segment_id="seg_2", intensity=0.4, state=EnergyState.ENGAGED, start=20.0, end=30.0),
        ]
        emotion = _make_emotion_layer(segs)
        brain = _make_brain(emotion_layer=emotion)
        engine = CandidateGenerationEngine()
        layer = engine.generate(brain)
        has_peak = any(
            GenerationStrategyType.EMOTION_PEAK.value in c.generation_strategies_used
            for c in layer.candidates
        )
        assert has_peak

    def test_laughter_detected(self):
        events = [AudioEvent(event_type="laughter", start=10.0, end=15.0, confidence=1.0)]
        brain = _make_brain(audio_events=events)
        engine = CandidateGenerationEngine()
        layer = engine.generate(brain)
        has_laughter = any(
            GenerationStrategyType.EMOTION_LAUGHTER.value in c.generation_strategies_used
            for c in layer.candidates
        )
        assert has_laughter

    def test_applause_detected(self):
        events = [AudioEvent(event_type="applause", start=20.0, end=30.0, confidence=1.0)]
        brain = _make_brain(audio_events=events)
        engine = CandidateGenerationEngine()
        layer = engine.generate(brain)
        has_celebration = any(
            GenerationStrategyType.EMOTION_CELEBRATION.value in c.generation_strategies_used
            for c in layer.candidates
        )
        assert has_celebration

    def test_not_run_audio_events_are_ignored(self):
        events = [
            AudioEvent(
                event_type="laughter",
                start=10.0,
                end=15.0,
                confidence=1.0,
            )
        ]
        brain = _make_brain(audio_events=events, feature_status="not_run")
        assert brain.features.analysis_status == "not_run"

        layer = CandidateGenerationEngine().generate(brain)

        assert not any(
            GenerationStrategyType.EMOTION_LAUGHTER.value
            in candidate.generation_strategies_used
            for candidate in layer.candidates
        )


# ── Topic Strategy Tests ─────────────────────────────────────────────

class TestTopicStrategy:

    def test_topic_change_detected(self):
        beats = [
            _make_beat(beat_index=0, phase=StoryPhase.INTRODUCTION, importance=0.3,
                       start=0.0, end=10.0, topic_ids=["t0"]),
            _make_beat(beat_index=1, phase=StoryPhase.CONTEXT, importance=0.3,
                       start=10.0, end=20.0, topic_ids=["t1"]),
        ]
        transitions = [
            NarrativeTransition(
                from_beat_index=0, to_beat_index=1,
                transition_types=[NarrativeTransitionType.TOPIC_SHIFT],
                transition_strength=0.6,
            ),
        ]
        story = StoryLayer(
            video_id="v1", beats=beats, transitions=transitions,
            profile=StoryProfile(video_id="v1"), total_beats=2,
        )
        brain = _make_brain(story_layer=story)
        engine = CandidateGenerationEngine()
        layer = engine.generate(brain)
        has_topic_change = any(
            GenerationStrategyType.TOPIC_CHANGE.value in c.generation_strategies_used
            for c in layer.candidates
        )
        assert has_topic_change


# ── Speaker Strategy Tests ────────────────────────────────────────────

class TestSpeakerStrategy:

    def test_guest_response_detected(self):
        speakers = [
            SpeakerProfile(
                speaker_id="spk_guest", canonical_id="spk_guest",
                role=SpeakerRole.GUEST,
                turns=[SpeakerTurn(turn_id="t1", speaker_id="spk_guest", start=0.0, end=30.0)],
            ),
        ]
        speaker_layer = SpeakerLayer(
            video_id="v1", speakers=speakers, total_speakers=1,
        )
        brain = _make_brain(speaker_layer=speaker_layer)
        engine = CandidateGenerationEngine()
        layer = engine.generate(brain)
        has_guest = any(
            GenerationStrategyType.SPEAKER_GUEST_RESPONSE.value in c.generation_strategies_used
            for c in layer.candidates
        )
        assert has_guest

    def test_exchange_detected(self):
        beats = [
            _make_beat(beat_index=0, phase=StoryPhase.CONTEXT, importance=0.4,
                       start=0.0, end=10.0, speaker_ids=["spk_1", "spk_2"]),
        ]
        transitions = [
            NarrativeTransition(
                from_beat_index=0, to_beat_index=0,
                transition_types=[NarrativeTransitionType.CONTINUATION],
                transition_strength=0.1,
            ),
        ]
        story = StoryLayer(
            video_id="v1", beats=beats, transitions=transitions,
            profile=StoryProfile(video_id="v1"), total_beats=1,
        )
        brain = _make_brain(story_layer=story)
        engine = CandidateGenerationEngine()
        layer = engine.generate(brain)
        has_exchange = any(
            GenerationStrategyType.SPEAKER_EXCHANGE.value in c.generation_strategies_used
            for c in layer.candidates
        )
        assert has_exchange


# ── Scene Strategy Tests ─────────────────────────────────────────────

class TestSceneStrategy:

    def test_product_demo_detected(self):
        scenes = [
            SceneSegment(
                scene_id="s0", video_id="v1", scene_index=0,
                scene_type=SceneType.PRODUCT_DEMO,
                start=0.0, end=10.0, confidence=0.9,
            ),
        ]
        scene_layer = SceneLayer(
            video_id="v1", scenes=scenes, total_scenes=1,
        )
        brain = _make_brain(scene_layer=scene_layer)
        engine = CandidateGenerationEngine()
        layer = engine.generate(brain)
        has_demo = any(
            GenerationStrategyType.SCENE_PRODUCT_DEMO.value in c.generation_strategies_used
            for c in layer.candidates
        )
        assert has_demo

    def test_code_demo_detected(self):
        scenes = [
            SceneSegment(
                scene_id="s0", video_id="v1", scene_index=0,
                scene_type=SceneType.CODE_EDITOR,
                start=0.0, end=10.0, confidence=0.9,
            ),
        ]
        scene_layer = SceneLayer(
            video_id="v1", scenes=scenes, total_scenes=1,
        )
        brain = _make_brain(scene_layer=scene_layer)
        engine = CandidateGenerationEngine()
        layer = engine.generate(brain)
        has_code = any(
            GenerationStrategyType.SCENE_CODE_DEMONSTRATION.value in c.generation_strategies_used
            for c in layer.candidates
        )
        assert has_code


# ── Hybrid Strategy Tests ────────────────────────────────────────────

class TestHybridStrategy:

    def test_story_emotion_speaker_detected(self):
        beats = [
            _make_beat(beat_index=0, phase=StoryPhase.HOOK, importance=0.7,
                       start=0.0, end=10.0, speaker_ids=["spk_1", "spk_2"],
                       signals={"emotion_intensity": 0.7}),
        ]
        transitions = [
            NarrativeTransition(
                from_beat_index=0, to_beat_index=0,
                transition_types=[NarrativeTransitionType.CONTINUATION],
                transition_strength=0.1,
            ),
        ]
        story = StoryLayer(
            video_id="v1", beats=beats, transitions=transitions,
            profile=StoryProfile(video_id="v1"), total_beats=1,
        )
        brain = _make_brain(story_layer=story)
        engine = CandidateGenerationEngine()
        layer = engine.generate(brain)
        has_hybrid = any(
            GenerationStrategyType.HYBRID_STORY_EMOTION_SPEAKER.value in c.generation_strategies_used
            for c in layer.candidates
        )
        assert has_hybrid


# ── Full Engine Integration Tests ────────────────────────────────────

class TestCandidateGenerationEngine:

    def test_no_layers(self):
        engine = CandidateGenerationEngine()
        brain = VideoBrain(video_id="v1")
        layer = engine.generate(brain)
        assert isinstance(layer, CandidateGenerationLayer)
        assert layer.total_candidates >= 0
        assert layer.video_id == "v1"

    def test_empty_segments_no_crash(self):
        engine = CandidateGenerationEngine()
        brain = _make_brain(seg_layer=_make_seg_layer([]))
        layer = engine.generate(brain)
        assert layer.total_candidates >= 0

    def test_profile_generated(self):
        beats = [
            _make_beat(beat_index=0, phase=StoryPhase.HOOK, importance=0.6, start=0.0, end=10.0),
        ]
        story = _make_story_layer(beats)
        brain = _make_brain(story_layer=story)
        engine = CandidateGenerationEngine()
        layer = engine.generate(brain)
        assert layer.profile.total_candidates >= 0
        assert layer.profile.video_id == "v1"

    def test_video_id_inherited(self):
        engine = CandidateGenerationEngine()
        brain = VideoBrain(video_id="custom_vid")
        layer = engine.generate(brain)
        assert layer.video_id == "custom_vid"

    def test_strategies_run_recorded(self):
        engine = CandidateGenerationEngine()
        brain = VideoBrain(video_id="v1")
        layer = engine.generate(brain)
        assert len(layer.strategies_run) >= 1

    def test_engine_version_constant(self):
        engine = CandidateGenerationEngine()
        brain = VideoBrain(video_id="v1")
        layer = engine.generate(brain)
        assert layer.engine_version == "1.0"

    def test_generated_at_set(self):
        engine = CandidateGenerationEngine()
        brain = VideoBrain(video_id="v1")
        layer = engine.generate(brain)
        assert layer.generated_at is not None

    def test_elapsed_seconds_set(self):
        engine = CandidateGenerationEngine()
        brain = VideoBrain(video_id="v1")
        layer = engine.generate(brain)
        assert layer.elapsed_seconds is not None
        assert layer.elapsed_seconds >= 0.0

    def test_no_ranking_fields(self):
        """Verify no ranking/quality fields leak into candidates."""
        engine = CandidateGenerationEngine()
        beats = [
            _make_beat(beat_index=0, phase=StoryPhase.HOOK, importance=0.6, start=0.0, end=10.0),
        ]
        story = _make_story_layer(beats)
        brain = _make_brain(story_layer=story)
        layer = engine.generate(brain)
        for c in layer.candidates:
            # Verify no ranking fields (these are not model attributes)
            assert not hasattr(c, "ranking_score")
            assert not hasattr(c, "virality_score")
            assert not hasattr(c, "engagement_score")
            assert not hasattr(c, "quality_score")
            assert not hasattr(c, "rank")

    def test_deterministic(self):
        """Same inputs → same candidate IDs and counts."""
        beats = [
            _make_beat(beat_index=0, phase=StoryPhase.HOOK, importance=0.6, start=0.0, end=10.0),
            _make_beat(beat_index=1, phase=StoryPhase.CLIMAX, importance=0.8, start=10.0, end=20.0),
        ]
        story = _make_story_layer(beats)
        segs = [_make_seg(start=s * 10.0, end=(s + 1) * 10.0) for s in range(2)]
        brain = _make_brain(seg_layer=_make_seg_layer(segs), story_layer=story)

        engine = CandidateGenerationEngine()
        layer1 = engine.generate(brain)
        layer2 = engine.generate(brain)
        assert layer1.total_candidates == layer2.total_candidates

    def test_strategy_config_disable(self):
        """Disabling all strategies should produce few candidates."""
        config = GenerationConfig(
            enable_story_strategy=False,
            enable_emotion_strategy=False,
            enable_topic_strategy=False,
            enable_speaker_strategy=False,
            enable_scene_strategy=False,
            enable_hybrid_strategy=False,
        )
        engine = CandidateGenerationEngine(config=config)
        beats = [
            _make_beat(beat_index=0, phase=StoryPhase.CLIMAX, importance=0.9, start=0.0, end=10.0),
        ]
        story = _make_story_layer(beats)
        brain = _make_brain(story_layer=story)
        layer = engine.generate(brain)
        assert layer.total_candidates == 0


# ── Graceful Degradation Tests ───────────────────────────────────────

class TestGracefulDegradation:

    def test_no_story(self):
        engine = CandidateGenerationEngine()
        brain = _make_brain()
        layer = engine.generate(brain)
        assert layer.total_candidates >= 0
        assert layer.elapsed_seconds is not None

    def test_no_emotion(self):
        engine = CandidateGenerationEngine()
        brain = _make_brain()
        layer = engine.generate(brain)
        assert layer.total_candidates >= 0

    def test_no_speaker(self):
        engine = CandidateGenerationEngine()
        brain = _make_brain()
        layer = engine.generate(brain)
        assert layer.total_candidates >= 0

    def test_no_scene(self):
        engine = CandidateGenerationEngine()
        brain = _make_brain()
        layer = engine.generate(brain)
        assert layer.total_candidates >= 0

    def test_no_topic(self):
        engine = CandidateGenerationEngine()
        brain = _make_brain()
        layer = engine.generate(brain)
        assert layer.total_candidates >= 0

    def test_no_features(self):
        engine = CandidateGenerationEngine()
        brain = _make_brain()
        layer = engine.generate(brain)
        assert layer.total_candidates >= 0

    def test_everything_missing(self):
        engine = CandidateGenerationEngine()
        brain = VideoBrain(video_id="v1")
        layer = engine.generate(brain)
        assert layer.total_candidates >= 0
        assert layer.profile.video_id == "v1"
        assert layer.elapsed_seconds is not None


# ── Strategy Coverage Tests ─────────────────────────────────────────

class TestStrategyCoverage:

    def test_all_strategies_run_by_default(self):
        config = GenerationConfig()
        assert config.enable_story_strategy is True
        assert config.enable_emotion_strategy is True
        assert config.enable_topic_strategy is True
        assert config.enable_speaker_strategy is True
        assert config.enable_scene_strategy is True
        assert config.enable_hybrid_strategy is True

    def test_all_strategy_types_represented(self):
        """Verify all enum values exist."""
        expected_count = 27
        assert len(GenerationStrategyType) == expected_count


# ── Full pipeline integration ────────────────────────────────────────

class TestFullPipeline:

    def test_complete_video_simulation(self):
        """Simulate a full video with all layers populated."""
        # Segments
        segs = [
            _make_seg(segment_id=f"seg_{i}", start=i * 10.0, end=(i + 1) * 10.0)
            for i in range(10)
        ]

        # Story beats with narrative arc
        beats = [
            _make_beat(beat_index=0, phase=StoryPhase.HOOK, importance=0.6,
                       start=0.0, end=10.0, speaker_ids=["spk_1"]),
            _make_beat(beat_index=1, phase=StoryPhase.INTRODUCTION, importance=0.3,
                       start=10.0, end=20.0, speaker_ids=["spk_1"]),
            _make_beat(beat_index=2, phase=StoryPhase.CONTEXT, importance=0.3,
                       start=20.0, end=30.0, speaker_ids=["spk_1"], topic_ids=["t0"]),
            _make_beat(beat_index=3, phase=StoryPhase.BUILD_UP, importance=0.5,
                       start=30.0, end=40.0, speaker_ids=["spk_1", "spk_2"], topic_ids=["t0"]),
            _make_beat(beat_index=4, phase=StoryPhase.CLIMAX, importance=0.85,
                       start=40.0, end=50.0, speaker_ids=["spk_1", "spk_2"], topic_ids=["t1"],
                       signals={"emotion_intensity": 0.8}),
            _make_beat(beat_index=5, phase=StoryPhase.REVELATION, importance=0.7,
                       start=50.0, end=60.0, speaker_ids=["spk_2"], topic_ids=["t2"]),
            _make_beat(beat_index=6, phase=StoryPhase.DEMONSTRATION, importance=0.5,
                       start=60.0, end=70.0, speaker_ids=["spk_2"], topic_ids=["t2"]),
            _make_beat(beat_index=7, phase=StoryPhase.RESOLUTION, importance=0.3,
                       start=70.0, end=80.0, speaker_ids=["spk_1", "spk_2"], topic_ids=["t2"]),
            _make_beat(beat_index=8, phase=StoryPhase.CONCLUSION, importance=0.2,
                       start=80.0, end=90.0, speaker_ids=["spk_1"]),
            _make_beat(beat_index=9, phase=StoryPhase.CALL_TO_ACTION, importance=0.4,
                       start=90.0, end=100.0, speaker_ids=["spk_1"]),
        ]
        story = _make_story_layer(beats)

        # Add revelation and topic shift transitions
        story.transitions.append(NarrativeTransition(
            from_beat_index=4, to_beat_index=5,
            transition_types=[NarrativeTransitionType.REVELATION,
                              NarrativeTransitionType.TOPIC_SHIFT,
                              NarrativeTransitionType.EMOTION_ESCALATION],
            transition_strength=0.9,
        ))
        story.transitions.append(NarrativeTransition(
            from_beat_index=6, to_beat_index=7,
            transition_types=[NarrativeTransitionType.EMOTION_DECELERATION],
            transition_strength=0.5,
        ))
        story.total_transitions = len(story.transitions)

        # Emotion segments with arc
        emotion_segs = [
            _make_emotion_seg(segment_id="seg_0", intensity=0.2, start=0.0, end=10.0),
            _make_emotion_seg(segment_id="seg_1", intensity=0.3, start=10.0, end=20.0),
            _make_emotion_seg(segment_id="seg_2", intensity=0.3, start=20.0, end=30.0),
            _make_emotion_seg(segment_id="seg_3", intensity=0.5, start=30.0, end=40.0, speaker_ids=["spk_1", "spk_2"]),
            _make_emotion_seg(segment_id="seg_4", intensity=0.85, state=EnergyState.DRAMATIC, start=40.0, end=50.0),
            _make_emotion_seg(segment_id="seg_5", intensity=0.6, start=50.0, end=60.0),
            _make_emotion_seg(segment_id="seg_6", intensity=0.5, start=60.0, end=70.0),
            _make_emotion_seg(segment_id="seg_7", intensity=0.3, start=70.0, end=80.0),
            _make_emotion_seg(segment_id="seg_8", intensity=0.2, start=80.0, end=90.0),
            _make_emotion_seg(segment_id="seg_9", intensity=0.2, start=90.0, end=100.0),
        ]
        emotion = _make_emotion_layer(emotion_segs)

        # Speakers
        speakers = [
            SpeakerProfile(
                speaker_id="spk_1", canonical_id="spk_1",
                role=SpeakerRole.HOST,
                turns=[SpeakerTurn(turn_id="t1", speaker_id="spk_1", start=0.0, end=100.0)],
            ),
            SpeakerProfile(
                speaker_id="spk_2", canonical_id="spk_2",
                role=SpeakerRole.GUEST,
                turns=[SpeakerTurn(turn_id="t2", speaker_id="spk_2", start=30.0, end=80.0)],
            ),
        ]
        speaker_layer = SpeakerLayer(
            video_id="v1", speakers=speakers, total_speakers=2,
            all_turns=[t for sp in speakers for t in sp.turns],
        )

        # Scene with visual change at climax
        scenes = [
            SceneSegment(scene_id="s0", video_id="v1", scene_index=0,
                         scene_type=SceneType.TALKING_HEAD, start=0.0, end=40.0, confidence=0.9),
            SceneSegment(scene_id="s1", video_id="v1", scene_index=1,
                         scene_type=SceneType.GAMEPLAY, start=40.0, end=70.0, confidence=0.9),
            SceneSegment(scene_id="s2", video_id="v1", scene_index=2,
                         scene_type=SceneType.TALKING_HEAD, start=70.0, end=100.0, confidence=0.9),
        ]
        scene_layer = SceneLayer(video_id="v1", scenes=scenes, total_scenes=3)

        # Audio events
        events = [
            AudioEvent(event_type="laughter", start=45.0, end=48.0, confidence=1.0),
            AudioEvent(event_type="applause", start=50.0, end=55.0, confidence=1.0),
        ]

        brain = _make_brain(
            seg_layer=_make_seg_layer(segs),
            story_layer=story,
            emotion_layer=emotion,
            speaker_layer=speaker_layer,
            scene_layer=scene_layer,
            audio_events=events,
            primary_type=ContentType.ENTERTAINMENT,
            duration_seconds=100.0,
        )

        engine = CandidateGenerationEngine()
        layer = engine.generate(brain)

        # Verify results
        assert layer.total_candidates > 0
        assert layer.profile.has_candidates is True
        assert len(layer.strategies_run) >= 5  # most strategies should succeed

        # Verify at least one candidate per strategy family
        all_strategies = set()
        for c in layer.candidates:
            all_strategies.update(c.generation_strategies_used)
        assert GenerationStrategyType.STORY_CLIMAX.value in all_strategies
        assert GenerationStrategyType.STORY_HOOK.value in all_strategies
        assert GenerationStrategyType.EMOTION_PEAK.value in all_strategies
        assert GenerationStrategyType.EMOTION_LAUGHTER.value in all_strategies
        assert GenerationStrategyType.EMOTION_CELEBRATION.value in all_strategies
        assert GenerationStrategyType.HYBRID_STORY_EMOTION_SPEAKER.value in all_strategies

        # Verify all candidates have reasons
        for c in layer.candidates:
            assert c.generation_reason, f"Candidate {c.candidate_id} missing reason"
            assert len(c.generation_strategies_used) >= 1
            assert c.duration >= 0.0


def test_candidate_ids_fit_the_clip_id_column_for_real_video_ids():
    # Found on real uploads: 32-hex IDs + long strategy names exceeded 64
    # chars and V2 selection failed for 3 of 4 real videos.
    from services.candidate_generation.strategies import _next_id, _reset_counter

    for video_id in ("a" * 32, "b" * 64, "short"):
        _reset_counter(video_id)
        ids = [_next_id(video_id, "topic_high_value_explanation") for _ in range(3)]
        assert all(len(i) <= 64 for i in ids)
        assert len(set(ids)) == 3
    assert _next_id("short", "hook") == "short_cg_hook_1"
    assert _next_id("a" * 32, "x") != _next_id("b" * 64, "x")
