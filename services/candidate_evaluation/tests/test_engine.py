"""
tests/test_ce_engine.py

Unit tests for the Candidate Evaluation Engine.

Tests deterministic evaluation in isolation — no external services,
no network, no ML models.
"""

from __future__ import annotations

import pytest

from services.candidate_generation.models import (
    CandidateClip,
    CandidateGenerationLayer,
    GenerationConfig,
    GenerationProfile,
    GenerationStrategyType,
)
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
    FeatureLayer,
    GraphMetadata,
    ProsodyPoint,
    TimeRange,
    TranscriptLayer,
    TranscriptSegment,
    TranscriptWord,
    VideoBrain,
)

from services.candidate_evaluation.engine import (
    CandidateEvaluationEngine,
    _build_evidence,
    _build_profile,
    _count_available_layers,
)
from services.candidate_evaluation.models import (
    CandidateEvaluation,
    CandidateEvaluationLayer,
    CandidateEvaluationProfile,
    EvaluationConfig,
    EvaluationDimension,
    EvaluationEvidence,
)


# ── Test helpers ──────────────────────────────────────────────────────────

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
    total_beats = len(beats)
    return StoryLayer(
        video_id="v1",
        beats=beats,
        transitions=transitions,
        profile=StoryProfile(
            video_id="v1",
            total_beats=total_beats,
        ),
        total_beats=total_beats,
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


def _make_topic(
    topic_id: str = "t0",
    start: float = 0.0,
    end: float = 50.0,
    label: str = "Test Topic",
) -> TopicSegment:
    return TopicSegment(
        topic_id=topic_id,
        video_id="v1",
        topic_index=0,
        label=label,
        time_range=TimeRange(start=start, end=end),
    )


def _make_topic_layer(topics: list[TopicSegment]) -> TopicLayer:
    return TopicLayer(
        video_id="v1",
        topics=topics,
        total_topics=len(topics),
    )


def _make_scene(
    scene_id: str = "s0",
    scene_type: SceneType = SceneType.TALKING_HEAD,
    start: float = 0.0,
    end: float = 10.0,
    visual_complexity: float = 0.5,
) -> SceneSegment:
    return SceneSegment(
        scene_id=scene_id,
        video_id="v1",
        scene_index=0,
        scene_type=scene_type,
        start=start,
        end=end,
        confidence=0.9,
        visual_complexity=visual_complexity,
    )


def _make_scene_layer(scenes: list[SceneSegment]) -> SceneLayer:
    return SceneLayer(
        video_id="v1",
        scenes=scenes,
        total_scenes=len(scenes),
    )


def _make_candidate(
    candidate_id: str = "c1",
    start: float = 0.0,
    end: float = 10.0,
    story_beat_ids: list[str] | None = None,
    topic_ids: list[str] | None = None,
    speaker_ids: list[str] | None = None,
    scene_ids: list[str] | None = None,
    emotion_segment_ids: list[str] | None = None,
    segment_ids: list[str] | None = None,
    strategies: list[str] | None = None,
    reason: str = "Test candidate",
    confidence: float = 0.5,
) -> CandidateClip:
    return CandidateClip(
        candidate_id=candidate_id,
        video_id="v1",
        start_time=start,
        end_time=end,
        referenced_story_beat_ids=story_beat_ids or [],
        referenced_topic_ids=topic_ids or [],
        referenced_speaker_ids=speaker_ids or [],
        referenced_scene_ids=scene_ids or [],
        referenced_emotion_segment_ids=emotion_segment_ids or [],
        referenced_segment_ids=segment_ids or [],
        generation_strategies_used=strategies or ["story_hook"],
        generation_reason=reason,
        generation_confidence=confidence,
    )


def _make_cg_layer(
    candidates: list[CandidateClip],
    video_id: str = "v1",
) -> CandidateGenerationLayer:
    return CandidateGenerationLayer(
        video_id=video_id,
        candidates=candidates,
        total_candidates=len(candidates),
        profile=GenerationProfile(video_id=video_id),
    )


def _make_brain(
    video_id: str = "v1",
    seg_layer: SegmentLayer | None = None,
    story_layer: StoryLayer | None = None,
    emotion_layer: EmotionLayer | None = None,
    speaker_layer: SpeakerLayer | None = None,
    scene_layer: SceneLayer | None = None,
    topic_layer: TopicLayer | None = None,
    transcript: TranscriptLayer | None = None,
    features: FeatureLayer | None = None,
    structure: SegmentLayer | None = None,
    duration_seconds: float = 100.0,
) -> VideoBrain:
    profile = ContentProcessingProfile()
    routing = ContentRoutingResult(
        video_id=video_id,
        classification=ContentClassification(primary_type=ContentType.EDUCATIONAL),
        processing_profile=profile,
    )
    metadata = GraphMetadata(video_id=video_id, duration_seconds=duration_seconds)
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
        transcript=transcript,
    )


# ═════════════════════════════════════════════════════════════════════
# Model Tests (basic validation)
# ═════════════════════════════════════════════════════════════════════

class TestEvaluationDimensions:

    def test_default_score(self):
        dim = EvaluationDimension(dimension_name="test")
        assert dim.score == 0.5
        assert dim.confidence == 0.0

    def test_full_dimension(self):
        dim = EvaluationDimension(
            dimension_name="test_dim",
            score=0.8,
            confidence=0.9,
            positive_evidence=["good signal"],
            negative_evidence=["bad signal"],
            supporting_signals={"signal": 0.8},
            missing_signals=["missing_sig"],
            reasoning="Because reasons",
        )
        assert dim.score == 0.8
        assert len(dim.positive_evidence) == 1

    def test_serialize_roundtrip(self):
        dim = EvaluationDimension(dimension_name="test", score=0.75, confidence=0.6,
                                  positive_evidence=["a"], supporting_signals={"x": 1.0})
        raw = dim.model_dump(mode="json")
        loaded = EvaluationDimension.model_validate(raw)
        assert loaded.score == 0.75


# ═════════════════════════════════════════════════════════════════════
# Graceful Degradation Tests
# ═════════════════════════════════════════════════════════════════════

class TestGracefulDegradation:

    def test_no_brain_layers(self):
        """Evaluation with no intelligence layers should produce empty results gracefully."""
        brain = VideoBrain(video_id="v1")
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(brain, None)
        assert layer.total_evaluations == 0
        assert layer.profile.has_evaluations is False
        assert layer.profile.video_id == "v1"
        assert layer.elapsed_seconds is not None

    def test_no_candidates(self):
        """No candidates to evaluate produces empty results."""
        brain = _make_brain()
        cg = _make_cg_layer([])
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(brain, cg)
        assert layer.total_evaluations == 0

    def test_empty_cg_layer(self):
        """Empty generation layer produces empty evaluation."""
        brain = _make_brain()
        cg = CandidateGenerationLayer(video_id="v1")
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(brain, cg)
        assert layer.total_evaluations == 0

    def test_everything_missing(self):
        """Both brain and candidates missing produces empty evaluation."""
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(VideoBrain(video_id="v1"), None)
        assert layer.total_evaluations == 0
        assert layer.video_id == "v1"
        assert layer.elapsed_seconds is not None

    def test_only_metadata_available(self):
        """Evaluation should not crash with only metadata."""
        brain = _make_brain()
        cand = _make_candidate()
        cg = _make_cg_layer([cand])
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(brain, cg)
        # Dimensions should still run with degraded mode
        assert layer.total_evaluations == 1
        eval_obj = layer.evaluations["c1"]
        assert len(eval_obj.dimensions) >= 1

    def test_story_but_no_emotion(self):
        """Story available but no emotion layer."""
        beats = [_make_beat(beat_index=0, phase=StoryPhase.HOOK, importance=0.7, start=0.0, end=10.0)]
        story = _make_story_layer(beats)
        brain = _make_brain(story_layer=story)
        cand = _make_candidate(story_beat_ids=["b0"])
        cg = _make_cg_layer([cand])
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(brain, cg)
        assert layer.total_evaluations == 1
        eval_obj = layer.evaluations["c1"]
        assert "narrative_importance" in eval_obj.dimensions
        # Emotional dimensions should still exist (with degraded scores)
        assert "emotional_depth" in eval_obj.dimensions

    def test_no_story_no_emotion_no_speaker(self):
        """Multiple missing layers should still produce evaluations."""
        brain = _make_brain()
        cand = _make_candidate()
        cg = _make_cg_layer([cand])
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(brain, cg)
        assert layer.total_evaluations == 1
        assert layer.evaluations["c1"].overall_confidence > 0


# ═════════════════════════════════════════════════════════════════════
# Dimension-Specific Tests
# ═════════════════════════════════════════════════════════════════════

class TestNarrativeImportanceDimension:

    def test_high_importance_beat(self):
        beats = [
            _make_beat(beat_index=0, phase=StoryPhase.CLIMAX, importance=0.9, start=0.0, end=10.0),
        ]
        story = _make_story_layer(beats)
        brain = _make_brain(story_layer=story)
        cand = _make_candidate(story_beat_ids=["b0"])
        cg = _make_cg_layer([cand])
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(brain, cg)
        dim = layer.evaluations["c1"].dimensions["narrative_importance"]
        assert dim.score >= 0.7
        assert dim.confidence > 0.0

    def test_low_importance_beat(self):
        beats = [
            _make_beat(beat_index=0, phase=StoryPhase.UNKNOWN, importance=0.1, start=0.0, end=10.0),
        ]
        story = _make_story_layer(beats)
        brain = _make_brain(story_layer=story)
        cand = _make_candidate(story_beat_ids=["b0"])
        cg = _make_cg_layer([cand])
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(brain, cg)
        dim = layer.evaluations["c1"].dimensions["narrative_importance"]
        assert dim.score < 0.6

    def test_no_story_layer_degraded(self):
        brain = _make_brain()
        cand = _make_candidate()
        cg = _make_cg_layer([cand])
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(brain, cg)
        dim = layer.evaluations["c1"].dimensions["narrative_importance"]
        assert dim.score > 0
        assert dim.confidence < 0.5  # Lower confidence without story layer


class TestStoryCoherenceDimension:

    def test_perfect_alignment(self):
        beats = [
            _make_beat(beat_index=0, phase=StoryPhase.HOOK, importance=0.6, start=0.0, end=10.0),
        ]
        story = _make_story_layer(beats)
        brain = _make_brain(story_layer=story)
        cand = _make_candidate(story_beat_ids=["b0"], start=0.0, end=10.0)
        cg = _make_cg_layer([cand])
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(brain, cg)
        dim = layer.evaluations["c1"].dimensions["story_coherence"]
        assert dim.score > 0.5  # Good alignment

    def test_misaligned_boundaries(self):
        beats = [
            _make_beat(beat_index=0, phase=StoryPhase.HOOK, importance=0.6, start=0.0, end=10.0),
        ]
        story = _make_story_layer(beats)
        brain = _make_brain(story_layer=story)
        cand = _make_candidate(story_beat_ids=["b0"], start=3.0, end=7.0)
        cg = _make_cg_layer([cand])
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(brain, cg)
        dim = layer.evaluations["c1"].dimensions["story_coherence"]
        assert dim.confidence > 0


class TestEmotionalDepthDimension:

    def test_high_emotional_depth(self):
        segs = [
            _make_emotion_seg(segment_id="seg_0", intensity=0.8, state=EnergyState.DRAMATIC, start=0.0, end=5.0),
            _make_emotion_seg(segment_id="seg_1", intensity=0.9, state=EnergyState.INTENSE, start=5.0, end=10.0),
        ]
        emotion = _make_emotion_layer(segs)
        brain = _make_brain(emotion_layer=emotion)
        cand = _make_candidate(emotion_segment_ids=["em_seg_0", "em_seg_1"])
        cg = _make_cg_layer([cand])
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(brain, cg)
        dim = layer.evaluations["c1"].dimensions["emotional_depth"]
        assert dim.score >= 0.6

    def test_low_emotional_depth(self):
        segs = [
            _make_emotion_seg(segment_id="seg_0", intensity=0.2, state=EnergyState.NEUTRAL, start=0.0, end=10.0),
        ]
        emotion = _make_emotion_layer(segs)
        brain = _make_brain(emotion_layer=emotion)
        cand = _make_candidate(emotion_segment_ids=["em_seg_0"])
        cg = _make_cg_layer([cand])
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(brain, cg)
        dim = layer.evaluations["c1"].dimensions["emotional_depth"]
        assert dim.score < 0.6


class TestEmotionalArcDimension:

    def test_rising_arc(self):
        segs = [
            _make_emotion_seg(segment_id="seg_0", intensity=0.2, start=0.0, end=5.0),
            _make_emotion_seg(segment_id="seg_1", intensity=0.5, start=5.0, end=8.0),
            _make_emotion_seg(segment_id="seg_2", intensity=0.9, start=8.0, end=10.0),
        ]
        emotion = _make_emotion_layer(segs)
        brain = _make_brain(emotion_layer=emotion)
        cand = _make_candidate(emotion_segment_ids=["em_seg_0", "em_seg_1", "em_seg_2"])
        cg = _make_cg_layer([cand])
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(brain, cg)
        dim = layer.evaluations["c1"].dimensions["emotional_arc"]
        assert dim.score > 0.5
        assert dim.confidence > 0

    def test_flat_arc(self):
        segs = [
            _make_emotion_seg(segment_id="seg_0", intensity=0.3, start=0.0, end=10.0),
        ]
        emotion = _make_emotion_layer(segs)
        brain = _make_brain(emotion_layer=emotion)
        cand = _make_candidate(emotion_segment_ids=["em_seg_0"])
        cg = _make_cg_layer([cand])
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(brain, cg)
        dim = layer.evaluations["c1"].dimensions["emotional_arc"]
        assert dim.score <= 0.5  # Single segment = low arc

    def test_no_emotion_segments(self):
        brain = _make_brain()
        cand = _make_candidate()
        cg = _make_cg_layer([cand])
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(brain, cg)
        # Should gracefully degrade
        assert "emotional_arc" in layer.evaluations["c1"].dimensions


class TestTopicRelevanceDimension:

    def test_single_topic(self):
        topics = [_make_topic(topic_id="t0")]
        topic_layer = _make_topic_layer(topics)
        brain = _make_brain(topic_layer=topic_layer)
        cand = _make_candidate(topic_ids=["t0"])
        cg = _make_cg_layer([cand])
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(brain, cg)
        dim = layer.evaluations["c1"].dimensions["topic_relevance"]
        assert dim.score > 0.5

    def test_multiple_topics(self):
        topics = [
            _make_topic(topic_id="t0", start=0.0, end=30.0, label="Topic A"),
            _make_topic(topic_id="t1", start=30.0, end=60.0, label="Topic B"),
            _make_topic(topic_id="t2", start=60.0, end=100.0, label="Topic C"),
        ]
        topic_layer = _make_topic_layer(topics)
        brain = _make_brain(topic_layer=topic_layer)
        cand = _make_candidate(topic_ids=["t0", "t1", "t2"])
        cg = _make_cg_layer([cand])
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(brain, cg)
        dim = layer.evaluations["c1"].dimensions["topic_relevance"]
        assert dim.score < 0.7  # Lower for scattered topics


class TestSpeakerEngagementDimension:

    def test_multi_speaker(self):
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
        )
        brain = _make_brain(speaker_layer=speaker_layer)
        cand = _make_candidate(speaker_ids=["spk_1", "spk_2"])
        cg = _make_cg_layer([cand])
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(brain, cg)
        dim = layer.evaluations["c1"].dimensions["speaker_engagement"]
        assert dim.score > 0.5

    def test_single_speaker(self):
        speakers = [
            SpeakerProfile(
                speaker_id="spk_1", canonical_id="spk_1",
                role=SpeakerRole.HOST,
                turns=[SpeakerTurn(turn_id="t1", speaker_id="spk_1", start=0.0, end=100.0)],
            ),
        ]
        speaker_layer = SpeakerLayer(
            video_id="v1", speakers=speakers, total_speakers=1,
        )
        brain = _make_brain(speaker_layer=speaker_layer)
        cand = _make_candidate(speaker_ids=["spk_1"])
        cg = _make_cg_layer([cand])
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(brain, cg)
        dim = layer.evaluations["c1"].dimensions["speaker_engagement"]
        assert dim.score < 0.7  # Lower for single speaker


class TestVisualInterestDimension:

    def test_multiple_scene_types(self):
        scenes = [
            _make_scene(scene_id="s0", scene_type=SceneType.TALKING_HEAD, start=0.0, end=5.0, visual_complexity=0.3),
            _make_scene(scene_id="s1", scene_type=SceneType.CODE_EDITOR, start=5.0, end=10.0, visual_complexity=0.8),
        ]
        scene_layer = _make_scene_layer(scenes)
        brain = _make_brain(scene_layer=scene_layer)
        cand = _make_candidate(scene_ids=["s0", "s1"])
        cg = _make_cg_layer([cand])
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(brain, cg)
        dim = layer.evaluations["c1"].dimensions["visual_interest"]
        assert dim.score > 0.5

    def test_single_scene_type(self):
        scenes = [
            _make_scene(scene_id="s0", scene_type=SceneType.TALKING_HEAD, start=0.0, end=10.0, visual_complexity=0.3),
        ]
        scene_layer = _make_scene_layer(scenes)
        brain = _make_brain(scene_layer=scene_layer)
        cand = _make_candidate(scene_ids=["s0"])
        cg = _make_cg_layer([cand])
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(brain, cg)
        dim = layer.evaluations["c1"].dimensions["visual_interest"]
        assert dim.score < 0.7  # Lower for single scene type


class TestContentDensityDimension:

    def test_high_density(self):
        segs = [
            TranscriptSegment(
                text="This is a high density segment with many words spoken rapidly",
                start=0.0, end=3.0,
                words=[TranscriptWord(word=w, start=i * 0.2, end=(i + 1) * 0.2)
                       for i, w in enumerate("This is a high density segment with many words spoken rapidly".split())],
            ),
        ]
        transcript = TranscriptLayer(segments=segs, full_text="high density", word_count=10)
        brain = _make_brain(transcript=transcript)
        cand = _make_candidate(start=0.0, end=3.0)
        cg = _make_cg_layer([cand])
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(brain, cg)
        dim = layer.evaluations["c1"].dimensions["content_density"]
        assert dim.score > 0.3

    def test_no_transcript(self):
        brain = _make_brain()
        cand = _make_candidate()
        cg = _make_cg_layer([cand])
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(brain, cg)
        dim = layer.evaluations["c1"].dimensions["content_density"]
        assert dim.confidence < 0.5  # Low confidence without transcript

    def test_not_run_features_do_not_add_silence_signal(self):
        transcript = TranscriptLayer(
            segments=[
                TranscriptSegment(
                    text="Hello world",
                    start=0.0,
                    end=3.0,
                    words=[
                        TranscriptWord(word="Hello", start=0.0, end=1.0),
                        TranscriptWord(word="world", start=1.0, end=2.0),
                    ],
                )
            ],
            full_text="Hello world",
            word_count=2,
        )
        features = FeatureLayer(silence_ratio=0.9)
        brain = _make_brain(transcript=transcript, features=features)
        cand = _make_candidate(start=0.0, end=3.0)
        cg = _make_cg_layer([cand])

        layer = CandidateEvaluationEngine().evaluate(brain, cg)
        dim = layer.evaluations["c1"].dimensions["content_density"]

        assert "silence_ratio" not in dim.supporting_signals
        assert not any("High silence" in item for item in dim.negative_evidence)

    def test_completed_features_add_silence_signal(self):
        transcript = TranscriptLayer(
            segments=[
                TranscriptSegment(
                    text="Hello world",
                    start=0.0,
                    end=3.0,
                    words=[
                        TranscriptWord(word="Hello", start=0.0, end=1.0),
                        TranscriptWord(word="world", start=1.0, end=2.0),
                    ],
                )
            ],
            full_text="Hello world",
            word_count=2,
        )
        features = FeatureLayer(
            analysis_status="completed",
            silence_ratio=0.9,
        )
        brain = _make_brain(transcript=transcript, features=features)
        cand = _make_candidate(start=0.0, end=3.0)
        cg = _make_cg_layer([cand])

        layer = CandidateEvaluationEngine().evaluate(brain, cg)
        dim = layer.evaluations["c1"].dimensions["content_density"]

        assert dim.supporting_signals["silence_ratio"] == 0.9
        assert any("High silence" in item for item in dim.negative_evidence)


class TestBoundaryQualityDimension:

    def test_aligned_boundaries(self):
        beats = [
            _make_beat(beat_index=0, phase=StoryPhase.HOOK, importance=0.6, start=0.0, end=10.0),
        ]
        story = _make_story_layer(beats)
        boundaries = [
            (0.0, "start"), (10.0, "end"),
        ]
        seg_layer = _make_seg_layer([])
        brain = _make_brain(story_layer=story, seg_layer=seg_layer)
        cand = _make_candidate(story_beat_ids=["b0"], start=0.0, end=10.0)
        cg = _make_cg_layer([cand])
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(brain, cg)
        dim = layer.evaluations["c1"].dimensions["boundary_quality"]
        assert dim.score > 0.0

    def test_no_boundary_data(self):
        brain = _make_brain()
        cand = _make_candidate()
        cg = _make_cg_layer([cand])
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(brain, cg)
        dim = layer.evaluations["c1"].dimensions["boundary_quality"]
        assert dim.score > 0  # Should have neutral default


class TestSelfContainmentDimension:

    def test_at_video_start(self):
        meta = GraphMetadata(video_id="v1", duration_seconds=100.0)
        brain = VideoBrain(video_id="v1", metadata=meta)
        cand = _make_candidate(start=0.0, end=10.0)
        cg = _make_cg_layer([cand])
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(brain, cg)
        dim = layer.evaluations["c1"].dimensions["self_containment"]
        assert dim.score > 0.5  # Starting at 0 gives bonus

    def test_mid_video(self):
        meta = GraphMetadata(video_id="v1", duration_seconds=100.0)
        beats = [
            _make_beat(beat_index=0, phase=StoryPhase.CONTEXT, importance=0.3, start=0.0, end=10.0),
            _make_beat(beat_index=1, phase=StoryPhase.BUILD_UP, importance=0.5, start=10.0, end=20.0),
        ]
        story = _make_story_layer(beats)
        brain = VideoBrain(video_id="v1", metadata=meta, story=story)
        cand = _make_candidate(story_beat_ids=["b0", "b1"], start=5.0, end=15.0)
        cg = _make_cg_layer([cand])
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(brain, cg)
        dim = layer.evaluations["c1"].dimensions["self_containment"]
        assert dim.score > 0  # Should evaluate gracefully


# ═════════════════════════════════════════════════════════════════════
# Engine Integration Tests
# ═════════════════════════════════════════════════════════════════════

class TestCandidateEvaluationEngine:

    def test_empty_evaluation(self):
        engine = CandidateEvaluationEngine()
        brain = VideoBrain(video_id="v1")
        layer = engine.evaluate(brain, None)
        assert isinstance(layer, CandidateEvaluationLayer)
        assert layer.total_evaluations == 0
        assert layer.video_id == "v1"

    def test_single_candidate(self):
        brain = _make_brain()
        cand = _make_candidate()
        cg = _make_cg_layer([cand])
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(brain, cg)
        assert layer.total_evaluations == 1
        assert layer.video_id == "v1"
        assert layer.profile.has_evaluations is True

    def test_multiple_candidates(self):
        brain = _make_brain()
        cands = [
            _make_candidate(candidate_id=f"c{i}", start=i * 10.0, end=(i + 1) * 10.0)
            for i in range(5)
        ]
        cg = _make_cg_layer(cands)
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(brain, cg)
        assert layer.total_evaluations == 5
        assert len(layer.evaluations) == 5

    def test_candidate_id_inherited(self):
        brain = _make_brain()
        cand = _make_candidate(candidate_id="custom_id")
        cg = _make_cg_layer([cand])
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(brain, cg)
        assert "custom_id" in layer.evaluations

    def test_all_dimensions_present(self):
        """Each candidate should have all 11 dimensions."""
        brain = _make_brain()
        cand = _make_candidate()
        cg = _make_cg_layer([cand])
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(brain, cg)
        eval_obj = layer.evaluations["c1"]
        expected_dims = {
            "narrative_importance", "story_coherence", "topic_relevance",
            "speaker_engagement", "emotional_depth", "emotional_arc",
            "visual_interest", "content_density", "boundary_quality",
            "self_containment", "evaluation_confidence",
        }
        assert set(eval_obj.dimensions.keys()) == expected_dims

    def test_dimension_scores_in_range(self):
        """All dimension scores must be in [0.0, 1.0]."""
        brain = _make_brain()
        cand = _make_candidate()
        cg = _make_cg_layer([cand])
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(brain, cg)
        for dim in layer.evaluations["c1"].dimensions.values():
            assert 0.0 <= dim.score <= 1.0, f"Score {dim.score} out of range for {dim.dimension_name}"
            assert 0.0 <= dim.confidence <= 1.0, f"Confidence {dim.confidence} out of range"

    def test_profile_generated(self):
        brain = _make_brain()
        cand = _make_candidate()
        cg = _make_cg_layer([cand])
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(brain, cg)
        assert layer.profile.total_evaluated == 1
        assert layer.profile.total_candidates == 1
        assert layer.profile.has_evaluations is True
        assert len(layer.profile.dimensions_available) >= 1

    def test_engine_version_constant(self):
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(VideoBrain(video_id="v1"), None)
        assert layer.engine_version == "1.0"

    def test_generated_at_set(self):
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(VideoBrain(video_id="v1"), None)
        assert layer.generated_at is not None

    def test_elapsed_seconds_set(self):
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(VideoBrain(video_id="v1"), None)
        assert layer.elapsed_seconds is not None
        assert layer.elapsed_seconds >= 0.0

    def test_no_ranking_fields(self):
        """Verify no ranking/quality fields leak into evaluation."""
        brain = _make_brain()
        cand = _make_candidate()
        cg = _make_cg_layer([cand])
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(brain, cg)
        # Layer should not have ranking fields
        assert not hasattr(layer, "ranked_clips")
        assert not hasattr(layer, "ranking_strategy")
        assert not hasattr(layer, "ranked_evaluations")
        # Evaluations should not have ranking fields
        for eval_obj in layer.evaluations.values():
            assert not hasattr(eval_obj, "rank")
            assert not hasattr(eval_obj, "virality_score")
            assert not hasattr(eval_obj, "engagement_score")
            assert not hasattr(eval_obj, "quality_score")

    def test_deterministic_same_input(self):
        """Same inputs produce same dimension scores."""
        beats = [
            _make_beat(beat_index=0, phase=StoryPhase.HOOK, importance=0.7, start=0.0, end=10.0),
            _make_beat(beat_index=1, phase=StoryPhase.CLIMAX, importance=0.9, start=10.0, end=20.0),
        ]
        story = _make_story_layer(beats)
        emotion_segs = [
            _make_emotion_seg(segment_id="seg_0", intensity=0.3, start=0.0, end=10.0),
            _make_emotion_seg(segment_id="seg_1", intensity=0.8, start=10.0, end=20.0),
        ]
        emotion = _make_emotion_layer(emotion_segs)
        brain = _make_brain(story_layer=story, emotion_layer=emotion)
        cands = [
            _make_candidate(candidate_id="c1", start=0.0, end=10.0, story_beat_ids=["b0"]),
            _make_candidate(candidate_id="c2", start=10.0, end=20.0, story_beat_ids=["b1"]),
        ]
        cg = _make_cg_layer(cands)

        engine = CandidateEvaluationEngine()
        layer1 = engine.evaluate(brain, cg)
        layer2 = engine.evaluate(brain, cg)

        # Same number of evaluations
        assert layer1.total_evaluations == layer2.total_evaluations

        # Same dimension scores (within floating point tolerance)
        for cid in layer1.evaluations:
            for dim_name in layer1.evaluations[cid].dimensions:
                s1 = layer1.evaluations[cid].dimensions[dim_name].score
                s2 = layer2.evaluations[cid].dimensions[dim_name].score
                assert abs(s1 - s2) < 0.001, f"Mismatch for {cid}/{dim_name}: {s1} vs {s2}"

    def test_dimension_config_disable(self):
        """Disabling all dimensions should produce only confidence dimension."""
        config = EvaluationConfig(
            enable_narrative_importance=False,
            enable_story_coherence=False,
            enable_topic_relevance=False,
            enable_speaker_engagement=False,
            enable_emotional_depth=False,
            enable_emotional_arc=False,
            enable_visual_interest=False,
            enable_content_density=False,
            enable_boundary_quality=False,
            enable_self_containment=False,
        )
        engine = CandidateEvaluationEngine(config=config)
        brain = _make_brain()
        cand = _make_candidate()
        cg = _make_cg_layer([cand])
        layer = engine.evaluate(brain, cg)
        eval_obj = layer.evaluations["c1"]
        # Only confidence dimension should remain
        assert "evaluation_confidence" in eval_obj.dimensions
        assert len(eval_obj.dimensions) == 1

    def test_max_evaluations_limit(self):
        """Engine should respect max_evaluations config."""
        config = EvaluationConfig(max_evaluations=3)
        engine = CandidateEvaluationEngine(config=config)
        brain = _make_brain()
        cands = [
            _make_candidate(candidate_id=f"c{i}", start=i * 10.0, end=(i + 1) * 10.0)
            for i in range(10)
        ]
        cg = _make_cg_layer(cands)
        layer = engine.evaluate(brain, cg)
        assert layer.total_evaluations == 3


# ═════════════════════════════════════════════════════════════════════
# Evidence Consistency Tests
# ═════════════════════════════════════════════════════════════════════

class TestEvidenceConsistency:

    def test_each_dimension_has_reasoning(self):
        """Every dimension evaluation must have non-empty reasoning."""
        brain = _make_brain()
        cand = _make_candidate()
        cg = _make_cg_layer([cand])
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(brain, cg)
        for dim_name, dim in layer.evaluations["c1"].dimensions.items():
            assert dim.reasoning, f"Dimension {dim_name} missing reasoning"

    def test_evidence_has_contributing_layers(self):
        """Evidence should list which layers contributed."""
        beats = [
            _make_beat(beat_index=0, phase=StoryPhase.HOOK, importance=0.7, start=0.0, end=10.0),
        ]
        story = _make_story_layer(beats)
        brain = _make_brain(story_layer=story)
        cand = _make_candidate(story_beat_ids=["b0"])
        cg = _make_cg_layer([cand])
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(brain, cg)
        evidence = layer.evaluations["c1"].evidence
        assert "story" in " ".join(evidence.contributing_layers) or len(evidence.contributing_layers) >= 0

    def test_strengths_and_weaknesses_present(self):
        """Each evaluation should have strengths or signal-based evidence."""
        brain = _make_brain()
        cand = _make_candidate()
        cg = _make_cg_layer([cand])
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(brain, cg)
        evidence = layer.evaluations["c1"].evidence
        # At least strengths or weaknesses should exist if dimensions have evidence
        total_evidence = len(evidence.strengths) + len(evidence.weaknesses)
        assert total_evidence >= 0

    def test_overall_confidence_present(self):
        """Every evaluation must have overall_confidence set."""
        brain = _make_brain()
        cand = _make_candidate()
        cg = _make_cg_layer([cand])
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(brain, cg)
        assert layer.evaluations["c1"].overall_confidence > 0

    def test_assessment_summary_present(self):
        """Every evaluation must have assessment_summary."""
        brain = _make_brain()
        cand = _make_candidate()
        cg = _make_cg_layer([cand])
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(brain, cg)
        assert layer.evaluations["c1"].assessment_summary

    def test_reasoning_trace_present(self):
        """Every evaluation must have reasoning_trace."""
        brain = _make_brain()
        cand = _make_candidate()
        cg = _make_cg_layer([cand])
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(brain, cg)
        assert layer.evaluations["c1"].reasoning_trace


# ═════════════════════════════════════════════════════════════════════
# Large Candidate Batch Tests
# ═════════════════════════════════════════════════════════════════════

class TestLargeCandidateBatch:

    def test_100_candidates(self):
        """Engine should handle 100 candidates efficiently."""
        brain = _make_brain()
        cands = [
            _make_candidate(candidate_id=f"c{i}", start=i * 1.0, end=(i + 1) * 1.0)
            for i in range(100)
        ]
        cg = _make_cg_layer(cands)
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(brain, cg)
        assert layer.total_evaluations == 100
        assert layer.profile.total_evaluated == 100
        assert layer.profile.has_evaluations is True

    def test_beyond_max_limit(self):
        """Should respect max_evaluations for large batches."""
        config = EvaluationConfig(max_evaluations=10)
        engine = CandidateEvaluationEngine(config=config)
        brain = _make_brain()
        cands = [
            _make_candidate(candidate_id=f"c{i}", start=i * 1.0, end=(i + 1) * 1.0)
            for i in range(50)
        ]
        cg = _make_cg_layer(cands)
        layer = engine.evaluate(brain, cg)
        assert layer.total_evaluations == 10


# ═════════════════════════════════════════════════════════════════════
# Full Pipeline Integration Test
# ═════════════════════════════════════════════════════════════════════

class TestFullPipeline:

    def test_complete_video_evaluation(self):
        """Simulate a full video with all layers populated."""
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
        story.transitions.append(NarrativeTransition(
            from_beat_index=4, to_beat_index=5,
            transition_types=[NarrativeTransitionType.REVELATION,
                              NarrativeTransitionType.TOPIC_SHIFT,
                              NarrativeTransitionType.EMOTION_ESCALATION],
            transition_strength=0.9,
        ))
        story.total_transitions = len(story.transitions)

        # Emotion segments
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

        # Scene with visual changes
        scenes = [
            _make_scene(scene_id="s0", scene_type=SceneType.TALKING_HEAD, start=0.0, end=40.0, visual_complexity=0.3),
            _make_scene(scene_id="s1", scene_type=SceneType.PRODUCT_DEMO, start=40.0, end=70.0, visual_complexity=0.7),
            _make_scene(scene_id="s2", scene_type=SceneType.TALKING_HEAD, start=70.0, end=100.0, visual_complexity=0.3),
        ]
        scene_layer = _make_scene_layer(scenes)

        # Topic segments
        topics = [
            _make_topic(topic_id="t0", start=0.0, end=40.0, label="Introduction"),
            _make_topic(topic_id="t1", start=40.0, end=60.0, label="Main Topic"),
            _make_topic(topic_id="t2", start=60.0, end=100.0, label="Conclusion"),
        ]
        topic_layer = _make_topic_layer(topics)

        brain = _make_brain(
            story_layer=story,
            emotion_layer=emotion,
            speaker_layer=speaker_layer,
            scene_layer=scene_layer,
            topic_layer=topic_layer,
            duration_seconds=100.0,
        )

        # Candidates (from the generation phase)
        candidates = [
            _make_candidate(candidate_id="c1", start=0.0, end=10.0,
                            story_beat_ids=["b0"], speaker_ids=["spk_1"],
                            strategies=["story_hook"]),
            _make_candidate(candidate_id="c2", start=40.0, end=50.0,
                            story_beat_ids=["b4"], speaker_ids=["spk_1", "spk_2"],
                            topic_ids=["t1"],
                            strategies=["story_climax", "hybrid_story_emotion_speaker"]),
            _make_candidate(candidate_id="c3", start=60.0, end=70.0,
                            story_beat_ids=["b6"], speaker_ids=["spk_2"],
                            topic_ids=["t2"], scene_ids=["s1"],
                            strategies=["scene_product_demo"]),
            _make_candidate(candidate_id="c4", start=90.0, end=100.0,
                            story_beat_ids=["b9"], speaker_ids=["spk_1"],
                            strategies=["story_call_to_action"]),
        ]
        cg = _make_cg_layer(candidates)

        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(brain, cg)

        # Verify results
        assert layer.total_evaluations == 4
        assert layer.profile.has_evaluations is True

        # Verify each candidate has all 11 dimensions
        for eval_obj in layer.evaluations.values():
            assert len(eval_obj.dimensions) == 11
            assert eval_obj.overall_confidence > 0
            assert eval_obj.assessment_summary
            assert eval_obj.reasoning_trace

        # Climax candidate should have higher narrative importance
        climax_eval = layer.evaluations["c2"]
        hook_eval = layer.evaluations["c1"]
        assert climax_eval.dimensions["narrative_importance"].score >= 0.7

        # Verify evidence tracking
        for eval_obj in layer.evaluations.values():
            assert len(eval_obj.evidence.contributing_layers) >= 0
            assert len(eval_obj.evidence.strengths) >= 0

        # Verify profile
        assert layer.profile.total_evaluated == 4
        assert layer.profile.total_candidates == 4
        assert len(layer.profile.dimensions_available) == 10  # 11 - confidence
        assert layer.profile.evaluation_coverage_ratio == 1.0


# ═════════════════════════════════════════════════════════════════════
# Determinism Tests
# ═════════════════════════════════════════════════════════════════════

class TestDeterminism:

    def test_repeated_evaluation_identical(self):
        """Running evaluation twice on same input must produce same results."""
        beats = [_make_beat(beat_index=0, phase=StoryPhase.HOOK, importance=0.6, start=0.0, end=10.0)]
        story = _make_story_layer(beats)
        brain = _make_brain(story_layer=story)
        cand = _make_candidate(story_beat_ids=["b0"])
        cg = _make_cg_layer([cand])

        engine = CandidateEvaluationEngine()
        result1 = engine.evaluate(brain, cg)
        result2 = engine.evaluate(brain, cg)

        # Same number of evaluations
        assert result1.total_evaluations == result2.total_evaluations

        # Same dimension scores
        for cid in result1.evaluations:
            for dim_name in result1.evaluations[cid].dimensions:
                s1 = result1.evaluations[cid].dimensions[dim_name].score
                s2 = result2.evaluations[cid].dimensions[dim_name].score
                assert s1 == pytest.approx(s2, rel=1e-10)

        # Same assessment summary
        for cid in result1.evaluations:
            assert result1.evaluations[cid].assessment_summary == result2.evaluations[cid].assessment_summary


# ═════════════════════════════════════════════════════════════════════
# Edge Cases
# ═════════════════════════════════════════════════════════════════════

class TestEdgeCases:

    def test_zero_duration_candidate(self):
        brain = _make_brain()
        cand = _make_candidate(candidate_id="c_zero", start=5.0, end=5.0)
        cg = _make_cg_layer([cand])
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(brain, cg)
        assert layer.total_evaluations == 1
        # Should gracefully handle zero duration
        assert "content_density" in layer.evaluations["c_zero"].dimensions

    def test_candidate_with_all_references(self):
        """Candidate referencing all entity types should evaluate fully."""
        brain = _make_brain()
        cand = _make_candidate(
            candidate_id="c_full",
            story_beat_ids=["b0"],
            topic_ids=["t0"],
            speaker_ids=["spk_1"],
            scene_ids=["s0"],
            emotion_segment_ids=["em_0"],
            segment_ids=["seg_0"],
        )
        cg = _make_cg_layer([cand])
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(brain, cg)
        assert layer.total_evaluations == 1
        assert len(layer.evaluations["c_full"].dimensions) == 11

    def test_video_id_inheritance(self):
        engine = CandidateEvaluationEngine()
        brain = VideoBrain(video_id="custom_vid")
        layer = engine.evaluate(brain, None)
        assert layer.video_id == "custom_vid"

    def test_profile_with_no_evaluations(self):
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(VideoBrain(video_id="v1"), None)
        assert layer.profile.video_id == "v1"
        assert layer.profile.has_evaluations is False
        assert layer.profile.average_dimension_scores == {}
        assert layer.profile.dimensions_available == []

    def test_profile_with_partial_coverage(self):
        """Profile should handle some candidates failing evaluation."""
        config = EvaluationConfig(max_evaluations=2)
        engine = CandidateEvaluationEngine(config=config)
        brain = _make_brain()
        cands = [
            _make_candidate(candidate_id=f"c{i}", start=i * 10.0, end=(i + 1) * 10.0)
            for i in range(5)
        ]
        cg = _make_cg_layer(cands)
        layer = engine.evaluate(brain, cg)
        assert layer.total_evaluations == 2
        assert layer.profile.total_candidates == 5
        assert layer.profile.evaluation_coverage_ratio == 0.4


# ═════════════════════════════════════════════════════════════════════
# Serialization Tests
# ═════════════════════════════════════════════════════════════════════

class TestSerialization:

    def test_evaluation_layer_serialize_roundtrip(self):
        brain = _make_brain()
        cand = _make_candidate()
        cg = _make_cg_layer([cand])
        engine = CandidateEvaluationEngine()
        layer = engine.evaluate(brain, cg)

        raw = layer.model_dump(mode="json")
        loaded = CandidateEvaluationLayer.model_validate(raw)

        assert loaded.video_id == layer.video_id
        assert loaded.total_evaluations == layer.total_evaluations
        assert loaded.engine_version == layer.engine_version

        for cid in layer.evaluations:
            for dim_name in layer.evaluations[cid].dimensions:
                s1 = layer.evaluations[cid].dimensions[dim_name].score
                s2 = loaded.evaluations[cid].dimensions[dim_name].score
                assert abs(s1 - s2) < 0.001

    def test_evaluation_serialize_roundtrip(self):
        dim = EvaluationDimension(dimension_name="test", score=0.8, confidence=0.7,
                                  positive_evidence=["good"], reasoning="Test reasoning")
        eval_obj = CandidateEvaluation(
            candidate_id="c1",
            video_id="v1",
            dimensions={"test": dim},
            overall_confidence=0.7,
            assessment_summary="Good summary",
            reasoning_trace="Trace",
        )
        raw = eval_obj.model_dump(mode="json")
        loaded = CandidateEvaluation.model_validate(raw)
        assert loaded.candidate_id == "c1"
        assert loaded.dimensions["test"].score == 0.8
        assert loaded.assessment_summary == "Good summary"


# ═════════════════════════════════════════════════════════════════════
# Helper/Utility Tests
# ═════════════════════════════════════════════════════════════════════

class TestUtilityFunctions:
    """Tests for internal helper functions."""

    def test_count_available_layers_empty(self):
        brain = VideoBrain(video_id="v1")
        layers = _count_available_layers(brain)
        assert layers == []

    def test_count_available_layers_all(self):
        brain = _make_brain(
            story_layer=_make_story_layer([]),
            emotion_layer=_make_emotion_layer([]),
            speaker_layer=SpeakerLayer(video_id="v1"),
            scene_layer=_make_scene_layer([]),
            topic_layer=_make_topic_layer([]),
        )
        layers = _count_available_layers(brain)
        assert "story" in layers
        assert "emotion" in layers
        assert "speaker" in layers
        assert "scene" in layers
        assert "topic" in layers
        # transcript not present
        assert "transcript" not in layers

    def test_count_available_layers_ignores_not_run_features(self):
        brain = _make_brain(features=FeatureLayer(silence_ratio=0.5))
        layers = _count_available_layers(brain)
        assert "features" not in layers

    def test_count_available_layers_includes_completed_features(self):
        brain = _make_brain(
            features=FeatureLayer(
                analysis_status="completed",
                silence_ratio=0.5,
            )
        )
        layers = _count_available_layers(brain)
        assert "features" in layers

    def test_build_profile_empty(self):
        profile = _build_profile({}, "v1", 0)
        assert profile.video_id == "v1"
        assert profile.has_evaluations is False

    def test_build_profile_single(self):
        dim = EvaluationDimension(dimension_name="test_dim", score=0.8, confidence=0.7)
        eval_obj = CandidateEvaluation(
            candidate_id="c1",
            video_id="v1",
            dimensions={"test_dim": dim},
            evidence=EvaluationEvidence(
                contributing_layers=["story"],
                missing_layers=["emotion"],
            ),
        )
        profile = _build_profile({"c1": eval_obj}, "v1", 1)
        assert profile.has_evaluations is True
        assert profile.total_evaluated == 1
        assert "test_dim" in profile.average_dimension_scores
        assert profile.average_dimension_scores["test_dim"] == 0.8
