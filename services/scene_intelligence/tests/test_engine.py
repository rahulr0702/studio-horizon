"""
tests/test_scene_engine.py

Unit tests for the Scene Intelligence Engine.

Tests deterministic scene classification in isolation — no external
services, no network, no ML models, no frame analysis.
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
)
from services.scene_intelligence.engine import (
    SceneIntelligenceEngine,
    _build_profiles,
    _classify_scene_type,
    _collect_all_cuts,
    _collect_segments,
    _collect_transitions,
    _compute_transition_density,
    _count_speakers_in_segment,
    _get_referenced_ids,
    _get_scene_types_for_content,
    _get_segment_times,
    CONTENT_SCENE_MAP,
    SCENE_COMPLEXITY_MAP,
)
from services.scene_intelligence.models import (
    SceneConfig,
    SceneLayer,
    SceneProfile,
    SceneSegment,
    SceneTransition,
    SceneType,
)
from services.speaker_intelligence.models import (
    SpeakerLayer,
    SpeakerProfile,
    SpeakerRole,
    SpeakerTurn,
)
from services.video_intelligence_graph.models import (
    GraphMetadata,
    SegmentStructure,
    StructureLayer,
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


def _make_seg_meta(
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
        engine_version="1.0",
    )


def _make_struct_seg(
    index: int = 0,
    start: float = 0.0,
    end: float = 10.0,
    seg_type: str = "scene",
) -> SegmentStructure:
    return SegmentStructure(
        segment_index=index,
        start=start,
        end=end,
        segment_type=seg_type,
    )


def _make_structure(segments: list[SegmentStructure]) -> StructureLayer:
    return StructureLayer(
        segments=segments,
        total_segments=len(segments),
        total_scene_cuts=0,
    )


def _make_brain(
    video_id: str = "v1",
    seg_layer: SegmentLayer | None = None,
    struct_layer: StructureLayer | None = None,
    primary_type: ContentType = ContentType.EDUCATIONAL,
    visual_weight: float = 0.5,
    scene_weight: float = 0.5,
    duration_seconds: float = 100.0,
    transcript_segs: list[TranscriptSegment] | None = None,
    speaker_layer: SpeakerLayer | None = None,
) -> VideoBrain:
    profile = ContentProcessingProfile(
        visual_weight=visual_weight,
        scene_weight=scene_weight,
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
    transcript = None
    if transcript_segs:
        transcript = TranscriptLayer(
            segments=transcript_segs,
            full_text=" ".join(s.text for s in transcript_segs),
            word_count=len(transcript_segs),
        )
    return VideoBrain(
        video_id=video_id,
        metadata=metadata,
        transcript=transcript,
        routing=routing,
        segments=seg_layer,
        structure=struct_layer,
        speakers=speaker_layer,
    )


# ── _get_segment_times ───────────────────────────────────────────────

class TestGetSegmentTimes:

    def test_from_semantic_segment(self):
        seg = _make_seg_meta(start=5.0, end=15.0)
        s, e = _get_segment_times(seg)
        assert s == 5.0
        assert e == 15.0

    def test_from_structure_segment(self):
        seg = SegmentStructure(segment_index=0, start=2.0, end=8.0)
        s, e = _get_segment_times(seg)
        assert s == 2.0
        assert e == 8.0

    def test_fallback_to_float_attrs(self):
        seg = type("Obj", (), {"start": 1.0, "end": 3.0})()
        s, e = _get_segment_times(seg)
        assert s == 1.0
        assert e == 3.0


# ── _collect_all_cuts ────────────────────────────────────────────────

class TestCollectAllCuts:

    def test_no_structure(self):
        brain = VideoBrain(video_id="v1")
        assert _collect_all_cuts(brain) == []

    def test_with_cuts(self):
        from services.video_intelligence_graph.models import SceneCut
        cuts = [SceneCut(time=5.0, cut_type="hard", confidence=0.9)]
        seg = SegmentStructure(
            segment_index=0, start=0.0, end=10.0, scene_cuts=cuts,
        )
        brain = _make_brain(
            struct_layer=_make_structure([seg]),
        )
        result = _collect_all_cuts(brain)
        assert len(result) == 1
        assert result[0].time == 5.0


# ── _compute_transition_density ──────────────────────────────────────

class TestComputeTransitionDensity:

    def test_zero_duration(self):
        assert _compute_transition_density([], 0.0) == 0.0

    def test_no_cuts(self):
        assert _compute_transition_density([], 100.0) == 0.0

    def test_density_calculation(self):
        cuts = [1, 2, 3, 4, 5]  # 5 cuts
        density = _compute_transition_density(cuts, 50.0)
        assert density == 1.0  # 5 / 50 * 10

    def test_high_density(self):
        cuts = list(range(20))
        density = _compute_transition_density(cuts, 50.0)
        assert density == 4.0


# ── _get_scene_types_for_content ─────────────────────────────────────

class TestGetSceneTypesForContent:

    def test_known_content_type(self):
        result = _get_scene_types_for_content(ContentType.PODCAST)
        assert result[0] == SceneType.TALKING_HEAD

    def test_unknown_content_type(self):
        result = _get_scene_types_for_content(None)
        assert result == [
            SceneType.TALKING_HEAD, SceneType.INDOOR,
            SceneType.TRANSITION, SceneType.UNKNOWN,
        ]

    def test_gaming(self):
        result = _get_scene_types_for_content(ContentType.GAMING)
        assert result[0] == SceneType.GAMEPLAY

    def test_coding(self):
        result = _get_scene_types_for_content(ContentType.CODING)
        assert result[0] == SceneType.CODE_EDITOR


# ── _classify_scene_type ─────────────────────────────────────────────

class TestClassifySceneType:

    def test_short_segment_high_density(self):
        st, conf = _classify_scene_type(
            segment_index=5, total_segments=20,
            segment_duration=1.5, speaker_count=0,
            transition_density=2.0,
            scene_types_for_content=[SceneType.TALKING_HEAD],
            has_structure_segment=True,
        )
        assert st == SceneType.TRANSITION

    def test_short_segment_no_speaker(self):
        st, conf = _classify_scene_type(
            segment_index=5, total_segments=20,
            segment_duration=2.0, speaker_count=0,
            transition_density=0.5,
            scene_types_for_content=[SceneType.TALKING_HEAD],
            has_structure_segment=True,
        )
        assert st == SceneType.B_ROLL

    def test_opening_no_speaker(self):
        st, conf = _classify_scene_type(
            segment_index=0, total_segments=30,
            segment_duration=5.0, speaker_count=0,
            transition_density=0.0,
            scene_types_for_content=[SceneType.TALKING_HEAD],
            has_structure_segment=True,
        )
        assert st == SceneType.TITLE_CARD

    def test_opening_with_speaker_content(self):
        st, conf = _classify_scene_type(
            segment_index=0, total_segments=30,
            segment_duration=10.0, speaker_count=1,
            transition_density=0.0,
            scene_types_for_content=[SceneType.INTERVIEW],
            has_structure_segment=True,
        )
        assert st == SceneType.INTERVIEW

    def test_closing(self):
        st, conf = _classify_scene_type(
            segment_index=29, total_segments=30,
            segment_duration=5.0, speaker_count=1,
            transition_density=0.0,
            scene_types_for_content=[SceneType.TALKING_HEAD],
            has_structure_segment=True,
        )
        assert st == SceneType.TALKING_HEAD

    def test_high_density_no_speakers_b_roll(self):
        st, conf = _classify_scene_type(
            segment_index=10, total_segments=20,
            segment_duration=10.0, speaker_count=0,
            transition_density=2.0,
            scene_types_for_content=[SceneType.TALKING_HEAD],
            has_structure_segment=True,
        )
        assert st == SceneType.B_ROLL

    def test_multiple_speakers_interview(self):
        st, conf = _classify_scene_type(
            segment_index=10, total_segments=20,
            segment_duration=30.0, speaker_count=2,
            transition_density=0.0,
            scene_types_for_content=[SceneType.INTERVIEW, SceneType.TALKING_HEAD],
            has_structure_segment=True,
        )
        assert st == SceneType.INTERVIEW

    def test_multiple_speakers_split_screen(self):
        st, conf = _classify_scene_type(
            segment_index=10, total_segments=20,
            segment_duration=30.0, speaker_count=2,
            transition_density=0.0,
            scene_types_for_content=[SceneType.GAMEPLAY, SceneType.REACTION],
            has_structure_segment=True,
        )
        assert st == SceneType.SPLIT_SCREEN

    def test_no_speakers_uses_content_based_type(self):
        st, conf = _classify_scene_type(
            segment_index=10, total_segments=20,
            segment_duration=30.0, speaker_count=0,
            transition_density=0.0,
            scene_types_for_content=[SceneType.SLIDES, SceneType.PRESENTATION],
            has_structure_segment=True,
        )
        assert st == SceneType.SLIDES

    def test_no_speakers_no_content_match_returns_unknown(self):
        st, conf = _classify_scene_type(
            segment_index=10, total_segments=20,
            segment_duration=30.0, speaker_count=0,
            transition_density=0.0,
            scene_types_for_content=[SceneType.TALKING_HEAD, SceneType.INDOOR],
            has_structure_segment=True,
        )
        assert st == SceneType.UNKNOWN

    def test_defaults_to_first_content_type(self):
        st, conf = _classify_scene_type(
            segment_index=10, total_segments=20,
            segment_duration=10.0, speaker_count=1,
            transition_density=0.0,
            scene_types_for_content=[SceneType.DOCUMENTARY_FOOTAGE],
            has_structure_segment=True,
        )
        assert st == SceneType.DOCUMENTARY_FOOTAGE

    def test_fallback_to_unknown(self):
        st, conf = _classify_scene_type(
            segment_index=10, total_segments=20,
            segment_duration=10.0, speaker_count=1,
            transition_density=0.0,
            scene_types_for_content=[],
            has_structure_segment=True,
        )
        assert st == SceneType.UNKNOWN

    def test_low_confidence_for_opening_with_no_content(self):
        st, conf = _classify_scene_type(
            segment_index=0, total_segments=30,
            segment_duration=10.0, speaker_count=1,
            transition_density=0.0,
            scene_types_for_content=[SceneType.TALKING_HEAD],
            has_structure_segment=True,
        )
        assert conf == 0.45  # opening with content type but moderate conf

    def test_closing_moderate_confidence(self):
        st, conf = _classify_scene_type(
            segment_index=29, total_segments=30,
            segment_duration=10.0, speaker_count=1,
            transition_density=0.0,
            scene_types_for_content=[SceneType.TALKING_HEAD],
            has_structure_segment=True,
        )
        assert conf == 0.45

    def test_transition_high_confidence(self):
        st, conf = _classify_scene_type(
            segment_index=5, total_segments=20,
            segment_duration=1.0, speaker_count=0,
            transition_density=2.0,
            scene_types_for_content=[SceneType.TALKING_HEAD],
            has_structure_segment=True,
        )
        assert conf == 0.65


# ── _build_profiles ──────────────────────────────────────────────────

class TestBuildProfiles:

    def test_empty(self):
        assert _build_profiles([]) == []

    def test_single_type(self):
        scenes = [
            SceneSegment(scene_id="s1", video_id="v1", scene_index=0,
                         start=0.0, end=10.0, scene_type=SceneType.TALKING_HEAD,
                         confidence=0.8),
            SceneSegment(scene_id="s2", video_id="v1", scene_index=1,
                         start=10.0, end=20.0, scene_type=SceneType.TALKING_HEAD,
                         confidence=0.9),
        ]
        profiles = _build_profiles(scenes)
        assert len(profiles) == 1
        assert profiles[0].scene_type == SceneType.TALKING_HEAD
        assert profiles[0].count == 2
        assert profiles[0].total_duration == 20.0
        assert profiles[0].average_confidence == 0.85

    def test_multiple_types(self):
        scenes = [
            SceneSegment(scene_id="s1", video_id="v1", scene_index=0,
                         start=0.0, end=10.0, scene_type=SceneType.TALKING_HEAD),
            SceneSegment(scene_id="s2", video_id="v1", scene_index=1,
                         start=10.0, end=30.0, scene_type=SceneType.GAMEPLAY),
        ]
        profiles = _build_profiles(scenes)
        assert len(profiles) == 2
        # Sorted by total_duration descending: GAMEPLAY (20s) first
        assert profiles[0].scene_type == SceneType.GAMEPLAY

    def test_sorts_by_duration_descending(self):
        scenes = [
            SceneSegment(scene_id="s1", video_id="v1", scene_index=0,
                         start=0.0, end=50.0, scene_type=SceneType.TALKING_HEAD),
            SceneSegment(scene_id="s2", video_id="v1", scene_index=1,
                         start=50.0, end=100.0, scene_type=SceneType.TALKING_HEAD),
            SceneSegment(scene_id="s3", video_id="v1", scene_index=2,
                         start=100.0, end=130.0, scene_type=SceneType.GAMEPLAY),
        ]
        profiles = _build_profiles(scenes)
        assert profiles[0].scene_type == SceneType.TALKING_HEAD
        assert profiles[0].total_duration == 100.0
        assert profiles[1].scene_type == SceneType.GAMEPLAY
        assert profiles[1].total_duration == 30.0


# ── _collect_segments ────────────────────────────────────────────────

class TestCollectSegments:

    def test_no_segments(self):
        brain = VideoBrain(video_id="v1")
        assert _collect_segments(brain) == []

    def test_from_segment_layer(self):
        segs = [_make_seg_meta("s1", 0.0, 10.0)]
        brain = _make_brain(seg_layer=_make_seg_layer(segs))
        result = _collect_segments(brain)
        assert len(result) == 1

    def test_fallback_to_structure(self):
        segs = [_make_struct_seg(0, 0.0, 10.0)]
        brain = _make_brain(struct_layer=_make_structure(segs))
        result = _collect_segments(brain)
        assert len(result) == 1


# ── _count_speakers_in_segment ───────────────────────────────────────

class TestCountSpeakersInSegment:

    def test_no_speakers(self):
        brain = _make_brain()
        seg = _make_seg_meta("s1", 0.0, 10.0)
        assert _count_speakers_in_segment(seg, brain) == 0

    def test_from_speaker_layer(self):
        turns = [
            SpeakerTurn(turn_id="t1", speaker_id="speaker_0", start=0.0, end=10.0),
            SpeakerTurn(turn_id="t2", speaker_id="speaker_1", start=5.0, end=15.0),
        ]
        profiles = [
            SpeakerProfile(speaker_id="speaker_0", canonical_id="speaker_0", turns=[turns[0]]),
            SpeakerProfile(speaker_id="speaker_1", canonical_id="speaker_1", turns=[turns[1]]),
        ]
        speaker_layer = SpeakerLayer(
            video_id="v1", speakers=profiles,
            all_turns=turns, total_speakers=2, total_turns=2,
        )
        brain = _make_brain(speaker_layer=speaker_layer)
        seg = _make_seg_meta("s1", 0.0, 10.0)
        assert _count_speakers_in_segment(seg, brain) == 2

    def test_partial_overlap(self):
        turns = [
            SpeakerTurn(turn_id="t1", speaker_id="speaker_0", start=0.0, end=3.0),
            SpeakerTurn(turn_id="t2", speaker_id="speaker_0", start=15.0, end=20.0),
        ]
        profiles = [
            SpeakerProfile(speaker_id="speaker_0", canonical_id="speaker_0", turns=turns),
        ]
        speaker_layer = SpeakerLayer(
            video_id="v1", speakers=profiles,
            all_turns=turns, total_speakers=1, total_turns=2,
        )
        brain = _make_brain(speaker_layer=speaker_layer)
        seg = _make_seg_meta("s1", 0.0, 10.0)
        # Only first turn overlaps (0-3 within 0-10), second is outside
        assert _count_speakers_in_segment(seg, brain) == 1

    def test_fallback_to_transcript(self):
        t_segs = [
            TranscriptSegment(text="hello", start=0.0, end=5.0, speaker="SPEAKER_00"),
            TranscriptSegment(text="world", start=5.0, end=10.0, speaker="SPEAKER_01"),
        ]
        brain = _make_brain(transcript_segs=t_segs)
        seg = _make_seg_meta("s1", 0.0, 10.0)
        assert _count_speakers_in_segment(seg, brain) == 2

    def test_no_speaker_field_fallback_returns_zero(self):
        t_segs = [
            TranscriptSegment(text="hello", start=0.0, end=5.0),
        ]
        brain = _make_brain(transcript_segs=t_segs)
        seg = _make_seg_meta("s1", 0.0, 10.0)
        assert _count_speakers_in_segment(seg, brain) == 0


# ── _get_referenced_ids ──────────────────────────────────────────────

class TestGetReferencedIds:

    def test_no_layers(self):
        brain = VideoBrain(video_id="v1")
        seg_ids, topic_ids, speaker_ids = _get_referenced_ids(
            object(), brain, 0.0, 10.0,
        )
        assert seg_ids == []
        assert topic_ids == []
        assert speaker_ids == []

    def test_with_segment_layer(self):
        segs = [
            SemanticSegment(
                segment_id="seg_0", video_id="v1", segment_index=0,
                segment_type=SegmentType.SCENE,
                time_range=TimeRange(start=0.0, end=5.0),
            ),
            SemanticSegment(
                segment_id="seg_1", video_id="v1", segment_index=1,
                segment_type=SegmentType.SCENE,
                time_range=TimeRange(start=10.0, end=20.0),
            ),
        ]
        brain = _make_brain(seg_layer=_make_seg_layer(segs))
        seg_ids, topic_ids, speaker_ids = _get_referenced_ids(
            object(), brain, 2.0, 12.0,
        )
        assert "seg_0" in seg_ids
        assert "seg_1" in seg_ids
        assert len(seg_ids) == 2

    def test_without_overlapping_time_range(self):
        segs = [
            SemanticSegment(
                segment_id="seg_0", video_id="v1", segment_index=0,
                segment_type=SegmentType.SCENE,
                time_range=TimeRange(start=50.0, end=60.0),
            ),
        ]
        brain = _make_brain(seg_layer=_make_seg_layer(segs))
        seg_ids, topic_ids, speaker_ids = _get_referenced_ids(
            object(), brain, 0.0, 10.0,
        )
        assert seg_ids == []


# ── _collect_transitions ─────────────────────────────────────────────

class TestCollectTransitions:

    def test_no_structure(self):
        assert _collect_transitions(None, 0.0, 10.0) == []

    def test_with_matching_cuts(self):
        from services.video_intelligence_graph.models import SceneCut
        cuts = [
            SceneCut(time=2.0, cut_type="hard", confidence=0.9),
            SceneCut(time=5.0, cut_type="dissolve", confidence=0.7),
            SceneCut(time=12.0, cut_type="fade", confidence=0.8),
        ]
        seg = SegmentStructure(
            segment_index=0, start=0.0, end=10.0, scene_cuts=cuts,
        )
        structure = _make_structure([seg])
        transitions = _collect_transitions(structure, 0.0, 10.0)
        assert len(transitions) == 2  # only cuts within [0, 10]
        assert transitions[0].time == 2.0
        assert transitions[1].time == 5.0
        assert transitions[0].transition_type == "hard"
        assert transitions[1].transition_type == "dissolve"


# ── Integration: engine end-to-end ───────────────────────────────────

class TestSceneIntelligenceEngine:

    def test_no_segments(self):
        brain = VideoBrain(video_id="v1")
        engine = SceneIntelligenceEngine()
        layer = engine.classify(brain)
        assert layer.total_scenes == 0
        assert layer.profiles == []
        assert layer.has_scene_changes is False

    def test_empty_segment_layer(self):
        brain = _make_brain(seg_layer=_make_seg_layer([]))
        engine = SceneIntelligenceEngine()
        layer = engine.classify(brain)
        assert layer.total_scenes == 0

    def test_single_scene_classified(self):
        # Non-opening segment (index 1) to test content-type classification
        segs = [
            _make_seg_meta("s0", 0.0, 5.0),
            _make_seg_meta("s1", 5.0, 35.0),
        ]
        brain = _make_brain(seg_layer=_make_seg_layer(segs))
        engine = SceneIntelligenceEngine()
        layer = engine.classify(brain)
        assert layer.total_scenes == 2
        assert layer.scenes[1].scene_type == SceneType.ANIMATION
        assert layer.scenes[1].confidence > 0

    def test_scene_ids_format(self):
        segs = [_make_seg_meta("s1", 0.0, 10.0)]
        brain = _make_brain(seg_layer=_make_seg_layer(segs))
        engine = SceneIntelligenceEngine()
        layer = engine.classify(brain)
        assert layer.scenes[0].scene_id == "v1_scene_0"

    def test_profiles_generated(self):
        segs = [
            _make_seg_meta("s1", 0.0, 30.0),
            _make_seg_meta("s2", 30.0, 60.0),
        ]
        brain = _make_brain(seg_layer=_make_seg_layer(segs))
        engine = SceneIntelligenceEngine()
        layer = engine.classify(brain)
        assert len(layer.profiles) >= 1

    def test_signal_weights_stored(self):
        segs = [_make_seg_meta("s1", 0.0, 10.0)]
        brain = _make_brain(
            seg_layer=_make_seg_layer(segs),
            visual_weight=0.8,
            scene_weight=0.6,
        )
        engine = SceneIntelligenceEngine()
        layer = engine.classify(brain)
        assert layer.signal_weights["visual_weight"] == 0.8
        assert layer.signal_weights["scene_weight"] == 0.6

    def test_generated_at_set(self):
        segs = [_make_seg_meta("s1", 0.0, 10.0)]
        brain = _make_brain(seg_layer=_make_seg_layer(segs))
        engine = SceneIntelligenceEngine()
        layer = engine.classify(brain)
        assert isinstance(layer.generated_at, datetime)
        assert layer.generated_at.tzinfo is not None

    def test_elapsed_seconds_set(self):
        segs = [_make_seg_meta("s1", 0.0, 10.0)]
        brain = _make_brain(seg_layer=_make_seg_layer(segs))
        engine = SceneIntelligenceEngine()
        layer = engine.classify(brain)
        assert layer.elapsed_seconds is not None
        assert layer.elapsed_seconds >= 0.0

    def test_gameplay_content_type(self):
        # Non-opening segment (index 1) to test content-type classification
        segs = [
            _make_seg_meta("s0", 0.0, 5.0),
            _make_seg_meta("s1", 5.0, 35.0),
        ]
        brain = _make_brain(
            seg_layer=_make_seg_layer(segs),
            primary_type=ContentType.GAMING,
        )
        engine = SceneIntelligenceEngine()
        layer = engine.classify(brain)
        assert layer.total_scenes == 2
        assert layer.scenes[1].scene_type == SceneType.GAMEPLAY

    def test_interview_content_type_with_multiple_speakers(self):
        segs = [_make_seg_meta("s1", 0.0, 60.0)]
        turns = [
            SpeakerTurn(turn_id="t1", speaker_id="speaker_0", start=0.0, end=30.0),
            SpeakerTurn(turn_id="t2", speaker_id="speaker_1", start=30.0, end=60.0),
        ]
        profiles = [
            SpeakerProfile(speaker_id="speaker_0", canonical_id="speaker_0", turns=[turns[0]]),
            SpeakerProfile(speaker_id="speaker_1", canonical_id="speaker_1", turns=[turns[1]]),
        ]
        speaker_layer = SpeakerLayer(
            video_id="v1", speakers=profiles,
            all_turns=turns, total_speakers=2, total_turns=2,
        )
        brain = _make_brain(
            seg_layer=_make_seg_layer(segs),
            speaker_layer=speaker_layer,
            primary_type=ContentType.INTERVIEW,
        )
        engine = SceneIntelligenceEngine()
        layer = engine.classify(brain)
        assert layer.scenes[0].scene_type == SceneType.INTERVIEW

    def test_coding_content_type(self):
        # Non-opening segment (index 1) to test content-type classification
        segs = [
            _make_seg_meta("s0", 0.0, 5.0),
            _make_seg_meta("s1", 5.0, 35.0),
        ]
        brain = _make_brain(
            seg_layer=_make_seg_layer(segs),
            primary_type=ContentType.CODING,
        )
        engine = SceneIntelligenceEngine()
        layer = engine.classify(brain)
        assert layer.total_scenes == 2
        assert layer.scenes[1].scene_type == SceneType.CODE_EDITOR

    def test_multiple_segments_produce_multiple_scenes(self):
        segs = [
            _make_seg_meta("s1", 0.0, 10.0),
            _make_seg_meta("s2", 10.0, 20.0),
            _make_seg_meta("s3", 20.0, 30.0),
        ]
        brain = _make_brain(seg_layer=_make_seg_layer(segs))
        engine = SceneIntelligenceEngine()
        layer = engine.classify(brain)
        assert layer.total_scenes == 3

    def test_timeline_sorted(self):
        segs = [
            _make_seg_meta("s1", 5.0, 10.0),
            _make_seg_meta("s2", 0.0, 5.0),
        ]
        brain = _make_brain(seg_layer=_make_seg_layer(segs))
        engine = SceneIntelligenceEngine()
        layer = engine.classify(brain)
        assert layer.timeline[0].start == 0.0
        assert layer.timeline[1].start == 5.0

    def test_min_scene_duration_filters_short_segments(self):
        segs = [
            _make_seg_meta("s1", 0.0, 0.5),
            _make_seg_meta("s2", 0.5, 10.0),
        ]
        brain = _make_brain(seg_layer=_make_seg_layer(segs))
        engine = SceneIntelligenceEngine(config=SceneConfig(min_scene_duration=1.0))
        layer = engine.classify(brain)
        assert layer.total_scenes == 1

    def test_max_scenes_limit(self):
        segs = [_make_seg_meta(f"s{i}", float(i), float(i + 1)) for i in range(200)]
        brain = _make_brain(seg_layer=_make_seg_layer(segs))
        engine = SceneIntelligenceEngine(config=SceneConfig(max_scenes=5))
        layer = engine.classify(brain)
        assert layer.total_scenes <= 5

    def test_has_scene_changes_detected(self):
        # Add speaker so both segments get TALKING_HEAD (same type → no change)
        segs = [
            _make_seg_meta("s1", 0.0, 10.0),
            _make_seg_meta("s2", 10.0, 20.0),
        ]
        t_segs = [
            TranscriptSegment(text="hello", start=0.0, end=10.0, speaker="SPEAKER_00"),
            TranscriptSegment(text="world", start=10.0, end=20.0, speaker="SPEAKER_00"),
        ]
        brain = _make_brain(
            seg_layer=_make_seg_layer(segs),
            transcript_segs=t_segs,
            primary_type=ContentType.PODCAST,
        )
        engine = SceneIntelligenceEngine()
        layer = engine.classify(brain)
        # Both segments TALKING_HEAD for podcast with speaker — no change
        assert layer.has_scene_changes is False

    def test_has_scene_changes_true_when_types_differ(self):
        segs = [
            _make_seg_meta("s1", 0.0, 10.0),
            _make_seg_meta("s2", 10.0, 20.0),
        ]
        # First segment opening → TALKING_HEAD, second with no speakers + gaming → GAMEPLAY
        brain = _make_brain(
            seg_layer=_make_seg_layer(segs),
            primary_type=ContentType.GAMING,
        )
        engine = SceneIntelligenceEngine()
        layer = engine.classify(brain)
        # Opening: TALKING_HEAD (content has speaker), second: GAMEPLAY
        assert layer.has_scene_changes is True

    def test_detected_transitions_populated(self):
        from services.video_intelligence_graph.models import SceneCut
        cuts = [SceneCut(time=5.0, cut_type="hard", confidence=0.9)]
        struct_seg = SegmentStructure(
            segment_index=0, start=0.0, end=10.0, scene_cuts=cuts,
        )
        brain = _make_brain(
            seg_layer=_make_seg_layer([_make_seg_meta("s1", 0.0, 10.0)]),
            struct_layer=_make_structure([struct_seg]),
        )
        engine = SceneIntelligenceEngine()
        layer = engine.classify(brain)
        assert len(layer.scenes[0].detected_transitions) == 1
        assert layer.scenes[0].detected_transitions[0].transition_type == "hard"

    def test_engine_version_constant(self):
        segs = [_make_seg_meta("s1", 0.0, 10.0)]
        brain = _make_brain(seg_layer=_make_seg_layer(segs))
        engine = SceneIntelligenceEngine()
        layer = engine.classify(brain)
        assert layer.engine_version == "1.0"

    def test_uses_structure_fallback_when_no_segments(self):
        struct_segs = [_make_struct_seg(0, 0.0, 10.0)]
        brain = _make_brain(struct_layer=_make_structure(struct_segs))
        engine = SceneIntelligenceEngine()
        layer = engine.classify(brain)
        assert layer.total_scenes == 1

    def test_video_id_inherited(self):
        segs = [_make_seg_meta("s1", 0.0, 10.0)]
        brain = _make_brain(video_id="custom_video", seg_layer=_make_seg_layer(segs))
        engine = SceneIntelligenceEngine()
        layer = engine.classify(brain)
        assert layer.video_id == "custom_video"
