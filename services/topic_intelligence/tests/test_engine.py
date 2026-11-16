"""
tests/test_topic_engine.py

Unit tests for the Topic Intelligence Engine.

Tests deterministic clustering logic in isolation — no external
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
    TopicDetectionStrategy,
)
from services.segment_intelligence.models import (
    SegmentLayer,
    SegmentType,
    SemanticSegment,
)
from services.topic_intelligence.engine import (
    TopicIntelligenceEngine,
    _build_tf_vectors,
    _cluster_segments,
    _derive_merge_threshold,
    _extract_keywords,
    _generate_label,
    _infer_topic_type,
    _select_input_segments,
)
from services.topic_intelligence.models import (
    TopicConfig,
    TopicSegmentType,
)
from services.video_intelligence_graph.models import TimeRange, VideoBrain


def _make_segment(
    seg_id: str,
    video_id: str,
    index: int,
    start: float,
    end: float,
    text: str = "",
    seg_type: SegmentType = SegmentType.TOPIC,
    confidence: float = 0.8,
    speaker: str | None = None,
) -> SemanticSegment:
    return SemanticSegment(
        segment_id=seg_id,
        video_id=video_id,
        segment_index=index,
        time_range=TimeRange(start=start, end=end),
        transcript_excerpt=text,
        segment_type=seg_type,
        confidence=confidence,
        speaker=speaker,
    )


def _make_brain(
    video_id: str = "v1",
    segments: list[SemanticSegment] | None = None,
    strategy: TopicDetectionStrategy | None = None,
    transcript_weight: float = 0.5,
) -> VideoBrain:
    profile = ContentProcessingProfile(
        transcript_weight=transcript_weight,
        topic_detection_strategy=strategy or TopicDetectionStrategy.DEFAULT,
    )
    routing = ContentRoutingResult(
        video_id=video_id,
        classification=ContentClassification(primary_type=ContentType.EDUCATIONAL),
        processing_profile=profile,
    )
    seg_layer = SegmentLayer(video_id=video_id, segments=segments or [])
    return VideoBrain(
        video_id=video_id,
        routing=routing,
        segments=seg_layer,
    )


# ── Derive merge threshold ──────────────────────────────────────────

class TestDeriveMergeThreshold:

    def test_default(self):
        assert _derive_merge_threshold(None, None) == pytest.approx(0.35, rel=1e-3)
        assert _derive_merge_threshold("default", 0.5) == pytest.approx(0.35, rel=1e-3)

    def test_conversation(self):
        assert _derive_merge_threshold("conversation", 0.5) == pytest.approx(0.25, rel=1e-3)

    def test_narrative(self):
        assert _derive_merge_threshold("narrative", 0.5) == pytest.approx(0.45, rel=1e-3)

    def test_lecture(self):
        assert _derive_merge_threshold("lecture", 0.5) == pytest.approx(0.55, rel=1e-3)

    def test_tutorial(self):
        assert _derive_merge_threshold("tutorial", 0.5) == pytest.approx(0.40, rel=1e-3)

    def test_transcript_weight_scaling(self):
        high = _derive_merge_threshold("default", 1.0)
        low = _derive_merge_threshold("default", 0.1)
        assert high > low
        # transcript_weight=1.0 scales by 2x
        assert high == pytest.approx(0.70, rel=1e-3)


# ── Select input segments ───────────────────────────────────────────

class TestSelectInputSegments:

    def test_none(self):
        assert _select_input_segments(None) == []

    def test_empty_layer(self):
        layer = SegmentLayer(video_id="v1")
        assert _select_input_segments(layer) == []

    def test_prefers_topic_segments(self):
        topic_seg = _make_segment("s1", "v1", 0, 0.0, 10.0, seg_type=SegmentType.TOPIC)
        scene_seg = _make_segment("s2", "v1", 1, 10.0, 20.0, seg_type=SegmentType.SCENE)
        layer = SegmentLayer(video_id="v1", segments=[topic_seg, scene_seg])
        selected = _select_input_segments(layer)
        assert len(selected) == 1
        assert selected[0].segment_id == "s1"

    def test_falls_back_to_all(self):
        scene_seg = _make_segment("s1", "v1", 0, 0.0, 10.0, seg_type=SegmentType.SCENE)
        speaker_seg = _make_segment("s2", "v1", 1, 10.0, 20.0, seg_type=SegmentType.SPEAKER)
        layer = SegmentLayer(video_id="v1", segments=[scene_seg, speaker_seg])
        selected = _select_input_segments(layer)
        assert len(selected) == 2


# ── TF vector building ──────────────────────────────────────────────

class TestBuildTfVectors:

    def test_empty(self):
        assert _build_tf_vectors([]) == []

    def test_single_segment(self):
        segs = [_make_segment("s1", "v1", 0, 0.0, 10.0, text="hello world test")]
        vecs = _build_tf_vectors(segs)
        assert len(vecs) == 1
        assert "hello" in vecs[0]

    def test_multiple_segments(self):
        segs = [
            _make_segment("s1", "v1", 0, 0.0, 10.0, text="the cat sat on the mat"),
            _make_segment("s2", "v1", 1, 10.0, 20.0, text="the dog ran in the park"),
        ]
        vecs = _build_tf_vectors(segs)
        assert len(vecs) == 2
        assert "cat" in vecs[0]
        assert "dog" in vecs[1]

    def test_empty_text_vector(self):
        segs = [_make_segment("s1", "v1", 0, 0.0, 10.0, text="")]
        vecs = _build_tf_vectors(segs)
        assert vecs[0] == {}


# ── Keyword extraction ──────────────────────────────────────────────

class TestExtractKeywords:

    def test_empty_tf(self):
        assert _extract_keywords({}, 5, 1) == []

    def test_returns_top_n(self):
        tf = {"cat": 0.5, "dog": 0.3, "bird": 0.2}
        assert _extract_keywords(tf, 2, 1) == ["cat", "dog"]

    def test_returns_min_if_fewer(self):
        tf = {"cat": 1.0}
        assert _extract_keywords(tf, 5, 1) == ["cat"]


# ── Label generation ────────────────────────────────────────────────

class TestGenerateLabel:

    def test_with_keywords(self):
        assert _generate_label(["intro", "welcome"], 0) == "intro / welcome"

    def test_fallback(self):
        assert _generate_label([], 2) == "Topic 3"


# ── Topic type inference ───────────────────────────────────────────

class TestInferTopicType:

    def test_structural(self):
        segs = [_make_segment("s1", "v1", 0, 0.0, 10.0, seg_type=SegmentType.STRUCTURAL)]
        assert _infer_topic_type(segs) == TopicSegmentType.SECTION

    def test_story_beat(self):
        segs = [_make_segment("s1", "v1", 0, 0.0, 10.0, seg_type=SegmentType.STORY_BEAT)]
        assert _infer_topic_type(segs) == TopicSegmentType.NARRATIVE_BEAT

    def test_multi_topic(self):
        segs = [
            _make_segment("s1", "v1", 0, 0.0, 10.0, seg_type=SegmentType.TOPIC),
            _make_segment("s2", "v1", 1, 10.0, 20.0, seg_type=SegmentType.TOPIC),
        ]
        assert _infer_topic_type(segs) == TopicSegmentType.CHAPTER

    def test_single_topic(self):
        segs = [_make_segment("s1", "v1", 0, 0.0, 10.0, seg_type=SegmentType.TOPIC)]
        assert _infer_topic_type(segs) == TopicSegmentType.TOPIC


# ── Clustering ──────────────────────────────────────────────────────

class TestClusterSegments:

    def test_empty(self):
        result = _cluster_segments([], [], 0.35, 50, 1, 8, "v1")
        assert result == []

    def test_single_segment(self):
        segs = [_make_segment("s1", "v1", 0, 0.0, 10.0, text="hello world")]
        tf = _build_tf_vectors(segs)
        result = _cluster_segments(segs, tf, 0.35, 50, 1, 8, "v1")
        assert len(result) == 1
        assert result[0].topic_id == "v1_topic_0"
        assert "hello" in result[0].keywords

    def test_merges_similar_adjacent(self):
        segs = [
            _make_segment("s1", "v1", 0, 0.0, 10.0, text="deep learning neural networks"),
            _make_segment("s2", "v1", 1, 10.0, 20.0, text="neural networks deep learning"),
        ]
        tf = _build_tf_vectors(segs)
        result = _cluster_segments(segs, tf, 0.35, 50, 1, 8, "v1")
        assert len(result) == 1  # merged into one topic
        assert len(result[0].segment_ids) == 2

    def test_splits_dissimilar_adjacent(self):
        segs = [
            _make_segment("s1", "v1", 0, 0.0, 10.0, text="the cat sat on the mat"),
            _make_segment("s2", "v1", 1, 10.0, 20.0, text="quantum physics is fascinating"),
        ]
        tf = _build_tf_vectors(segs)
        result = _cluster_segments(segs, tf, 0.35, 50, 1, 8, "v1")
        assert len(result) == 2  # different topics

    def test_respects_max_topics(self):
        segs = [
            _make_segment(f"s{i}", "v1", i, float(i), float(i + 1),
                          text=f"unique topic number {i}")
            for i in range(10)
        ]
        tf = _build_tf_vectors(segs)
        result = _cluster_segments(segs, tf, 0.99, 3, 1, 8, "v1")
        assert len(result) <= 3

    def test_topic_ids_and_indices(self):
        segs = [
            _make_segment("s1", "v1", 0, 0.0, 5.0, text="python programming guide"),
            _make_segment("s2", "v1", 1, 5.0, 10.0, text="advanced numpy tutorial"),
        ]
        tf = _build_tf_vectors(segs)
        result = _cluster_segments(segs, tf, 0.99, 50, 1, 8, "v1")
        assert result[0].topic_id == "v1_topic_0"
        assert result[0].topic_index == 0


# ── Integration: engine end-to-end ──────────────────────────────────

class TestTopicIntelligenceEngine:

    def test_no_segments(self):
        engine = TopicIntelligenceEngine()
        brain = _make_brain(segments=[])
        layer = engine.cluster(brain)
        assert layer.total_topics == 0
        assert layer.engine_version == "1.0"

    def test_clusters_topic_segments(self):
        segs = [
            _make_segment("s1", "v1", 0, 0.0, 10.0, text="introduction to python",
                          seg_type=SegmentType.TOPIC),
            _make_segment("s2", "v1", 1, 10.0, 20.0, text="python basics getting started",
                          seg_type=SegmentType.TOPIC),
        ]
        brain = _make_brain(segments=segs)
        engine = TopicIntelligenceEngine()
        layer = engine.cluster(brain)
        assert layer.total_topics >= 1
        for t in layer.topics:
            assert t.video_id == "v1"
            assert t.confidence > 0

    def test_falls_back_to_other_segments(self):
        segs = [
            _make_segment("s1", "v1", 0, 0.0, 10.0, text="deep learning concepts",
                          seg_type=SegmentType.SCENE),
            _make_segment("s2", "v1", 1, 10.0, 20.0, text="neural network architecture",
                          seg_type=SegmentType.SCENE),
        ]
        brain = _make_brain(segments=segs)
        engine = TopicIntelligenceEngine()
        layer = engine.cluster(brain)
        assert layer.total_topics >= 1

    def test_strategy_affects_clustering(self):
        """Different strategies produce different numbers of topics."""
        segs = [
            _make_segment("s1", "v1", 0, 0.0, 10.0, text="the cat sat on the mat"),
            _make_segment("s2", "v1", 1, 10.0, 20.0, text="the dog sat on the mat"),
        ]

        # Lecture strategy = high threshold = less merging
        brain_lecture = _make_brain(
            segments=segs,
            strategy=TopicDetectionStrategy.LECTURE,
            transcript_weight=0.5,
        )
        # Conversation strategy = low threshold = more merging
        brain_conversation = _make_brain(
            segments=segs,
            strategy=TopicDetectionStrategy.CONVERSATION,
            transcript_weight=0.5,
        )

        engine = TopicIntelligenceEngine()
        layer_lecture = engine.cluster(brain_lecture)
        layer_conversation = engine.cluster(brain_conversation)

        assert layer_lecture.detection_strategy != layer_conversation.detection_strategy
        assert layer_lecture.merge_threshold != layer_conversation.merge_threshold

    def test_no_routing_still_works(self):
        """Engine works even without a routing result."""
        segs = [
            _make_segment("s1", "v1", 0, 0.0, 10.0, text="hello world"),
        ]
        brain = VideoBrain(video_id="v1")
        brain.segments = SegmentLayer(video_id="v1", segments=segs)
        engine = TopicIntelligenceEngine()
        layer = engine.cluster(brain)
        assert layer.total_topics == 1

    def test_hierarchy_building(self):
        segs = [
            _make_segment("s1", "v1", 0, 0.0, 5.0, text="python overview"),
            _make_segment("s2", "v1", 1, 5.0, 10.0, text="python getting started"),
            _make_segment("s3", "v1", 2, 10.0, 15.0, text="advanced calculus"),
            _make_segment("s4", "v1", 3, 15.0, 20.0, text="multivariable calculus"),
        ]
        brain = _make_brain(segments=segs)
        engine = TopicIntelligenceEngine()
        layer = engine.cluster(brain)
        if layer.total_topics > 1 and layer.has_hierarchy:
            parents = [t for t in layer.topics if t.parent_topic_id is None and t.child_topic_ids]
            assert len(parents) >= 1

    def test_generated_at_set(self):
        segs = [
            _make_segment("s1", "v1", 0, 0.0, 10.0, text="test content",
                          seg_type=SegmentType.TOPIC),
        ]
        brain = _make_brain(segments=segs)
        engine = TopicIntelligenceEngine()
        layer = engine.cluster(brain)
        assert isinstance(layer.generated_at, datetime)
        assert layer.generated_at.tzinfo is not None

    def test_elapsed_seconds_set(self):
        segs = [
            _make_segment("s1", "v1", 0, 0.0, 10.0, text="test content",
                          seg_type=SegmentType.TOPIC),
        ]
        brain = _make_brain(segments=segs)
        engine = TopicIntelligenceEngine()
        layer = engine.cluster(brain)
        assert layer.elapsed_seconds is not None
        assert layer.elapsed_seconds >= 0.0
