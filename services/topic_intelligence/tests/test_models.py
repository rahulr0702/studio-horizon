"""
tests/test_topic_models.py

Unit tests for the Topic Intelligence models.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from services.video_intelligence_graph.models import TimeRange  # noqa: F401 — triggers model_rebuild
from services.topic_intelligence.models import (
    TopicConfig,
    TopicLayer,
    TopicSegment,
    TopicSegmentType,
)


class TestTopicSegmentType:

    def test_values(self):
        assert TopicSegmentType.CHAPTER.value == "chapter"
        assert TopicSegmentType.THEME.value == "theme"
        assert TopicSegmentType.SECTION.value == "section"
        assert TopicSegmentType.NARRATIVE_BEAT.value == "narrative_beat"
        assert TopicSegmentType.TOPIC.value == "topic"
        assert TopicSegmentType.UNKNOWN.value == "unknown"


class TestTopicSegment:

    def test_minimal(self):
        seg = TopicSegment(
            topic_id="t1",
            video_id="v1",
            topic_index=0,
            time_range=TimeRange(start=0.0, end=10.0),
        )
        assert seg.topic_id == "t1"
        assert seg.topic_type == TopicSegmentType.TOPIC
        assert seg.segment_ids == []
        assert seg.child_topic_ids == []
        assert seg.keywords == []
        assert seg.duration == 10.0

    def test_full(self):
        seg = TopicSegment(
            topic_id="t1",
            video_id="v1",
            topic_index=0,
            topic_type=TopicSegmentType.CHAPTER,
            label="Introduction",
            description="Opening chapter",
            time_range=TimeRange(start=0.0, end=120.0),
            segment_ids=["s1", "s2"],
            parent_topic_id=None,
            child_topic_ids=["t2", "t3"],
            confidence=0.85,
            signals={"semantic_shift": 0.7},
            keywords=["intro", "welcome"],
            transcript_excerpt="Welcome to the video",
        )
        assert seg.label == "Introduction"
        assert len(seg.child_topic_ids) == 2
        assert seg.duration == 120.0

    def test_negative_topic_index_raises(self):
        with pytest.raises(ValidationError):
            TopicSegment(
                topic_id="t1",
                video_id="v1",
                topic_index=-1,
                time_range=TimeRange(start=0.0, end=10.0),
            )

    def test_confidence_range(self):
        with pytest.raises(ValidationError):
            TopicSegment(
                topic_id="t1",
                video_id="v1",
                topic_index=0,
                time_range=TimeRange(start=0.0, end=10.0),
                confidence=1.5,
            )


class TestTopicLayer:

    def test_minimal(self):
        layer = TopicLayer(video_id="v1")
        assert layer.schema_version == 1
        assert layer.video_id == "v1"
        assert layer.topics == []
        assert layer.total_topics == 0
        assert layer.engine_version == "1.0"
        assert isinstance(layer.generated_at, datetime)

    def test_with_topics(self):
        seg = TopicSegment(
            topic_id="t1",
            video_id="v1",
            topic_index=0,
            time_range=TimeRange(start=0.0, end=10.0),
        )
        layer = TopicLayer(
            video_id="v1",
            topics=[seg],
            total_topics=1,
            has_hierarchy=False,
        )
        assert len(layer.topics) == 1
        assert layer.total_topics == 1

    def test_schema_version_default(self):
        layer = TopicLayer(video_id="v1")
        assert layer.schema_version == 1

    def test_serialize_roundtrip(self):
        seg = TopicSegment(
            topic_id="t1",
            video_id="v1",
            topic_index=0,
            time_range=TimeRange(start=0.0, end=10.0),
        )
        layer = TopicLayer(
            video_id="v1",
            topics=[seg],
            total_topics=1,
            signal_weights={"threshold": 0.35},
        )
        raw = layer.model_dump(mode="json")
        restored = TopicLayer.model_validate(raw)
        assert restored.video_id == "v1"
        assert restored.total_topics == 1
        assert len(restored.topics) == 1
        assert restored.topics[0].topic_id == "t1"


class TestTopicConfig:

    def test_defaults(self):
        cfg = TopicConfig()
        assert cfg.enabled is True
        assert cfg.min_similarity_for_merge == 0.35
        assert cfg.max_topics == 50
        assert cfg.enable_hierarchy is True
        assert cfg.min_keywords_per_topic == 1

    def test_custom(self):
        cfg = TopicConfig(
            enabled=False,
            min_similarity_for_merge=0.5,
            max_topics=20,
        )
        assert cfg.enabled is False
        assert cfg.min_similarity_for_merge == 0.5
        assert cfg.max_topics == 20

    def test_invalid_threshold(self):
        with pytest.raises(ValidationError):
            TopicConfig(min_similarity_for_merge=-0.1)
        with pytest.raises(ValidationError):
            TopicConfig(min_similarity_for_merge=1.5)
