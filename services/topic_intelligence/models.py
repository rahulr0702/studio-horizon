"""
services/topic_intelligence/models.py

Pydantic v2 models for the Topic Intelligence Engine.

Defines topic segment types, the topic segment data model, and the
TopicLayer that is stored in the Video Intelligence Graph.

Design:
  - TopicSegment groups one or more SemanticSegments under a coherent topic.
  - TopicLayer carries metadata about the clustering process.
  - TopicConfig exposes sensitivity knobs wired from ContentProcessingProfile.
  - Same forward-reference pattern for TimeRange as used in Segment Intelligence.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import TYPE_CHECKING, Optional

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from services.video_intelligence_graph.models import TimeRange


class TopicSegmentType(str, Enum):
    CHAPTER = "chapter"
    THEME = "theme"
    SECTION = "section"
    NARRATIVE_BEAT = "narrative_beat"
    TOPIC = "topic"
    UNKNOWN = "unknown"


class TopicSegment(BaseModel):
    topic_id: str
    video_id: str
    topic_index: int = Field(..., ge=0)
    topic_type: TopicSegmentType = TopicSegmentType.TOPIC
    label: str = ""
    description: str = ""
    time_range: "TimeRange"
    segment_ids: list[str] = Field(default_factory=list)
    parent_topic_id: Optional[str] = None
    child_topic_ids: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    signals: dict[str, float] = Field(default_factory=dict)
    keywords: list[str] = Field(default_factory=list)
    transcript_excerpt: str = ""

    @property
    def duration(self) -> float:
        return self.time_range.duration


class TopicLayer(BaseModel):
    schema_version: int = Field(default=1, ge=1)
    video_id: str
    topics: list[TopicSegment] = Field(default_factory=list)
    total_topics: int = 0
    has_hierarchy: bool = False
    detection_strategy: str = "default"
    merge_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    signal_weights: dict[str, float] = Field(default_factory=dict)
    engine_version: str = "1.0"
    elapsed_seconds: Optional[float] = Field(default=None, ge=0.0)
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class TopicConfig(BaseModel):
    enabled: bool = True
    min_similarity_for_merge: float = Field(default=0.35, ge=0.0, le=1.0)
    max_topics: int = Field(default=50, ge=1)
    enable_hierarchy: bool = True
    min_keywords_per_topic: int = Field(default=1, ge=1)
    max_keywords_per_topic: int = Field(default=8, ge=1)


# Resolve forward references for TimeRange
from services.video_intelligence_graph.models import TimeRange  # noqa: E402

TopicSegment.model_rebuild()
TopicLayer.model_rebuild()
