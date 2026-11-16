"""
services/topic_intelligence — Topic Intelligence Engine.

Groups semantic segments into coherent topics using deterministic
agglomerative clustering. Consumes the SegmentLayer produced by
Segment Intelligence and the ContentProcessingProfile from the
Content Type Router.

V1 uses TF-IDF cosine similarity for clustering. Designed for
future ML replacement via the same TopicLayer output contract.

Consumers: API layer, analytics, downstream content workflows.
"""

from __future__ import annotations

from .models import (
    TopicConfig,
    TopicLayer,
    TopicSegment,
    TopicSegmentType,
)

__all__ = [
    "TopicConfig",
    "TopicLayer",
    "TopicSegment",
    "TopicSegmentType",
]
