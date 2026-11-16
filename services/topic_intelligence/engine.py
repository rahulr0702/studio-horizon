"""
services/topic_intelligence/engine.py

Topic Intelligence Engine — deterministic topic clustering.

Consumes the SegmentLayer (semantic segments) from Segment Intelligence
and groups them into topics using TF-IDF cosine similarity clustering.

Pipeline:
  1. Select input segments (TOPIC-type or all available)
  2. Build TF-IDF term-frequency vectors per segment
  3. Greedy agglomerative merge of adjacent segments
  4. Extract keywords and labels for each topic cluster
  5. Build hierarchy (if enabled)
  6. Return TopicLayer

V1 is fully deterministic — no external ML models required.
Future ML replacement: swap the clustering algorithm while keeping
the TopicLayer output contract unchanged.
"""

from __future__ import annotations

import logging
import time as time_module
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from services.video_intelligence_graph.models import TimeRange, VideoBrain

from services.video_intelligence_graph.models import TimeRange

from services.segment_intelligence.signals import _cosine_similarity, _term_frequencies, _tokenize
from services.segment_intelligence.models import SegmentType as SegmentSegmentType

from .models import (
    TopicConfig,
    TopicLayer,
    TopicSegment,
    TopicSegmentType,
)

logger = logging.getLogger(__name__)

# ── Strategy to base similarity threshold mapping ─────────────────────

STRATEGY_BASE_THRESHOLDS: dict[str, float] = {
    "conversation": 0.25,
    "narrative": 0.45,
    "lecture": 0.55,
    "tutorial": 0.40,
    "default": 0.35,
}


def _derive_merge_threshold(
    topic_detection_strategy: Optional[str],
    transcript_weight: Optional[float],
) -> float:
    """Derive the effective cosine-similarity merge threshold.

    Higher threshold = less merging (only very similar segments join).
    Lower threshold = more merging (even loosely similar segments join).

    The base threshold comes from the topic_detection_strategy, then
    scaled by transcript_weight (1.0 = trust transcript fully -> harder
    to merge -> higher threshold; 0.0 = no trust -> easier -> lower).
    """
    base = STRATEGY_BASE_THRESHOLDS.get(topic_detection_strategy or "default", 0.35)
    weight = transcript_weight if transcript_weight is not None else 0.5
    scale = weight / 0.5
    return max(0.05, min(1.0, base * scale))


def _select_input_segments(
    segments_layer: object,
) -> list:
    """Select segments to cluster from a SegmentLayer.

    If the layer contains TOPIC-type SemanticSegments, use those
    directly (the upstream engine already identified topic boundaries).
    Otherwise fall back to all available segments.
    """
    if segments_layer is None:
        return []
    segs = getattr(segments_layer, "segments", [])
    topic_segs = [s for s in segs if s.segment_type == SegmentSegmentType.TOPIC]
    return topic_segs if topic_segs else segs


def _build_tf_vectors(
    segments: list,
) -> list[dict[str, float]]:
    """Build TF-IDF-like term frequency vectors for each segment."""
    return [_term_frequencies(_tokenize(s.transcript_excerpt)) for s in segments]


def _extract_keywords(
    tf_vector: dict[str, float],
    max_keywords: int,
    min_keywords: int,
) -> list[str]:
    """Extract top-N keywords from a combined TF vector."""
    sorted_terms = sorted(tf_vector.items(), key=lambda x: -x[1])
    if len(sorted_terms) < min_keywords:
        return [t for t, _ in sorted_terms]
    return [t for t, _ in sorted_terms[:max_keywords]]


def _generate_label(
    keywords: list[str],
    topic_index: int,
) -> str:
    """Generate a human-readable label from keywords or fallback."""
    if keywords:
        return " / ".join(keywords[:3])
    return f"Topic {topic_index + 1}"


def _cluster_segments(
    segments: list,
    tf_vectors: list[dict[str, float]],
    threshold: float,
    max_topics: int,
    min_keywords: int,
    max_keywords: int,
    video_id: str,
) -> list[TopicSegment]:
    """Greedy agglomerative clustering of adjacent segments.

    Iterates segments in order. Merges the current segment into the
    active cluster if cosine similarity between the cluster's combined
    TF vector and the segment's TF vector >= threshold. Otherwise starts
    a new cluster.

    Each TopicSegment carries the list of constituent segment IDs,
    computed keywords, label, and aggregated time range.
    """
    if not segments:
        return []

    clusters: list[list[int]] = []  # list of segment index groups
    cluster_tfs: list[dict[str, float]] = []  # combined TF per cluster

    for i, seg in enumerate(segments):
        if not clusters:
            clusters.append([i])
            cluster_tfs.append(dict(tf_vectors[i]))
            continue

        # Compare candidate segment to the last cluster's combined vector
        combined = cluster_tfs[-1]
        sim = _cosine_similarity(combined, tf_vectors[i])

        if sim >= threshold and len(clusters[-1]) < max_topics:
            clusters[-1].append(i)
            # Merge TF vector (weighted average to avoid drift)
            n = len(clusters[-1])
            for term, freq in tf_vectors[i].items():
                combined[term] = combined.get(term, 0.0) * ((n - 1) / n) + freq / n
        else:
            if len(clusters) >= max_topics:
                break
            clusters.append([i])
            cluster_tfs.append(dict(tf_vectors[i]))

    # Build TopicSegments from clusters
    topics: list[TopicSegment] = []
    for ci, indices in enumerate(clusters):
        cluster_segs = [segments[i] for i in indices]
        tf_combined = cluster_tfs[ci]
        keywords = _extract_keywords(tf_combined, max_keywords, min_keywords)
        label = _generate_label(keywords, ci)

        start = cluster_segs[0].time_range.start
        end = cluster_segs[-1].time_range.end
        segment_ids = [s.segment_id for s in cluster_segs]
        excerpt = " ".join(s.transcript_excerpt for s in cluster_segs if s.transcript_excerpt)

        topics.append(TopicSegment(
            topic_id=f"{video_id}_topic_{ci}",
            video_id=video_id,
            topic_index=ci,
            topic_type=_infer_topic_type(cluster_segs),
            label=label,
            description=f"{len(indices)} segment(s), {len(keywords)} keywords",
            time_range=TimeRange(start=start, end=end),
            segment_ids=segment_ids,
            confidence=sum(s.confidence for s in cluster_segs) / len(cluster_segs),
            signals=_aggregate_signals(cluster_segs),
            keywords=keywords,
            transcript_excerpt=excerpt,
        ))

    return topics


def _infer_topic_type(segments: list) -> TopicSegmentType:
    """Infer the topic type from constituent segment types."""
    types = {s.segment_type for s in segments}
    if SegmentSegmentType.STRUCTURAL in types:
        return TopicSegmentType.SECTION
    if SegmentSegmentType.STORY_BEAT in types:
        return TopicSegmentType.NARRATIVE_BEAT
    if SegmentSegmentType.TOPIC in types and len(segments) > 1:
        return TopicSegmentType.CHAPTER
    if len(segments) > 1:
        return TopicSegmentType.SECTION
    return TopicSegmentType.TOPIC


def _aggregate_signals(segments: list) -> dict[str, float]:
    """Aggregate signals from constituent segments into a single dict."""
    merged: dict[str, float] = {}
    for s in segments:
        for key, val in s.signals.items():
            merged[key] = max(merged.get(key, 0.0), val)
    return merged


def _build_topic_hierarchy(
    topics: list[TopicSegment],
    threshold: float,
) -> list[TopicSegment]:
    """Build a parent-child hierarchy from flat topic segments.

    Groups consecutive topics whose labels/vectors are similar enough
    into a parent topic. Parent inherits the combined time range and
    child IDs.
    """
    if len(topics) < 2:
        return topics

    result: list[TopicSegment] = []
    i = 0
    while i < len(topics):
        current = topics[i]
        merged_children = [current]

        # Build combined TF from all current topic's keywords
        combined_tf: dict[str, float] = {k: 1.0 for k in current.keywords}
        total = len(current.keywords) if current.keywords else 1

        j = i + 1
        while j < len(topics):
            next_topic = topics[j]
            next_tf = {k: 1.0 for k in next_topic.keywords}
            sim = _cosine_similarity(combined_tf, next_tf)
            if sim >= threshold * 0.7:
                merged_children.append(next_topic)
                for k, v in next_tf.items():
                    combined_tf[k] = combined_tf.get(k, 0) + v
                    total += 1
                j += 1
            else:
                break

        if len(merged_children) > 1:
            parent_id = f"{current.video_id}_parent_{len(result)}"
            child_ids = [t.topic_id for t in merged_children]
            start = merged_children[0].time_range.start
            end = merged_children[-1].time_range.end

            all_keywords: list[str] = []
            for t in merged_children:
                all_keywords.extend(t.keywords)
            # Deduplicate preserving order
            seen: set[str] = set()
            unique_keywords = [k for k in all_keywords if not (k in seen or seen.add(k))]

            parent = TopicSegment(
                topic_id=parent_id,
                video_id=current.video_id,
                topic_index=len(result),
                topic_type=TopicSegmentType.CHAPTER,
                label=f"{merged_children[0].label} — {merged_children[-1].label}",
                description=f"Group of {len(merged_children)} topics",
                time_range=TimeRange(start=start, end=end),
                segment_ids=[sid for t in merged_children for sid in t.segment_ids],
                child_topic_ids=child_ids,
                confidence=sum(t.confidence for t in merged_children) / len(merged_children),
                keywords=unique_keywords[:8],
                transcript_excerpt=" ".join(t.transcript_excerpt for t in merged_children),
            )

            for child in merged_children:
                child.parent_topic_id = parent_id

            result.append(parent)

        result.extend(merged_children)
        i = j

    return result


class TopicIntelligenceEngine:
    """Orchestrates topic clustering for one video.

    Usage:
        engine = TopicIntelligenceEngine(config=my_config)
        topics = engine.cluster(brain)

    Stateless and reusable — call cluster() for each video.
    """

    def __init__(self, config: TopicConfig | None = None) -> None:
        self._config = config or TopicConfig()

    def cluster(self, brain: VideoBrain) -> TopicLayer:
        """Run the full topic intelligence pipeline.

        Pipeline stages:
          1. Select input segments from brain.segments
          2. Derive merge threshold from brain.routing profile
          3. Build TF-IDF vectors
          4. Greedy agglomerative clustering
          5. Extract keywords and labels
          6. Build hierarchy (if enabled)
          7. Return TopicLayer

        Never raises — missing segment layer produces empty topics.
        """
        start = time_module.perf_counter()

        # Stage 1: Select input segments
        segments = _select_input_segments(brain.segments)

        if not segments:
            elapsed = time_module.perf_counter() - start
            return TopicLayer(
                schema_version=1,
                video_id=brain.video_id,
                engine_version="1.0",
                elapsed_seconds=elapsed,
                generated_at=datetime.now(timezone.utc),
            )

        # Stage 2: Derive merge threshold
        strategy = None
        transcript_weight = None
        if brain.routing is not None and brain.routing.processing_profile is not None:
            strategy = brain.routing.processing_profile.topic_detection_strategy
            transcript_weight = brain.routing.processing_profile.transcript_weight

        threshold = _derive_merge_threshold(strategy, transcript_weight)

        # Stage 3: Build TF vectors
        tf_vectors = _build_tf_vectors(segments)

        # Stage 4: Cluster
        topics = _cluster_segments(
            segments=segments,
            tf_vectors=tf_vectors,
            threshold=threshold,
            max_topics=self._config.max_topics,
            min_keywords=self._config.min_keywords_per_topic,
            max_keywords=self._config.max_keywords_per_topic,
            video_id=brain.video_id,
        )

        # Stage 5: Build hierarchy
        has_hierarchy = False
        if self._config.enable_hierarchy and len(topics) > 1:
            topics = _build_topic_hierarchy(topics, threshold)
            has_hierarchy = any(t.parent_topic_id is not None for t in topics)

        elapsed = time_module.perf_counter() - start

        logger.info(
            "TopicCluster video=%s strategy=%s threshold=%.3f segments=%d topics=%d hierarchy=%s elapsed=%.4fs",
            brain.video_id,
            strategy or "default",
            threshold,
            len(segments),
            len(topics),
            has_hierarchy,
            elapsed,
        )

        strat_name = strategy.value if strategy else "default"

        return TopicLayer(
            schema_version=1,
            video_id=brain.video_id,
            topics=topics,
            total_topics=len(topics),
            has_hierarchy=has_hierarchy,
            detection_strategy=strat_name,
            merge_threshold=threshold,
            signal_weights={
                "transcript_weight": transcript_weight or 0.5,
            },
            engine_version="1.0",
            elapsed_seconds=elapsed,
            generated_at=datetime.now(timezone.utc),
        )
