"""
segmentation/overlap_resolver.py

Resolves overlapping clip candidates using layered penalties:

Layer 1 — Temporal overlap (soft penalty):
  Clips overlapping in time get a score penalty proportional to severity.
  Up to MAX_OVERLAPPING_PER_REGION overlapping clips coexist.

Layer 2 — Semantic diversity suppression (heavy penalty):
  Near-identical clips (high temporal + segment + transcript overlap)
  receive a much heavier penalty to prevent near-duplicate spam while
  preserving meaningfully different alternate cuts.

Diversity metrics combined into one similarity score [0, 1]:
  - temporal overlap ratio    (30%)
  - shared segment ratio     (40%)
  - start time proximity     (20%)
  - duration similarity      (10%)
"""

from __future__ import annotations

from typing import Dict, List, Optional

from ..config import ClipDetectionConfig, default_config
from ..contracts.clip_contracts import ClipCandidate
from ..logging_config import get_logger

logger = get_logger("overlap_resolver")


class OverlapResolver:
    """Resolves overlapping clips with layered penalties — never destructive."""

    def __init__(self, config: ClipDetectionConfig = default_config) -> None:
        self.config = config

    def resolve(self, clips: List[ClipCandidate]) -> List[ClipCandidate]:
        """
        Resolve overlapping clips with two penalty layers.

        Layer 1: temporal overlap penalty (soft)
        Layer 2: semantic similarity suppression (heavy, for near-duplicates)

        No clips are removed — all survive with adjusted scores.
        """
        if len(clips) <= 1:
            return clips

        clips = self._filter_by_duration(clips)
        sorted_clips = sorted(clips, key=lambda c: c.engagement_score, reverse=True)

        # ── Layer 1: temporal overlap penalty ─────────────────────────────
        accepted = self._apply_temporal_overlap_penalty(sorted_clips)

        # ── Layer 2: semantic similarity suppression ──────────────────────
        suppressed = self._apply_semantic_suppression(accepted)

        resolved = sorted(suppressed, key=lambda c: c.start_time)

        logger.info(
            f"Overlap resolution: {len(clips)} input, {len(resolved)} output "
            f"(temporal penalty + semantic suppression applied)",
            extra={"stage": "overlap_resolution"},
        )

        return resolved

    def _filter_by_duration(self, clips: List[ClipCandidate]) -> List[ClipCandidate]:
        """Remove clips outside the allowed duration range."""
        min_dur = self.config.MIN_CLIP_DURATION
        max_dur = self.config.MAX_CLIP_DURATION
        filtered = [
            c for c in clips
            if min_dur <= c.duration <= max_dur
        ]
        removed = len(clips) - len(filtered)
        if removed > 0:
            logger.debug(
                f"Duration filter: removed {removed} clips outside [{min_dur}, {max_dur}]",
                extra={"stage": "duration_filter"},
            )
        return filtered

    # ── Layer 1: temporal overlap ─────────────────────────────────────────

    def _apply_temporal_overlap_penalty(
        self, clips: List[ClipCandidate]
    ) -> List[ClipCandidate]:
        """Apply soft score penalty to clips that temporally overlap."""
        result = list(clips)
        max_per_region = self.config.MAX_OVERLAPPING_PER_REGION
        penalty_factor = self.config.OVERLAP_PENALTY_FACTOR
        threshold = self.config.OVERLAP_RATIO_THRESHOLD

        for i, clip in enumerate(result):
            overlap_count = 0
            for j in range(i):
                if self._overlap_ratio(clip, result[j]) > threshold:
                    overlap_count += 1
            if overlap_count >= max_per_region:
                severity = overlap_count - max_per_region + 1
                original = clip.engagement_score
                clip.engagement_score = original * (penalty_factor ** severity)
                logger.debug(
                    f"Temporal overlap penalty: clip {clip.clip_id[:8]} "
                    f"{original:.3f} -> {clip.engagement_score:.3f} "
                    f"(overlaps_with={overlap_count}, severity={severity})",
                    extra={"stage": "overlap_temporal"},
                )

        return result

    # ── Layer 2: semantic similarity suppression ──────────────────────────

    def _apply_semantic_suppression(
        self, clips: List[ClipCandidate]
    ) -> List[ClipCandidate]:
        """
        Suppress near-duplicate clips by applying heavy score penalty
        when semantic similarity exceeds threshold.
        """
        if len(clips) <= 1:
            return clips

        result = list(clips)
        similarity_threshold = self.config.SEMANTIC_SIMILARITY_THRESHOLD
        semantic_penalty = self.config.SEMANTIC_PENALTY_FACTOR
        any_suppressed = False

        for i in range(len(result)):
            for j in range(i):
                sim = self._semantic_similarity(result[j], result[i])
                if sim >= similarity_threshold:
                    original = result[i].engagement_score
                    result[i].engagement_score = original * semantic_penalty
                    any_suppressed = True
                    logger.info(
                        f"Semantic suppression: clip {result[i].clip_id[:8]} "
                        f"is {sim:.2%} similar to {result[j].clip_id[:8]} "
                        f"({result[j].start_time:.1f}s vs {result[i].start_time:.1f}s) "
                        f"score {original:.3f} -> {result[i].engagement_score:.3f}",
                        extra={
                            "stage": "overlap_semantic",
                            "similarity": round(sim, 3),
                            "suppressed_clip": result[i].clip_id,
                            "reference_clip": result[j].clip_id,
                            "score_before": round(original, 3),
                            "score_after": round(result[i].engagement_score, 3),
                        },
                    )
                    break  # only suppress once per clip

        if not any_suppressed:
            logger.debug(
                "No semantic suppression applied — all clips sufficiently diverse",
                extra={"stage": "overlap_semantic"},
            )

        # Re-sort after semantic adjustments
        result.sort(key=lambda c: c.engagement_score, reverse=True)
        return result

    # ── Similarity computation ────────────────────────────────────────────

    def _semantic_similarity(self, a: ClipCandidate, b: ClipCandidate) -> float:
        """
        Compute combined semantic similarity between two clips [0, 1].

        Components:
          - temporal_overlap (30%):  what fraction of shorter clip is overlapped
          - shared_segments  (40%):  what fraction of segments are shared
          - start_proximity  (20%):  how close the start times are
          - duration_similarity (10%): how similar the durations are
        """
        temporal = self._overlap_ratio(a, b)

        shared = self._shared_segment_ratio(a, b)

        start_prox = self._start_time_proximity(a, b)

        dur_sim = self._duration_similarity(a, b)

        combined = (
            temporal * 0.30
            + shared * 0.40
            + start_prox * 0.20
            + dur_sim * 0.10
        )

        return min(1.0, max(0.0, combined))

    @staticmethod
    def _overlap_ratio(a: ClipCandidate, b: ClipCandidate) -> float:
        """Fraction of the shorter clip that overlaps with the other."""
        overlap_start = max(a.start_time, b.start_time)
        overlap_end = min(a.end_time, b.end_time)
        if overlap_end <= overlap_start:
            return 0.0
        overlap = overlap_end - overlap_start
        min_dur = min(a.duration, b.duration)
        if min_dur <= 0:
            return 0.0
        return overlap / min_dur

    @staticmethod
    def _shared_segment_ratio(a: ClipCandidate, b: ClipCandidate) -> float:
        """Jaccard-like index of shared transcript segment indices."""
        set_a = set(a.segment_indices or [])
        set_b = set(b.segment_indices or [])
        if not set_a or not set_b:
            return 0.0
        intersection = set_a & set_b
        union = set_a | set_b
        return len(intersection) / len(union) if union else 0.0

    @staticmethod
    def _start_time_proximity(a: ClipCandidate, b: ClipCandidate) -> float:
        """Proximity of start times as fraction of max duration."""
        gap = abs(a.start_time - b.start_time)
        max_dur = max(a.duration, b.duration)
        if max_dur <= 0:
            return 1.0 if gap < 0.5 else 0.0
        return max(0.0, 1.0 - gap / max_dur)

    @staticmethod
    def _duration_similarity(a: ClipCandidate, b: ClipCandidate) -> float:
        """Duration similarity ratio [0, 1]."""
        if a.duration <= 0 or b.duration <= 0:
            return 0.0
        ratio = min(a.duration, b.duration) / max(a.duration, b.duration)
        return ratio
