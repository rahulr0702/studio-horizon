"""
ranking/clip_ranker.py

Ranks clip candidates by engagement score with diversity-aware re-ranking.
Also recomputes viral scores and applies them as engagement boosts.

Features:
  - score threshold filter (permissive, for candidate exploration)
  - viral boost integration
  - diversity scoring: clips covering novel time ranges get a bonus
  - max clips cap
  - rank assignment with breakdown logging
"""

from __future__ import annotations

from typing import Dict, List, Optional

from ..config import ClipDetectionConfig, default_config
from ..contracts.clip_contracts import ClipCandidate, RankingMetadata, RankedClipCollection
from ..logging_config import get_logger
from .viral_score import ViralScoreCalculator

logger = get_logger("clip_ranker")


class ClipRanker:
    """Sorts, filters, and ranks clip candidates with diversity awareness."""

    def __init__(self, config: ClipDetectionConfig = default_config) -> None:
        self.config = config
        self.viral_calculator = ViralScoreCalculator(config)

    def rank(
        self,
        clips: List[ClipCandidate],
        segment_metadata: Optional[List[RankingMetadata]] = None,
    ) -> List[ClipCandidate]:
        """
        Rank clips: viral boost, filter, diversity bonus, dedup, cap, assign ranks.

        Args:
            clips: Unranked clip candidates.
            segment_metadata: Per-segment metadata for viral scoring.

        Returns:
            Ranked list of ClipCandidate.
        """
        if not clips:
            return []

        # Phase 1: viral boost
        if segment_metadata is not None:
            viral_scores = self.viral_calculator.compute_all(clips, segment_metadata)
            for clip, vscore in zip(clips, viral_scores):
                clip.ranking_metadata.viral_score = vscore
                clip.engagement_score = self._apply_viral_boost(
                    clip.engagement_score, vscore
                )

        # Phase 2: permissive filter
        min_threshold = self.config.MIN_ENGAGEMENT_SCORE
        filtered = [c for c in clips if c.engagement_score >= min_threshold]
        rejected = len(clips) - len(filtered)
        if rejected > 0:
            rejected_scores = sorted(
                [c.engagement_score for c in clips if c.engagement_score < min_threshold],
                reverse=True,
            )
            logger.debug(
                f"Threshold filter: rejected {rejected} clips "
                f"(threshold={min_threshold:.3f}, top rejected={rejected_scores[:3] if rejected_scores else 'N/A'})",
                extra={"stage": "ranking_filter"},
            )

        # Phase 3: initial sort by score
        sorted_clips = sorted(filtered, key=lambda c: c.engagement_score, reverse=True)

        # Phase 4: diversity re-ranking
        diversified = self._apply_diversity_bonus(sorted_clips)

        # Phase 5: cap
        capped = diversified[: self.config.MAX_CLIPS_TO_KEEP]

        # Phase 6: assign ranks
        for i, clip in enumerate(capped):
            clip.rank = i + 1

        if capped:
            scores = [c.engagement_score for c in capped]
            logger.info(
                f"Ranked {len(capped)} clips "
                f"(filtered from {len(clips)}, rejected={rejected}): "
                f"score_range=[{min(scores):.3f}, {max(scores):.3f}], "
                f"mean={sum(scores)/len(scores):.3f}",
                extra={"stage": "ranking_complete"},
            )

        return capped

    def to_collection(
        self,
        clips: List[ClipCandidate],
        video_id: str,
        elapsed_seconds: Optional[float] = None,
    ) -> RankedClipCollection:
        """Wrap ranked clips into a RankedClipCollection."""
        return RankedClipCollection(
            video_id=video_id,
            clips=clips,
            elapsed_seconds=elapsed_seconds,
        )

    def _apply_diversity_bonus(self, clips: List[ClipCandidate]) -> List[ClipCandidate]:
        """
        Apply a diversity bonus to clips that cover novel time ranges
        not already covered by higher-ranked clips.
        """
        if len(clips) <= 1:
            return clips

        covered_ranges: List[tuple] = []
        novelty_threshold = self.config.NOVELTY_THRESHOLD
        diversity_bonus = self.config.DIVERSITY_BONUS
        modified = []

        for clip in clips:
            clip_covered = clip.end_time - clip.start_time
            novel_time = clip_covered

            for c_start, c_end in covered_ranges:
                overlap_start = max(clip.start_time, c_start)
                overlap_end = min(clip.end_time, c_end)
                if overlap_end > overlap_start:
                    novel_time -= (overlap_end - overlap_start)

            if clip_covered > 0:
                novel_fraction = max(0.0, novel_time / clip_covered)
                if novel_fraction >= novelty_threshold:
                    clip.engagement_score = min(
                        1.0, clip.engagement_score + diversity_bonus * novel_fraction
                    )

            covered_ranges.append((clip.start_time, clip.end_time))
            modified.append(clip)

        # Re-sort after diversity adjustments
        return sorted(modified, key=lambda c: c.engagement_score, reverse=True)

    @staticmethod
    def _overlap_ratio(a: ClipCandidate, b: ClipCandidate) -> float:
        """Compute overlap ratio between two clips (0 = no overlap, 1 = full overlap)."""
        overlap_start = max(a.start_time, b.start_time)
        overlap_end = min(a.end_time, b.end_time)
        if overlap_end <= overlap_start:
            return 0.0
        overlap = overlap_end - overlap_start
        min_duration = min(a.duration, b.duration)
        if min_duration <= 0:
            return 0.0
        return overlap / min_duration

    def _apply_viral_boost(self, engagement: float, viral: float) -> float:
        """Apply viral score as a percentage boost to engagement."""
        boost = engagement * (1.0 + viral * self.config.VIRAL_WEIGHT * 2.0)
        return min(1.0, boost)
