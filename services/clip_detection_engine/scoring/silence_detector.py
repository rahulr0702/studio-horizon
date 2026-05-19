"""
scoring/silence_detector.py

Detects silent/dead zones between transcript segments.
Penalizes regions surrounded by large gaps.

Silence score per segment:
  1.0 = no surrounding silence (ideal)
  0.0 = surrounded by heavy silence
"""

from __future__ import annotations

from typing import List

from ..config import ClipDetectionConfig, default_config
from ..utils.time_utils import gap_duration, clamp
from ..logging_config import get_logger

logger = get_logger("silence_detector")


class SilenceDetector:
    """Computes per-segment silence penalty based on gaps between transcript segments."""

    def __init__(self, config: ClipDetectionConfig = default_config) -> None:
        self.config = config

    def compute(self, segment_timings: List[tuple]) -> List[float]:
        """
        Args:
            segment_timings: List of (start, end) tuples in seconds.

        Returns:
            List of silence scores [0, 1] where 1 = no silence penalty.
        """
        n = len(segment_timings)
        if n == 0:
            return []
        if n == 1:
            return [1.0]

        pre_gaps = [0.0]
        for i in range(1, n):
            g = gap_duration(segment_timings[i - 1][1], segment_timings[i][0])
            pre_gaps.append(g)

        post_gaps = []
        for i in range(n - 1):
            g = gap_duration(segment_timings[i][1], segment_timings[i + 1][0])
            post_gaps.append(g)
        post_gaps.append(0.0)

        scores = []
        smooth_window = self.config.SILENCE_SMOOTHING_WINDOW

        for i in range(n):
            combined = max(pre_gaps[i], post_gaps[i])
            score = self._gap_to_score(combined)
            score = self._smooth_at_index(scores, pre_gaps, i, smooth_window, score)
            scores.append(clamp(score, 0.0, 1.0))

        logger.debug(
            f"Silence scores computed for {n} segments",
            extra={"stage": "silence_detection"},
        )

        return scores

    def _gap_to_score(self, gap: float) -> float:
        """Convert a gap duration to a silence score."""
        if gap <= 0.5:
            return 1.0
        if gap >= self.config.SILENCE_HEAVY_THRESHOLD_SECONDS:
            return 0.0
        threshold = self.config.SILENCE_THRESHOLD_SECONDS
        if gap <= threshold:
            return 1.0 - (gap / threshold) * 0.3
        return max(0.0, 0.7 - ((gap - threshold) / (self.config.SILENCE_HEAVY_THRESHOLD_SECONDS - threshold)) * 0.7)

    def _smooth_at_index(
        self,
        current_scores: List[float],
        pre_gaps: List[float],
        i: int,
        window: int,
        fallback: float,
    ) -> float:
        """Apply moving average smoothing to silence scores."""
        n = len(pre_gaps)
        half = window // 2
        start = max(0, i - half)
        end = min(n, i + half + 1)
        vals = [self._gap_to_score(pre_gaps[j]) for j in range(start, end)]
        return sum(vals) / len(vals) if vals else fallback
