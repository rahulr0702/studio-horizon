"""
scoring/surprise_detector.py

Detects surprise moments, pacing spikes, and emotional emphasis
in transcript segments — all GPU-free heuristics.

What constitutes a "surprise" or "emphasis" event:
  1. Pacing spike — sudden acceleration or deceleration in wps vs moving average
  2. Duration anomaly — a segment much shorter or longer than local neighbors
  3. Emphasis markers — short punchy segments following longer buildup
  4. Contrast breaks — abrupt change in speech pattern

All scores are [0, 1] where 1 = strong surprise/emphasis signal.
"""

from __future__ import annotations

from typing import List, Tuple

from ..config import ClipDetectionConfig, default_config
from ..logging_config import get_logger
from ..utils.time_utils import clamp

logger = get_logger("surprise_detector")


class SurpriseDetector:
    """Detects surprise, emphasis, and pacing spike moments."""

    def __init__(self, config: ClipDetectionConfig = default_config) -> None:
        self.config = config

    def compute(
        self,
        words_per_second_list: List[float],
        segment_timings: List[Tuple[float, float]],
    ) -> List[float]:
        """
        Compute surprise/emphasis score for each segment.

        Args:
            words_per_second_list: Words per second per segment.
            segment_timings:       List of (start, end) tuples.

        Returns:
            List of surprise scores [0, 1].
        """
        n = len(words_per_second_list)
        if n == 0:
            return []

        pacing_spikes = self._detect_pacing_spikes(words_per_second_list)
        duration_anomalies = self._detect_duration_anomalies(segment_timings)
        emphasis_markers = self._detect_emphasis_markers(
            words_per_second_list, segment_timings
        )

        scores = []
        for i in range(n):
            combined = (
                pacing_spikes[i] * 0.4
                + duration_anomalies[i] * 0.3
                + emphasis_markers[i] * 0.3
            )
            scores.append(clamp(combined, 0.0, 1.0))

        return scores

    def _detect_pacing_spikes(
        self, words_per_second_list: List[float]
    ) -> List[float]:
        """
        Detect segments where wps deviates significantly from local moving average.
        High deviation = pacing spike (either fast or slow).
        """
        n = len(words_per_second_list)
        if n <= 1:
            return [0.0] * n

        window = 3
        moving_avg = []
        for i in range(n):
            start = max(0, i - window)
            end = min(n, i + window + 1)
            avg = sum(words_per_second_list[start:end]) / (end - start)
            moving_avg.append(avg)

        scores = []
        threshold = self.config.SURPRISE_WPS_DEVIATION_THRESHOLD
        for i in range(n):
            if moving_avg[i] <= 0:
                scores.append(0.0)
                continue
            deviation = abs(words_per_second_list[i] - moving_avg[i])
            normalized = deviation / (moving_avg[i] + 0.01)
            score = min(1.0, normalized / (threshold + 0.1))
            scores.append(score)

        return scores

    def _detect_duration_anomalies(
        self, segment_timings: List[Tuple[float, float]]
    ) -> List[float]:
        """
        Detect segments with anomalous duration compared to neighbors.
        Very short segments after long ones or vice versa.
        """
        n = len(segment_timings)
        if n <= 1:
            return [0.0] * n

        durations = [end - start for start, end in segment_timings]
        window = 3
        scores = []

        for i in range(n):
            start = max(0, i - window)
            end = min(n, i + window + 1)
            neighbors = durations[:i] + durations[i + 1:end]
            if not neighbors:
                scores.append(0.0)
                continue

            local_mean = sum(neighbors) / len(neighbors)
            if local_mean <= 0:
                scores.append(0.0)
                continue

            dur_ratio = durations[i] / local_mean
            if dur_ratio < 0.3 or dur_ratio > 3.0:
                scores.append(1.0)
            elif dur_ratio < 0.5 or dur_ratio > 2.0:
                scores.append(0.6)
            elif dur_ratio < 0.7 or dur_ratio > 1.5:
                scores.append(0.3)
            else:
                scores.append(0.0)

        return scores

    def _detect_emphasis_markers(
        self,
        words_per_second_list: List[float],
        segment_timings: List[Tuple[float, float]],
    ) -> List[float]:
        """
        Detect emphasis patterns: short punchy segments following
        longer buildup segments with consistent density.
        """
        n = len(words_per_second_list)
        if n <= 1:
            return [0.0] * n

        durations = [end - start for start, end in segment_timings]
        scores = [0.0] * n

        for i in range(1, n):
            prev_dur = durations[i - 1]
            curr_dur = durations[i]

            if prev_dur <= 0 or curr_dur <= 0:
                continue

            dur_ratio = prev_dur / curr_dur
            if dur_ratio >= 2.0 and words_per_second_list[i] >= 1.5:
                scores[i] = 0.7
                scores[i - 1] = max(scores[i - 1], 0.3)
            elif dur_ratio >= 1.5 and words_per_second_list[i] >= 2.0:
                scores[i] = 0.4
                scores[i - 1] = max(scores[i - 1], 0.2)

        return scores
