"""
scoring/pacing_analyzer.py

Analyzes speech pacing — rate of delivery and pacing changes.
High pacing variance indicates dynamic/engaging speech.

Pacing score per segment:
  1.0 = optimal pacing with good variance
  0.0 = monotone or erratic pacing
"""

from __future__ import annotations

from typing import List

from ..config import ClipDetectionConfig, default_config
from ..utils.time_utils import clamp
from ..logging_config import get_logger

logger = get_logger("pacing_analyzer")


class PacingAnalyzer:
    """Computes per-segment pacing scores based on speech rate and variance."""

    def __init__(self, config: ClipDetectionConfig = default_config) -> None:
        self.config = config

    def compute(
        self,
        words_per_second_list: List[float],
    ) -> List[float]:
        """
        Args:
            words_per_second_list: Words per second for each segment.

        Returns:
            List of pacing scores [0, 1].
        """
        n = len(words_per_second_list)
        if n == 0:
            return []
        if n == 1:
            return [0.5]

        window = min(self.config.PACING_WINDOW, n)
        moving_avg = self._moving_average(words_per_second_list, window)

        scores = []
        for i in range(n):
            deviation = abs(words_per_second_list[i] - moving_avg[i])
            avg_wps = sum(words_per_second_list) / n
            normalized_dev = deviation / (avg_wps + 0.01)
            score = 0.3 + clamp(normalized_dev * 1.5, 0.0, 0.7)
            scores.append(clamp(score, 0.0, 1.0))

        logger.debug(
            f"Pacing scores computed for {n} segments",
            extra={"stage": "pacing_analysis"},
        )

        return scores

    def _moving_average(self, values: List[float], window: int) -> List[float]:
        """Compute centered moving average."""
        n = len(values)
        result = [0.0] * n
        half = window // 2
        for i in range(n):
            start = max(0, i - half)
            end = min(n, i + half + 1)
            result[i] = sum(values[start:end]) / (end - start)
        return result
