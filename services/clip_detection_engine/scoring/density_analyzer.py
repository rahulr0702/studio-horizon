"""
scoring/density_analyzer.py

Analyzes speech density (words per second) per transcript segment.
High-density segments indicate information-rich content.

Density score per segment:
  1.0 = ideal density (around DENSITY_IDEAL_WPS)
  0.0 = very sparse or extremely dense speech
"""

from __future__ import annotations

from typing import List

from ..config import ClipDetectionConfig, default_config
from ..utils.time_utils import clamp
from ..logging_config import get_logger

logger = get_logger("density_analyzer")


class DensityAnalyzer:
    """Computes per-segment speech density scores."""

    def __init__(self, config: ClipDetectionConfig = default_config) -> None:
        self.config = config

    def compute(self, words_per_second_list: List[float]) -> List[float]:
        """
        Args:
            words_per_second_list: Words per second for each segment.

        Returns:
            List of density scores [0, 1].
        """
        if not words_per_second_list:
            return []

        ideal = self.config.DENSITY_IDEAL_WPS
        tolerance = self.config.DENSITY_TOLERANCE
        lo = ideal - tolerance
        hi = ideal + tolerance

        scores = []
        for wps in words_per_second_list:
            if wps <= 0:
                scores.append(0.0)
            elif lo <= wps <= hi:
                scores.append(1.0)
            elif wps < lo:
                scores.append(clamp(wps / lo, 0.0, 1.0))
            else:
                scores.append(clamp(max(0.0, 1.0 - (wps - hi) * 0.3), 0.0, 1.0))

        logger.debug(
            f"Density scores computed for {len(scores)} segments",
            extra={"stage": "density_analysis"},
        )

        return scores
