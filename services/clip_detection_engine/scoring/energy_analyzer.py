"""
scoring/energy_analyzer.py

Energy scoring — composite signal that amplifies segments with
high density AND keyword activity AND good pacing simultaneously.

Energy score per segment:
  1.0 = high density + hooks + dynamic pacing
  0.0 = low on all signals
"""

from __future__ import annotations

from typing import List

from ..config import ClipDetectionConfig, default_config
from ..utils.time_utils import clamp
from ..logging_config import get_logger

logger = get_logger("energy_analyzer")


class EnergyAnalyzer:
    """Computes per-segment energy scores by combining density, keyword, and pacing signals."""

    def __init__(self, config: ClipDetectionConfig = default_config) -> None:
        self.config = config

    def compute(
        self,
        density_scores: List[float],
        keyword_scores: List[float],
        pacing_scores: List[float],
    ) -> List[float]:
        """
        Args:
            density_scores:  Output of DensityAnalyzer.
            keyword_scores:  Output of KeywordScorer.
            pacing_scores:   Output of PacingAnalyzer.

        Returns:
            List of energy scores [0, 1].
        """
        n = len(density_scores)
        if n == 0:
            return []

        scores = []
        nonzero_keywords = sum(1 for k in keyword_scores if k > 0) if keyword_scores else 0
        has_keyword_activity = nonzero_keywords > 0

        for i in range(n):
            d = density_scores[i] if i < len(density_scores) else 0.0
            k = keyword_scores[i] if i < len(keyword_scores) else 0.0
            p = pacing_scores[i] if i < len(pacing_scores) else 0.0

            base = (d + p) * 0.5
            boost = 0.0

            if d > 0.7:
                boost += self.config.ENERGY_BOOST_HIGH_DENSITY
            if k > 0:
                boost += k * self.config.ENERGY_BOOST_KEYWORD
            if has_keyword_activity and d > 0.5 and p > 0.5:
                boost += 0.1

            scores.append(clamp(base + boost, 0.0, 1.0))

        logger.debug(
            f"Energy scores computed for {n} segments",
            extra={"stage": "energy_analysis"},
        )

        return scores
