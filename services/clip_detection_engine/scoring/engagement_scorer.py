"""
scoring/engagement_scorer.py

Orchestrates all scoring analyzers and produces final per-segment
engagement scores via weighted combination with score amplification.

Engagement score per segment:
  weighted sum of silence, density, pacing, keyword, surprise, rhetorical,
  energy, and viral signals, followed by mean-centered amplification
  to spread score distribution.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from ..config import ClipDetectionConfig, default_config
from ..contracts.clip_contracts import RankingMetadata
from ..logging_config import get_logger
from .density_analyzer import DensityAnalyzer
from .energy_analyzer import EnergyAnalyzer
from .keyword_scorer import KeywordScorer
from .pacing_analyzer import PacingAnalyzer
from .rhetorical_analyzer import RhetoricalAnalyzer
from .silence_detector import SilenceDetector
from .surprise_detector import SurpriseDetector

logger = get_logger("engagement_scorer")


class EngagementScorer:
    """Aggregates all sub-scores into final per-segment engagement scores."""

    def __init__(self, config: ClipDetectionConfig = default_config) -> None:
        self.config = config
        self.silence_detector = SilenceDetector(config)
        self.density_analyzer = DensityAnalyzer(config)
        self.keyword_scorer = KeywordScorer(config)
        self.pacing_analyzer = PacingAnalyzer(config)
        self.energy_analyzer = EnergyAnalyzer(config)
        self.surprise_detector = SurpriseDetector(config)
        self.rhetorical_analyzer = RhetoricalAnalyzer(config)

    def score_segments(
        self,
        segment_timings: List[Tuple[float, float]],
        words_per_second_list: List[float],
        texts: List[str],
    ) -> List[float]:
        """
        Compute engagement score for each segment with score amplification.

        Args:
            segment_timings:     List of (start, end) in seconds.
            words_per_second_list: Words per second per segment.
            texts:               Normalized text per segment.

        Returns:
            List of engagement scores [0, 1].
        """
        n = len(segment_timings)
        if n == 0:
            return []

        silence_scores = self.silence_detector.compute(segment_timings)
        density_scores = self.density_analyzer.compute(words_per_second_list)
        keyword_scores = self.keyword_scorer.compute(texts)
        pacing_scores = self.pacing_analyzer.compute(words_per_second_list)
        energy_scores = self.energy_analyzer.compute(
            density_scores, keyword_scores, pacing_scores
        )
        surprise_scores = self.surprise_detector.compute(
            words_per_second_list, segment_timings
        )
        rhetorical_scores = self.rhetorical_analyzer.compute(
            words_per_second_list, texts
        )

        w_density = self.config.DENSITY_WEIGHT
        w_pacing = self.config.PACING_WEIGHT
        w_keyword = self.config.KEYWORD_WEIGHT
        w_surprise = self.config.SURPRISE_WEIGHT
        w_rhetorical = self.config.RHETORICAL_WEIGHT
        w_energy = self.config.ENERGY_WEIGHT

        raw_scores = []
        for i in range(n):
            s = silence_scores[i] if i < len(silence_scores) else 0.0
            d = density_scores[i] if i < len(density_scores) else 0.0
            k = keyword_scores[i] if i < len(keyword_scores) else 0.0
            p = pacing_scores[i] if i < len(pacing_scores) else 0.0
            e = energy_scores[i] if i < len(energy_scores) else 0.0
            su = surprise_scores[i] if i < len(surprise_scores) else 0.0
            r = rhetorical_scores[i] if i < len(rhetorical_scores) else 0.0

            engagement = (
                w_density * d
                + w_pacing * p
                + w_keyword * k
                + w_surprise * su
                + w_rhetorical * r
                + w_energy * e
            )
            raw_scores.append(max(0.0, min(1.0, engagement)))

        amplified = self._amplify_scores(raw_scores)

        # Log distribution stats for observability
        if amplified:
            min_s = min(amplified)
            max_s = max(amplified)
            mean_s = sum(amplified) / len(amplified)
            nonzero = sum(1 for s in amplified if s > self.config.SCORE_FLOOR)
            logger.info(
                f"Engagement scores: {n} segments, "
                f"range=[{min_s:.3f}, {max_s:.3f}], mean={mean_s:.3f}, "
                f"nonzero={nonzero}/{n}",
                extra={"stage": "engagement_scoring"},
            )

        return amplified

    def score_segments_with_metadata(
        self,
        segment_timings: List[Tuple[float, float]],
        words_per_second_list: List[float],
        texts: List[str],
    ) -> Tuple[List[float], List[RankingMetadata]]:
        """
        Compute engagement scores and return detailed metadata per segment.
        """
        n = len(segment_timings)
        if n == 0:
            return [], []

        silence_scores = self.silence_detector.compute(segment_timings)
        density_scores = self.density_analyzer.compute(words_per_second_list)
        keyword_scores = self.keyword_scorer.compute(texts)
        pacing_scores = self.pacing_analyzer.compute(words_per_second_list)
        energy_scores = self.energy_analyzer.compute(
            density_scores, keyword_scores, pacing_scores
        )
        surprise_scores = self.surprise_detector.compute(
            words_per_second_list, segment_timings
        )
        rhetorical_scores = self.rhetorical_analyzer.compute(
            words_per_second_list, texts
        )

        w_density = self.config.DENSITY_WEIGHT
        w_pacing = self.config.PACING_WEIGHT
        w_keyword = self.config.KEYWORD_WEIGHT
        w_surprise = self.config.SURPRISE_WEIGHT
        w_rhetorical = self.config.RHETORICAL_WEIGHT
        w_energy = self.config.ENERGY_WEIGHT

        raw_scores = []
        metadatas = []

        for i in range(n):
            s = silence_scores[i] if i < len(silence_scores) else 0.0
            d = density_scores[i] if i < len(density_scores) else 0.0
            k = keyword_scores[i] if i < len(keyword_scores) else 0.0
            p = pacing_scores[i] if i < len(pacing_scores) else 0.0
            e = energy_scores[i] if i < len(energy_scores) else 0.0
            su = surprise_scores[i] if i < len(surprise_scores) else 0.0
            r = rhetorical_scores[i] if i < len(rhetorical_scores) else 0.0

            engagement = (
                w_density * d
                + w_pacing * p
                + w_keyword * k
                + w_surprise * su
                + w_rhetorical * r
                + w_energy * e
            )
            raw_scores.append(max(0.0, min(1.0, engagement)))

            metadatas.append(RankingMetadata(
                density_score=d,
                pacing_score=p,
                keyword_score=k,
                silence_penalty=1.0 - s,
                energy_score=e,
                viral_score=0.0,
            ))

        amplified = self._amplify_scores(raw_scores)

        if amplified:
            logger.info(
                f"Engagement scores (with metadata): {n} segments, "
                f"mean={sum(amplified)/len(amplified):.3f}",
                extra={"stage": "engagement_scoring"},
            )

        return amplified, metadatas

    def _amplify_scores(self, scores: List[float]) -> List[float]:
        """
        Amplify score distribution by stretching deviations from the mean.
        This creates better separation between weak and strong candidates.
        """
        if not scores:
            return []

        n = len(scores)
        mean = sum(scores) / n
        amplification = self.config.SCORE_AMPLIFICATION
        floor = self.config.SCORE_FLOOR

        amplified = []
        for s in scores:
            deviation = s - mean
            amplified_s = mean + deviation * amplification
            amplified_s = max(floor, min(1.0, amplified_s))
            amplified.append(amplified_s)

        return amplified
