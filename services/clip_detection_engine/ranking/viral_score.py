"""
ranking/viral_score.py

Calculates viral potential of clips based on:
  - presence of hook phrases
  - pacing variance (dynamic vs monotone)
  - multiple information-dense peaks
  - silence profile (minimal dead zones)

Viral score is a supplementary signal that boosts engagement_score.
"""

from __future__ import annotations

from typing import Dict, List

from ..config import ClipDetectionConfig, default_config
from ..contracts.clip_contracts import ClipCandidate, RankingMetadata
from ..logging_config import get_logger

logger = get_logger("viral_score")


class ViralScoreCalculator:
    """Calculates viral potential for clip candidates."""

    def __init__(self, config: ClipDetectionConfig = default_config) -> None:
        self.config = config

    def compute_for_clip(
        self,
        clip: ClipCandidate,
        segment_metadata: List[RankingMetadata],
    ) -> float:
        """
        Compute viral score for a single clip candidate.

        Args:
            clip: ClipCandidate with populated segment_indices.
            segment_metadata: Full list of ranking metadata per original segment.

        Returns:
            Viral score [0, 1].
        """
        indices = clip.segment_indices
        if not indices:
            return 0.0

        meta_slice = [
            segment_metadata[i]
            for i in indices
            if i < len(segment_metadata)
        ]

        if not meta_slice:
            return 0.0

        score = 0.0

        has_hook = any(m.keyword_score > 0 for m in meta_slice)
        if has_hook:
            score += self.config.VIRAL_HOOK_BONUS

        if len(meta_slice) >= 3:
            pacing_vals = [m.pacing_score for m in meta_slice]
            pacing_var = self._variance(pacing_vals)
            if pacing_var > 0.05:
                score += self.config.VIRAL_PACING_VARIANCE_BONUS * min(1.0, pacing_var * 5)

        density_peaks = sum(1 for m in meta_slice if m.density_score > 0.7)
        if density_peaks >= 2:
            score += self.config.VIRAL_MULTIPLE_PEAKS_BONUS

        avg_silence_penalty = sum(m.silence_penalty for m in meta_slice) / len(meta_slice)
        if avg_silence_penalty < 0.3:
            score -= 0.05
        elif avg_silence_penalty > 0.8:
            score += 0.05

        return max(0.0, min(1.0, score))

    def compute_all(
        self,
        clips: List[ClipCandidate],
        segment_metadata: List[RankingMetadata],
    ) -> List[float]:
        """Compute viral scores for all clips."""
        scores = []
        for clip in clips:
            s = self.compute_for_clip(clip, segment_metadata)
            scores.append(s)
        logger.debug(
            f"Viral scores computed for {len(clips)} clips",
            extra={"stage": "viral_scoring"},
        )
        return scores

    @staticmethod
    def _variance(values: List[float]) -> float:
        if len(values) < 2:
            return 0.0
        mean = sum(values) / len(values)
        return sum((v - mean) ** 2 for v in values) / len(values)
