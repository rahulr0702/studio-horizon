"""
scoring/keyword_scorer.py

Detects hook phrases and high-engagement keywords in transcript text.
Configurable phrase list — extend via environment variable.

Keyword score per segment:
  1.0 = multiple hook phrases matched
  0.0 = no hooks detected
"""

from __future__ import annotations

from typing import List

from ..config import ClipDetectionConfig, default_config
from ..utils.time_utils import clamp
from ..logging_config import get_logger

logger = get_logger("keyword_scorer")


class KeywordScorer:
    """Scores segments by presence of hook phrases and engagement triggers."""

    def __init__(self, config: ClipDetectionConfig = default_config) -> None:
        self.config = config

    def compute(
        self,
        texts: List[str],
        phrases: tuple = (),
    ) -> List[float]:
        """
        Args:
            texts: Normalized text for each segment.
            phrases: Optional override for hook phrases (uses config if empty).

        Returns:
            List of keyword scores [0, 1].
        """
        if not texts:
            return []

        hook_phrases = phrases or self.config.HOOK_PHRASES
        bonus = self.config.KEYWORD_BONUS_PER_MATCH
        cap = self.config.KEYWORD_SCORE_CAP

        raw_scores = []
        for text in texts:
            score = 0.0
            lower = text.lower()
            for phrase in hook_phrases:
                if phrase in lower:
                    score += bonus
            raw_scores.append(min(score, cap))

        context = self.config.KEYWORD_CONTEXT_WINDOW
        if context > 0:
            scores = self._spread_context(raw_scores, context, bonus)
        else:
            scores = raw_scores

        logger.debug(
            f"Keyword scores computed for {len(scores)} segments",
            extra={"stage": "keyword_scoring"},
        )

        return [clamp(s, 0.0, 1.0) for s in scores]

    def _spread_context(
        self, scores: List[float], window: int, bonus: float
    ) -> List[float]:
        """Spread keyword score to neighboring segments within window."""
        n = len(scores)
        expanded = list(scores)
        for i in range(n):
            if scores[i] > 0:
                for offset in range(1, window + 1):
                    if i - offset >= 0:
                        expanded[i - offset] = max(
                            expanded[i - offset], scores[i] * (1.0 - offset / (window + 1))
                        )
                    if i + offset < n:
                        expanded[i + offset] = max(
                            expanded[i + offset], scores[i] * (1.0 - offset / (window + 1))
                        )
        return expanded
