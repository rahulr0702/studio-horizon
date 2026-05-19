"""
scoring/rhetorical_analyzer.py

Detects rhetorical patterns in transcript text and pacing for
punchlines, pivots, curiosity gaps, escalation, and contrast statements.

All heuristics are GPU-free and text-pattern-based.

Detection types:
  1. PUNCHLINE — short, dense segment following longer buildup
  2. RHETORICAL_PIVOT — contrast markers, topic shifts
  3. CURIOSITY_GAP — questions, open loops, "here's why" patterns
  4. ESCALATION — 3+ consecutive segments with increasing density
  5. CONTRAST — segments with contrast keywords (but, however, although, despite)
"""

from __future__ import annotations

from typing import List, Tuple

from ..config import ClipDetectionConfig, default_config
from ..logging_config import get_logger
from ..utils.time_utils import clamp

logger = get_logger("rhetorical_analyzer")

# Pattern groups (lowercased)
_PIVOT_MARKERS = frozenset({
    "but here's the thing", "however", "on the other hand",
    "that said", "having said that", "but what about",
    "the twist is", "here's where it gets", "but actually",
    "turns out", "it turns out", "actually though",
    "the problem is", "the thing is", "here's the problem",
})

_CURIOSITY_MARKERS = frozenset({
    "what if", "have you ever", "did you know", "here's why",
    "the reason", "here's the thing", "check this out",
    "wait until you", "you won't believe", "this is why",
    "the secret to", "imagine if", "what happens when",
    "the answer is", "here's what", "let me explain",
})

_CONTRAST_MARKERS = frozenset({
    "but", "however", "although", "though", "despite",
    "yet", "nevertheless", "nonetheless", "whereas",
    "while", "on the contrary", "conversely", "instead",
    "rather than", "unlike", "in contrast",
})

_EMPHASIS_MARKERS = frozenset({
    "this is", "that is", "it is", "they are",
    "we are", "i am", "you are", "the fact is",
    "the truth is", "the reality is",
})


class RhetoricalAnalyzer:
    """Detects rhetorical patterns for engagement scoring."""

    def __init__(self, config: ClipDetectionConfig = default_config) -> None:
        self.config = config

    def compute(
        self,
        words_per_second_list: List[float],
        texts: List[str],
    ) -> List[float]:
        """
        Compute rhetorical salience score for each segment.

        Args:
            words_per_second_list: Words per second per segment.
            texts:                 Normalized text per segment.

        Returns:
            List of rhetorical scores [0, 1].
        """
        n = len(words_per_second_list)
        if n == 0:
            return []

        punchline = self._detect_punchlines(words_per_second_list, texts)
        pivots = self._detect_rhetorical_pivots(texts)
        curiosity = self._detect_curiosity_gaps(texts)
        escalation = self._detect_escalation(words_per_second_list)
        contrast = self._detect_contrast(texts)

        scores = []
        for i in range(n):
            combined = (
                punchline[i] * 0.25
                + pivots[i] * 0.20
                + curiosity[i] * 0.25
                + escalation[i] * 0.15
                + contrast[i] * 0.15
            )
            scores.append(clamp(combined, 0.0, 1.0))

        return scores

    def _detect_punchlines(
        self,
        words_per_second_list: List[float],
        texts: List[str],
    ) -> List[float]:
        """
        Detect punchlines: short, dense segments following buildup.
        Also detects emphasis statements.
        """
        n = len(words_per_second_list)
        scores = [0.0] * n

        for i in range(n):
            lower = texts[i].lower()
            for marker in _EMPHASIS_MARKERS:
                if marker in lower:
                    d = words_per_second_list[i]
                    if 2.0 <= d <= 6.0:
                        scores[i] = max(scores[i], 0.6)
                    elif d > 6.0:
                        scores[i] = max(scores[i], 0.3)
                    else:
                        scores[i] = max(scores[i], 0.4)
                    break

        # Punchline pattern: short segment after longer one
        if n >= 2:
            for i in range(1, n):
                prev_d = words_per_second_list[i - 1]
                curr_d = words_per_second_list[i]
                if prev_d > 0 and curr_d / prev_d > 1.5 and curr_d >= 2.5:
                    scores[i] = max(scores[i], 0.5)

        return scores

    def _detect_rhetorical_pivots(self, texts: List[str]) -> List[float]:
        """Detect rhetorical pivot points — contrast transitions."""
        scores = []
        for text in texts:
            lower = text.lower()
            found = 0.0
            for marker in _PIVOT_MARKERS:
                if marker in lower:
                    found = 0.8
                    break
            if found == 0.0:
                for marker in _CONTRAST_MARKERS:
                    if marker in lower:
                        # Weaker signal for single-word markers
                        found = 0.3
                        break
            scores.append(found)
        return scores

    def _detect_curiosity_gaps(self, texts: List[str]) -> List[float]:
        """Detect curiosity gaps — hooks that make viewers want answers."""
        scores = []
        for text in texts:
            lower = text.lower()
            found = 0.0
            for marker in _CURIOSITY_MARKERS:
                if marker in lower:
                    found = 0.7
                    break
            if found == 0.0:
                if "?" in text:
                    found = 0.4
            scores.append(found)
        return scores

    def _detect_escalation(
        self,
        words_per_second_list: List[float],
    ) -> List[float]:
        """
        Detect escalation patterns: 3+ consecutive segments
        with increasing words-per-second (building intensity).
        """
        n = len(words_per_second_list)
        scores = [0.0] * n
        min_run = max(3, self.config.ESCALATION_MIN_RUN)

        run_start = 0
        while run_start < n:
            run_end = run_start
            while (
                run_end + 1 < n
                and words_per_second_list[run_end + 1]
                > words_per_second_list[run_end]
            ):
                run_end += 1

            run_len = run_end - run_start + 1
            if run_len >= min_run:
                # Score all segments in the escalation run
                bonus = self.config.ESCALATION_BONUS
                for j in range(run_start, run_end + 1):
                    position = (j - run_start) / max(1, run_len - 1)
                    scores[j] = bonus * (0.5 + position * 0.5)

            run_start += 1

        return scores

    def _detect_contrast(self, texts: List[str]) -> List[float]:
        """Detect contrast statements using contrast markers."""
        scores = []
        for text in texts:
            lower = text.lower()
            score = 0.0
            match_count = 0
            for marker in _CONTRAST_MARKERS:
                if marker in lower:
                    match_count += 1
            if match_count >= 2:
                score = 0.6
            elif match_count == 1:
                score = 0.25
            scores.append(score)
        return scores
