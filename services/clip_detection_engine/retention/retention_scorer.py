"""
Retention scorer — text-based engagement signal detection.

Analyzes transcript text to identify:
  - Curiosity hooks: questions, bold claims, "this is why", reveal language
  - Emotional intensity: charged words, exclamation, dramatic language
  - Storytelling structure: setup → payoff, contrast, callbacks
  - Pacing signals: short/long sentence patterns, rapid speech markers
  - Payoff moments: conclusive statements, reveals, mic-drop lines
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger("retention_scorer")


@dataclass
class RetentionSignals:
    """Structured retention signals for a text segment."""
    hook_score: float = 0.0
    emotional_intensity: float = 0.0
    pacing_shift: float = 0.0
    payoff_score: float = 0.0
    surprise_score: float = 0.0
    controversy_score: float = 0.0
    storytelling_score: float = 0.0
    reasons: list[str] = field(default_factory=list)

    @property
    def composite_score(self) -> float:
        """Weighted combination for engagement boost."""
        return (
            self.hook_score * 0.30
            + self.emotional_intensity * 0.20
            + self.payoff_score * 0.20
            + self.surprise_score * 0.15
            + self.storytelling_score * 0.10
            + self.controversy_score * 0.05
        )


# ── Pattern libraries ────────────────────────────────────────────────────────

CURIOSITY_HOOK_PATTERNS = [
    r"\bwait\b",
    r"\bwatch this\b",
    r"\byou won.+\b(believe|guess|expect)",
    r"\bhere'?s the (thing|deal|truth|reason)\b",
    r"\bthe (real|actual|crazy) (reason|truth)\b",
    r"\bthis is why\b",
    r"\bthis is (what|how|where|when)\b",
    r"\bi can'?t believe\b",
    r"\byou need to (know|see|hear|understand)\b",
    r"\bguess what\b",
    r"\blet me tell you\b",
    r"\bi didn'?t (know|realize|expect)\b",
    r"\bthe moment (i|we|he|she|they)\b",
    r"\bwhat (happens|happened) (next|when)\b",
    r"\?\s*$",  # ends with question mark
]

EMOTIONAL_INTENSITY_PATTERNS = [
    r"\b(incredible|amazing|unbelievable|extraordinary)\b",
    r"\b(terrifying|horrifying|devastating|heartbreaking)\b",
    r"\b(genius|brilliant|masterpiece|perfect)\b",
    r"\b(disaster|catastrophe|nightmare|worst)\b",
    r"\b(love|hate|despise|adore|crazy about)\b",
    r"\b(furious|ecstatic|devastated|thrilled)\b",
    r"\b(shocking|stunning|breathtaking|mind.?blowing)\b",
    r"\b(dangerous|risky|crazy|insane|ludicrous)\b",
    r"!+",  # exclamation marks
    r"\b(absolutely|totally|completely|utterly)\b",
]

PAYOFF_PATTERNS = [
    r"\b(that'?s why|that'?s how|that'?s what)\b",
    r"\b(and that'?s|and there you have|and there it is)\b",
    r"\b(the answer is|the result|the outcome)\b",
    r"\b(in the end|finally|ultimately|at last)\b",
    r"\b(so there you go|there you have it|and we'?re done)\b",
    r"\b(mic drop|drop the mic|nuff said)\b",
    r"\b(case closed|end of story|period|full stop)\b",
]

SURPRISE_PATTERNS = [
    r"\b(suddenly|out of nowhere|unexpectedly)\b",
    r"\b(plot twist|twist|turns out)\b",
    r"\b(i didn'?t see that coming|no one saw that coming)\b",
    r"\b(what the|oh my|holy|no way)\b",
    r"\b(surprise|shock|reveal|unveil)\b",
    r"\b(actually|turns? out)\b",
]

CONTROVERSY_PATTERNS = [
    r"\b(controversial|unpopular opinion|hot take)\b",
    r"\b(fight me|debate me|change my mind)\b",
    r"\b(i said what i said|don'?t @ me)\b",
    r"\b(unpopular|heresy|blasphemy)\b",
    r"\b(prove me wrong|tell me i'?m wrong)\b",
]

STORYTELLING_PATTERNS = [
    r"\b(once upon a time|back when|years ago)\b",
    r"\b(let me set the scene|picture this|imagine this)\b",
    r"\b(fast forward|meanwhile|later that)\b",
    r"\b(flashback|earlier|previously)\b",
    r"\b(little did (i|we|he|she|they) know)\b",
    r"\b(what (i|we) didn'?t (know|realize) (then|at the time))\b",
]

SPECIAL_HOOK_WORDS = {
    "this", "why", "how", "what", "secret", "truth", "real",
    "actually", "finally", "revealed", "exposed", "proof",
    "science", "study", "research", "data", "facts",
}


class RetentionScorer:
    """
    Analyze transcript text for retention signals.

    Usage:
        scorer = RetentionScorer()
        signals = scorer.analyze("Wait, this is why you won't believe what happens next!")
        print(signals.hook_score, signals.emotional_intensity)
        print(signals.reasons)
    """

    def __init__(self) -> None:
        self._hook_patterns = [re.compile(p, re.IGNORECASE) for p in CURIOSITY_HOOK_PATTERNS]
        self._emotion_patterns = [re.compile(p, re.IGNORECASE) for p in EMOTIONAL_INTENSITY_PATTERNS]
        self._payoff_patterns = [re.compile(p, re.IGNORECASE) for p in PAYOFF_PATTERNS]
        self._surprise_patterns = [re.compile(p, re.IGNORECASE) for p in SURPRISE_PATTERNS]
        self._controversy_patterns = [re.compile(p, re.IGNORECASE) for p in CONTROVERSY_PATTERNS]
        self._storytelling_patterns = [re.compile(p, re.IGNORECASE) for p in STORYTELLING_PATTERNS]

    def analyze(self, text: str) -> RetentionSignals:
        """
        Analyze a transcript text for all retention signals.

        Args:
            text: Transcript excerpt to analyze.

        Returns:
            RetentionSignals with all component scores and reasons.
        """
        if not text or not text.strip():
            return RetentionSignals()

        signals = RetentionSignals()
        reasons: list[str] = []

        # Hook detection
        hook_count = self._count_matches(text, self._hook_patterns)
        signals.hook_score = min(1.0, hook_count * 0.25)
        if hook_count > 0:
            if hook_count >= 2:
                reasons.append("Strong curiosity hook")
            else:
                reasons.append("Curiosity hook detected")

        # Emotional intensity
        emotion_count = self._count_matches(text, self._emotion_patterns)
        signals.emotional_intensity = min(1.0, emotion_count * 0.30)
        if emotion_count > 0:
            if emotion_count >= 2:
                reasons.append("High emotional intensity")
            elif emotion_count == 1:
                reasons.append("Emotional language")

        # Payoff detection
        payoff_count = self._count_matches(text, self._payoff_patterns)
        signals.payoff_score = min(1.0, payoff_count * 0.30)
        if payoff_count > 0:
            reasons.append("Payoff moment")

        # Surprise detection
        surprise_count = self._count_matches(text, self._surprise_patterns)
        signals.surprise_score = min(1.0, surprise_count * 0.30)
        if surprise_count > 0:
            reasons.append("Surprise/reveal moment")

        # Controversy detection
        controversy_count = self._count_matches(text, self._controversy_patterns)
        signals.controversy_score = min(1.0, controversy_count * 0.30)
        if controversy_count > 0:
            reasons.append("Controversial statement")

        # Storytelling structure
        story_count = self._count_matches(text, self._storytelling_patterns)
        signals.storytelling_score = min(1.0, story_count * 0.25)
        if story_count > 0:
            reasons.append("Storytelling structure")

        # Pacing shift: detect sentence length patterns
        signals.pacing_shift = self._detect_pacing_shift(text)

        # Hook word density in first 100 chars (lead scoring)
        lead = text[:100].lower().split()
        hook_word_density = sum(1 for w in lead if w in SPECIAL_HOOK_WORDS) / max(len(lead), 1)
        if hook_word_density > 0.15:
            signals.hook_score = max(signals.hook_score, 0.7)
            if "Strong curiosity hook" not in reasons:
                reasons.append("Strong curiosity hook")

        # Exclamation bonus
        exclamation_count = text.count("!")
        if exclamation_count >= 2:
            signals.emotional_intensity = min(1.0, signals.emotional_intensity + 0.2)

        # Deduplicate and limit reasons
        seen: set[str] = set()
        unique_reasons: list[str] = []
        for r in reasons:
            if r not in seen:
                seen.add(r)
                unique_reasons.append(r)
        signals.reasons = unique_reasons[:5]

        return signals

    # ------------------------------------------------------------------
    # Hook word density for lead scoring
    # ------------------------------------------------------------------

    @staticmethod
    def score_lead(text: str, window_chars: int = 100) -> float:
        """
        Score the first ``window_chars`` characters of text for
        hook word density.

        Returns 0.0–1.0.
        """
        lead = text[:window_chars].lower().split()
        if not lead:
            return 0.0
        density = sum(1 for w in lead if w.strip(".,!?\"'") in SPECIAL_HOOK_WORDS) / len(lead)
        return min(1.0, density * 5.0)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _count_matches(text: str, patterns: list[re.Pattern]) -> int:
        """Count total pattern matches across all patterns."""
        return sum(1 for p in patterns if p.search(text))

    @staticmethod
    def _detect_pacing_shift(text: str) -> float:
        """
        Detect pacing shifts from sentence length variance.

        A high variance in sentence lengths within a short window
        indicates a pacing shift (e.g., short punchy sentences
        followed by longer explanatory ones).
        """
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 5]
        if len(sentences) < 3:
            return 0.0

        lengths = [len(s.split()) for s in sentences]
        mean_len = sum(lengths) / len(lengths)
        variance = sum((l - mean_len) ** 2 for l in lengths) / len(lengths)

        # Normalize: a variance of ~25 is a strong pacing shift
        score = min(1.0, variance / 25.0)
        return score


# ── Integration helper ───────────────────────────────────────────────────────

def enrich_clip_with_retention(
    clip_text: str,
    clip_start_time: float,
    clip_end_time: float,
    transcript_segments: list,
    existing_reasons: list[str] | None = None,
) -> tuple[float, list[str]]:
    """
    Analyze a clip's transcript text and calculate retention-based
    engagement boost.

    Args:
        clip_text: The transcript excerpt for this clip.
        clip_start_time: Clip start in seconds.
        clip_end_time: Clip end in seconds.
        transcript_segments: List of TranscriptSegment objects.
        existing_reasons: Existing engagement reasons to extend.

    Returns:
        (retention_boost, reasons) where boost is 0.0–0.5 additive
        to the engagement_score.
    """
    scorer = RetentionScorer()
    signals = scorer.analyze(clip_text)
    reasons = list(existing_reasons or [])

    # Add retention reasons
    for r in signals.reasons:
        if r not in reasons:
            reasons.append(r)

    # Calculate boost (capped at 0.5)
    boost = signals.composite_score * 0.4
    boost = min(0.5, max(0.0, boost))

    return boost, reasons
