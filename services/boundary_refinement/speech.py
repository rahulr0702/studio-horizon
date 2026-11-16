"""Validated word and sentence timing for boundary refinement.

Transcript segments are useful for coarse timing, but their end timestamps do
not necessarily coincide with a sentence or even a word. This module builds a
small, read-only index from the transcript's word timestamps so the existing
boundary refinement engine can:

  * avoid cutting through a word,
  * complete the sentence that contains an original boundary when allowed, and
  * record explicit fallback evidence when word timing is missing or invalid.

It deliberately does not choose clip boundaries. Selection stays in the
existing ``BoundaryRefinementEngine``.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from services.video_intelligence_graph.models import VideoBrain


_EPSILON = 1e-4
_SENTENCE_END_RE = re.compile(r"[.!?](?:[\"')\]\u2019\u201d]+)?$")
_DECIMAL_RE = re.compile(r"^\d+[.,]\d+$")
_ABBREVIATIONS = {
    "mr.",
    "mrs.",
    "ms.",
    "dr.",
    "prof.",
    "sr.",
    "jr.",
    "st.",
    "vs.",
    "etc.",
    "e.g.",
    "i.e.",
}


@dataclass(frozen=True)
class SpeechWord:
    """A validated transcript word with absolute source timestamps."""

    text: str
    start: float
    end: float
    confidence: float = 0.5
    segment_index: int = 0
    word_index: int = 0


@dataclass(frozen=True)
class SentenceSpan:
    """A sentence-level span derived from word timing or a segment fallback."""

    start: float
    end: float
    text: str
    source: str = "words"
    confidence: float = 0.5
    words: tuple[SpeechWord, ...] = ()


@dataclass
class SpeechBoundaryIndex:
    """Validated word/sentence timings for one video."""

    words: list[SpeechWord] = field(default_factory=list)
    sentences: list[SentenceSpan] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    media_duration: Optional[float] = None
    word_timings_available: bool = False
    segment_fallback_used: bool = False

    def is_word_boundary(self, time: float, tolerance: float = 0.05) -> bool:
        """True when ``time`` is at a known word start or end."""
        return any(
            abs(word.start - time) <= tolerance
            or abs(word.end - time) <= tolerance
            for word in self.words
        )

    def is_sentence_boundary(self, time: float, tolerance: float = 0.05) -> bool:
        """True when ``time`` is at a known sentence start or end."""
        return any(
            abs(sentence.start - time) <= tolerance
            or abs(sentence.end - time) <= tolerance
            for sentence in self.sentences
        )

    def containing_word(
        self, time: float, tolerance: float = 0.02
    ) -> Optional[SpeechWord]:
        """Return the word whose interior contains ``time``.

        A time exactly on a word edge is already a safe boundary and therefore
        does not return a repair target.
        """
        matches = [
            word
            for word in self.words
            if word.start + tolerance < time < word.end - tolerance
        ]
        if not matches:
            return None
        return max(matches, key=lambda word: word.start)

    def containing_sentence(
        self, time: float, tolerance: float = 0.02
    ) -> Optional[SentenceSpan]:
        """Return the sentence whose interior contains ``time``."""
        matches = [
            sentence
            for sentence in self.sentences
            if sentence.start + tolerance < time < sentence.end - tolerance
        ]
        if not matches:
            return None
        return max(matches, key=lambda sentence: sentence.start)

    def natural_boundary_kind(self, time: float) -> str:
        """Classify an existing boundary as sentence, word, or neither."""
        if self.is_sentence_boundary(time):
            return "sentence"
        if self.is_word_boundary(time):
            return "word"
        return "none"

    def summary(self) -> dict[str, Any]:
        """Compact, JSON-safe evidence for refinement traces."""
        return {
            "word_timings_available": self.word_timings_available,
            "word_count": len(self.words),
            "sentence_count": len(self.sentences),
            "segment_fallback_used": self.segment_fallback_used,
            "media_duration": self.media_duration,
            "warnings": list(self.warnings),
        }


def build_speech_boundary_index(brain: VideoBrain) -> SpeechBoundaryIndex:
    """Build a validated index without inventing missing timestamps."""
    transcript = getattr(brain, "transcript", None)
    metadata = getattr(brain, "metadata", None)
    media_duration = _finite_positive(
        getattr(metadata, "duration_seconds", None)
    )
    index = SpeechBoundaryIndex(media_duration=media_duration)

    if transcript is None:
        index.warnings.append(
            "No transcript layer is available; word timings cannot be used."
        )
        return index

    segments = list(getattr(transcript, "segments", []) or [])
    if not segments:
        index.warnings.append(
            "Transcript has no segments; word timings cannot be used."
        )
        return index

    valid_words: list[SpeechWord] = []
    invalid_count = 0
    clamped_count = 0
    seen: set[tuple[float, float, str]] = set()

    for segment_index, segment in enumerate(segments):
        segment_words = list(getattr(segment, "words", []) or [])
        for word_index, word in enumerate(segment_words):
            text = " ".join(str(getattr(word, "word", "") or "").split())
            if not text:
                invalid_count += 1
                continue

            start = _finite_float(getattr(word, "start", None))
            end = _finite_float(getattr(word, "end", None))
            if start is None or end is None:
                invalid_count += 1
                continue
            if start < 0.0 or end <= start:
                invalid_count += 1
                continue
            if media_duration is not None and start >= media_duration:
                invalid_count += 1
                continue
            if media_duration is not None and end > media_duration:
                end = media_duration
                clamped_count += 1
                if end <= start:
                    invalid_count += 1
                    continue

            confidence = _finite_float(getattr(word, "confidence", None))
            if confidence is None:
                confidence = 0.5
            confidence = max(0.0, min(1.0, confidence))

            key = (round(start, 4), round(end, 4), text)
            if key in seen:
                continue
            seen.add(key)
            valid_words.append(
                SpeechWord(
                    text=text,
                    start=start,
                    end=end,
                    confidence=confidence,
                    segment_index=segment_index,
                    word_index=word_index,
                )
            )

    valid_words.sort(key=lambda word: (word.start, word.end, word.text))
    index.words = valid_words
    index.word_timings_available = bool(valid_words)

    if invalid_count:
        index.warnings.append(
            f"Skipped {invalid_count} transcript word(s) with missing, "
            "non-finite, or out-of-range timestamps."
        )
    if clamped_count:
        index.warnings.append(
            f"Clamped {clamped_count} transcript word end(s) to the media "
            "duration."
        )

    if not valid_words:
        index.warnings.append(
            "No valid word timings are available; segment-level sentence "
            "fallback will be used."
        )
        index.sentences = _segment_sentence_fallback(segments, media_duration)
        index.segment_fallback_used = bool(index.sentences)
        return index

    index.sentences = _build_sentence_spans(valid_words, segments)
    if not index.sentences:
        index.warnings.append(
            "Word timings contained no sentence-final punctuation; "
            "segment-level sentence fallback will be used."
        )
        index.sentences = _segment_sentence_fallback(segments, media_duration)
        index.segment_fallback_used = bool(index.sentences)

    return index


def _build_sentence_spans(
    words: list[SpeechWord],
    segments: list[Any],
) -> list[SentenceSpan]:
    """Group validated words into sentence spans using punctuation."""
    words_by_segment: dict[int, list[SpeechWord]] = {}
    for word in words:
        words_by_segment.setdefault(word.segment_index, []).append(word)

    spans: list[SentenceSpan] = []
    current: list[SpeechWord] = []

    def close_current() -> None:
        nonlocal current
        if not current:
            return
        text = " ".join(word.text for word in current).strip()
        if text:
            confidence = sum(word.confidence for word in current) / len(current)
            spans.append(
                SentenceSpan(
                    start=current[0].start,
                    end=current[-1].end,
                    text=text,
                    source="words",
                    confidence=round(confidence, 4),
                    words=tuple(current),
                )
            )
        current = []

    for segment_index, segment in enumerate(segments):
        segment_words = words_by_segment.get(segment_index, [])
        for word in segment_words:
            current.append(word)
            if _is_sentence_final(word.text):
                close_current()

        # Whisper sometimes attaches sentence punctuation to the segment text
        # but not to the final word. Treat that as a sentence end only when the
        # segment text itself clearly ends with terminal punctuation.
        segment_text = str(getattr(segment, "text", "") or "").strip()
        if current and _is_sentence_final(segment_text):
            close_current()

    close_current()
    return spans


def _segment_sentence_fallback(
    segments: list[Any],
    media_duration: Optional[float],
) -> list[SentenceSpan]:
    """Use segment timings only when word timings cannot supply a sentence."""
    spans: list[SentenceSpan] = []
    for segment in segments:
        text = " ".join(str(getattr(segment, "text", "") or "").split())
        if not text or not _is_sentence_final(text):
            continue
        start = _finite_float(getattr(segment, "start", None))
        end = _finite_float(getattr(segment, "end", None))
        if start is None or end is None or start < 0.0 or end <= start:
            continue
        if media_duration is not None:
            if start >= media_duration:
                continue
            end = min(end, media_duration)
            if end <= start:
                continue
        confidence = _finite_float(getattr(segment, "confidence", None))
        spans.append(
            SentenceSpan(
                start=start,
                end=end,
                text=text,
                source="segment_fallback",
                confidence=0.5 if confidence is None else max(0.0, min(1.0, confidence)),
            )
        )
    return spans


def _is_sentence_final(text: str) -> bool:
    stripped = " ".join(str(text or "").split())
    if not stripped or _DECIMAL_RE.match(stripped):
        return False
    base = stripped.rstrip("\"')\]\u2019\u201d}")
    if base.lower() in _ABBREVIATIONS:
        return False
    return bool(_SENTENCE_END_RE.search(stripped))


def _finite_float(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _finite_positive(value: Any) -> Optional[float]:
    number = _finite_float(value)
    if number is None or number <= 0.0:
        return None
    return number
