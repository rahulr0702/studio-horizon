"""Clip-relative caption events built from real transcript word timings.

The renderer receives one final clip range. This module selects transcript words
that overlap that range, clamps crossing words to the clip, and groups the words
into readable caption events. Every event timestamp is derived from a word
timestamp; no timestamp is fabricated when word timing is missing.

The resulting captions are phrase-level (several words per event), not karaoke
word highlighting. Callers must expose ``timing_source`` so a fallback is never
mistaken for word-timed output.

Edited caption text keeps word timing (``edited_text``): the edited words are
aligned to the spoken words with a sequence diff. Unchanged words and one-to-one
corrections keep their exact timestamps; split, merged or inserted words are
timed inside the real span of the words they replace or sit between; deleted
words are dropped. If fewer than half of the edited words can be matched, the
edit is treated as a rewrite and no word timing is claimed.
"""

from __future__ import annotations

import difflib
import math
import re
from dataclasses import dataclass, field
from typing import Any

from services.video_rendering_engine.contracts.editable_clip import SubtitleEvent


_EPSILON = 1e-4


@dataclass
class CaptionTimingResult:
    """Word-timed caption events plus explicit provenance."""

    events: list[SubtitleEvent] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    word_count: int = 0
    timing_source: str = "none"
    # Edited-text alignment provenance (all zero when the text is unedited).
    exact_words: int = 0
    interpolated_words: int = 0
    dropped_words: int = 0

    @property
    def used_word_timestamps(self) -> bool:
        return bool(self.events) and self.timing_source == "word_timestamps"


@dataclass(frozen=True)
class _ClipWord:
    text: str
    start: float
    end: float
    source_start: float
    source_end: float


def build_word_timed_caption_events(
    transcript: Any,
    clip_start: float,
    clip_end: float,
    *,
    edited_text: str | None = None,
    max_words: int = 6,
    max_chars: int = 48,
    max_event_seconds: float = 4.5,
    min_match_ratio: float = 0.5,
) -> CaptionTimingResult:
    """Build readable, clip-relative caption events from transcript words.

    Words crossing either clip edge are kept when they overlap the clip and are
    clamped to the final range. A word that does not overlap the clip is never
    included.
    """
    result = CaptionTimingResult()
    if transcript is None:
        result.warnings.append(
            "Transcript layer is unavailable; word-timed captions cannot be built."
        )
        return result

    clip_start = float(clip_start)
    clip_end = float(clip_end)
    if (
        not math.isfinite(clip_start)
        or not math.isfinite(clip_end)
        or clip_end <= clip_start
    ):
        result.warnings.append(
            "Clip range is invalid; word-timed captions cannot be built."
        )
        return result

    words: list[_ClipWord] = []
    invalid_count = 0
    seen: set[tuple[float, float, str]] = set()
    for segment in getattr(transcript, "segments", []) or []:
        for word in getattr(segment, "words", []) or []:
            text = " ".join(str(getattr(word, "word", "") or "").split())
            if not text:
                invalid_count += 1
                continue

            start = _finite_float(getattr(word, "start", None))
            end = _finite_float(getattr(word, "end", None))
            if start is None or end is None or end <= start:
                invalid_count += 1
                continue
            if end <= clip_start + _EPSILON or start >= clip_end - _EPSILON:
                continue

            clipped_start = max(start, clip_start)
            clipped_end = min(end, clip_end)
            if clipped_end <= clipped_start + _EPSILON:
                continue

            key = (round(start, 4), round(end, 4), text)
            if key in seen:
                continue
            seen.add(key)
            words.append(
                _ClipWord(
                    text=text,
                    start=clipped_start - clip_start,
                    end=clipped_end - clip_start,
                    source_start=start,
                    source_end=end,
                )
            )

    if invalid_count:
        result.warnings.append(
            f"Skipped {invalid_count} transcript word(s) with missing or "
            "invalid timestamps while building captions."
        )

    if not words:
        result.warnings.append(
            "No valid transcript words overlap this clip; word-timed captions "
            "are unavailable."
        )
        return result

    words.sort(key=lambda item: (item.start, item.end, item.text))

    if edited_text is not None and edited_text.strip():
        aligned = align_edited_words(words, edited_text)
        if aligned is None or aligned.match_ratio < min_match_ratio:
            result.warnings.append(
                "Edited caption text is not word-timed: it differs too much "
                "from the spoken words to keep their timing, so estimated text "
                "timing will be used."
            )
            return result
        words = aligned.words
        result.exact_words = aligned.exact
        result.interpolated_words = aligned.interpolated
        result.dropped_words = aligned.dropped
        if aligned.interpolated:
            result.warnings.append(
                f"{aligned.interpolated} edited word(s) were timed inside the real "
                "span of the words they replace; all other words keep their "
                "spoken timestamps."
            )

    result.word_count = len(words)

    groups: list[list[_ClipWord]] = []
    current: list[_ClipWord] = []
    current_chars = 0

    def flush() -> None:
        nonlocal current, current_chars
        if current:
            groups.append(current)
        current = []
        current_chars = 0

    for word in words:
        if current:
            gap = word.start - current[-1].end
            projected_chars = current_chars + 1 + len(word.text)
            projected_duration = word.end - current[0].start
            if (
                len(current) >= max_words
                or projected_chars > max_chars
                or gap > 0.9
                or projected_duration > max_event_seconds
            ):
                flush()

        current.append(word)
        current_chars += len(word.text) + (1 if len(current) > 1 else 0)

        if _is_sentence_final(word.text):
            flush()

    flush()

    duration = clip_end - clip_start
    previous_end = 0.0
    events: list[SubtitleEvent] = []
    for group in groups:
        start = max(0.0, min(group[0].start, duration))
        end = max(0.0, min(group[-1].end, duration))
        if start < previous_end:
            start = previous_end
        if end <= start + _EPSILON:
            continue
        text = " ".join(word.text for word in group).strip()
        text = text.replace("{", "(").replace("}", ")")
        if not text:
            continue
        events.append(
            SubtitleEvent(
                start=round(start, 3),
                end=round(end, 3),
                text=text,
            )
        )
        previous_end = end

    if events:
        result.events = events
        result.timing_source = "word_timestamps"
    else:
        result.warnings.append(
            "Word timings produced no non-empty caption events; word-timed "
            "captions are unavailable."
        )
    return result


@dataclass
class _Alignment:
    words: list[_ClipWord]
    exact: int
    interpolated: int
    dropped: int
    unchanged: int  # tokens identical to a spoken word (difflib "equal")

    @property
    def match_ratio(self) -> float:
        # Only unchanged words prove the edit still follows the speech; a
        # same-length rewrite replaces every word one-to-one and must not pass.
        total = self.exact + self.interpolated
        return self.unchanged / total if total else 0.0


_NORMALISE = re.compile(r"[^\w']+", re.UNICODE)


def _norm(token: str) -> str:
    return _NORMALISE.sub("", token.lower())


def _spread(span_start: float, span_end: float, texts: list[str]) -> list[tuple[float, float]]:
    """Split [start, end] across ``texts`` in proportion to their length."""
    weights = [max(1, len(t)) for t in texts]
    total = float(sum(weights))
    out, cursor = [], span_start
    for weight in weights:
        step = (span_end - span_start) * weight / total
        out.append((cursor, cursor + step))
        cursor += step
    return out


def align_edited_words(original: list[_ClipWord], edited_text: str) -> _Alignment | None:
    """Give every edited word a timestamp derived from the spoken words."""
    tokens = [" ".join(t.split()).replace("{", "(").replace("}", ")") for t in edited_text.split()]
    tokens = [t for t in tokens if t]
    if not tokens or not original:
        return None
    a = [_norm(w.text) for w in original]
    b = [_norm(t) for t in tokens]
    matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)

    placed: list[_ClipWord | None] = [None] * len(tokens)
    exact = interpolated = dropped = unchanged = 0

    def make(text: str, start: float, end: float, src: _ClipWord) -> _ClipWord:
        return _ClipWord(text=text, start=start, end=end,
                         source_start=src.source_start, source_end=src.source_end)

    pending_inserts: list[tuple[int, int, int]] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                w = original[i1 + k]
                placed[j1 + k] = make(tokens[j1 + k], w.start, w.end, w)
                exact += 1
                unchanged += 1
        elif tag == "replace":
            olds, news = original[i1:i2], tokens[j1:j2]
            if len(olds) == len(news):
                # One-to-one correction (e.g. a misheard word): keep its timing.
                for k, w in enumerate(olds):
                    placed[j1 + k] = make(news[k], w.start, w.end, w)
                    exact += 1
            else:
                spans = _spread(olds[0].start, olds[-1].end, news)
                for k, (s, e) in enumerate(spans):
                    placed[j1 + k] = make(news[k], s, e, olds[min(k, len(olds) - 1)])
                interpolated += len(news)
                dropped += max(0, len(olds) - len(news))
        elif tag == "delete":
            dropped += i2 - i1
        elif tag == "insert":
            pending_inserts.append((i1, j1, j2))

    for i1, j1, j2 in pending_inserts:
        news = tokens[j1:j2]
        left = next((placed[j] for j in range(j1 - 1, -1, -1) if placed[j] is not None), None)
        right = next((placed[j] for j in range(j2, len(placed)) if placed[j] is not None), None)
        gap_start = left.end if left else (right.start if right else 0.0)
        gap_end = right.start if right else (left.end if left else 0.0)
        if gap_end - gap_start >= 0.12 * len(news):
            spans = _spread(gap_start, gap_end, news)
            anchor = left or right
        else:
            # No room between the neighbours: share the neighbour's own span.
            anchor = left or right
            if anchor is None:
                return None
            index = placed.index(anchor)
            if anchor is left:
                shares = _spread(anchor.start, anchor.end, [anchor.text, *news])
                placed[index] = make(anchor.text, *shares[0], anchor)
                spans = shares[1:]
            else:
                shares = _spread(anchor.start, anchor.end, [*news, anchor.text])
                placed[index] = make(anchor.text, *shares[-1], anchor)
                spans = shares[:-1]
        for k, (s, e) in enumerate(spans):
            placed[j1 + k] = make(news[k], s, e, anchor)
        interpolated += len(news)

    if any(word is None for word in placed):
        return None
    ordered = [w for w in placed if w is not None]
    # Keep strictly increasing, non-overlapping times for the grouping step.
    for k in range(1, len(ordered)):
        prev, cur = ordered[k - 1], ordered[k]
        if cur.start < prev.end:
            ordered[k] = make(cur.text, prev.end, max(cur.end, prev.end + 0.01), cur)
    return _Alignment(ordered, exact, interpolated, dropped, unchanged)


def _is_sentence_final(text: str) -> bool:
    stripped = str(text or "").strip()
    if not stripped:
        return False
    return stripped.endswith((".", "!", "?"))


def _finite_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number
