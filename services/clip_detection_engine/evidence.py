"""Measured media evidence for ranking legacy clip candidates.

Uses only what the Video Intelligence Graph actually measures (scene-cut
candidates, short-time RMS energy, Silero speech intervals) plus the
transcript. Every adjustment is bounded and leaves a plain-language reason;
nothing here is a learned model, and no "engagement" number is invented.

    evidence = MediaEvidence.from_brain(brain, transcript)
    clips = apply_evidence(clips, evidence)
"""

from __future__ import annotations

import math

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, List, Optional, Sequence, Tuple

from .contracts.clip_contracts import ClipCandidate

# A shot change this close inside a clip edge is a flash of another shot.
SHOT_FLASH_SECONDS = 0.6
# Loudness moves the score by at most this much either way, reached at
# ENERGY_FULL_DB from the overall level; reasons appear only for audible differences.
ENERGY_WEIGHT = 0.15
ENERGY_FULL_DB = 6.0
ENERGY_NOTICE_DB = 3.0
# Below this share of speech, a speech clip is mostly dead air.
MIN_SPEECH_SHARE = 0.6
# A lyric line sung at least this often is treated as the chorus/hook.
CHORUS_MIN_REPEATS = 3
CHORUS_BONUS = 0.20

_NORMALISE = re.compile(r"[^a-z0-9 ]+")


def _power_mean_db(values: List[float]) -> float:
    return 10.0 * math.log10(sum(10.0 ** (db / 10.0) for db in values) / len(values))


@dataclass
class MediaEvidence:
    duration: float
    scene_cuts: List[float] = field(default_factory=list)
    energy: List[Tuple[float, float]] = field(default_factory=list)  # (time, dBFS)
    speech: List[Tuple[float, float]] = field(default_factory=list)
    words: List[Tuple[float, float]] = field(default_factory=list)
    lines: List[Tuple[float, float, str]] = field(default_factory=list)
    is_music: bool = False
    _sorted_energy: List[float] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        self.scene_cuts.sort()
        # Speech is compared with the speaker's own delivery, not with
        # music beds or silence elsewhere in the track.
        reference = self.energy
        if not self.is_music and self.speech:
            spoken = [(t, db) for t, db in self.energy if any(s <= t < e for s, e in self.speech)]
            reference = spoken or self.energy
        self._sorted_energy = sorted(db for _, db in reference)

    @classmethod
    def from_brain(cls, brain: Any, transcript: Any) -> "MediaEvidence":
        features = getattr(brain, "features", None)
        structure = getattr(brain, "structure", None)
        cuts = [
            cut.time
            for segment in (getattr(structure, "segments", None) or [])
            for cut in (segment.scene_cuts or [])
        ]
        energy = [
            (p.time, p.energy_db)
            for p in (getattr(features, "prosody", None) or [])
            if p.energy_db is not None
        ]
        speech = [(i.start, i.end) for i in (getattr(features, "speech_intervals", None) or [])]
        segments = list(getattr(transcript, "segments", None) or [])
        detection = getattr(transcript, "speech_detection", None) or {}
        return cls(
            duration=float(getattr(transcript, "duration_seconds", 0.0) or 0.0),
            scene_cuts=cuts,
            energy=energy,
            speech=speech,
            words=sorted((w.start, w.end) for s in segments for w in (s.words or [])),
            lines=[(s.start, s.end, s.text) for s in segments],
            is_music=detection.get("classification") in (
                "vocals_or_speech_over_music", "instrumental_music",
            ),
        )

    # ── signals ───────────────────────────────────────────────────────────

    def energy_offset_db(self, start: float, end: float) -> Optional[float]:
        """Clip loudness minus the video's (speech) loudness, in dB.

        Both sides are power averages, like a loudness meter: averaging dB
        values lets the near-silent frames between words drag a clip down, so
        a clip with more pauses read as "quieter" at the same voice level.
        """
        values = [db for t, db in self.energy if start <= t < end and self._in_reference(t)]
        ref = self._sorted_energy
        if not values or len(ref) < 4:
            return None
        return _power_mean_db(values) - _power_mean_db(ref)

    def _in_reference(self, t: float) -> bool:
        if self.is_music or not self.speech:
            return True
        return any(s <= t < e for s, e in self.speech)

    def speech_share(self, start: float, end: float) -> Optional[float]:
        if not self.speech or end <= start:
            return None
        covered = sum(max(0.0, min(e, end) - max(s, start)) for s, e in self.speech)
        return min(1.0, covered / (end - start))

    def chorus_lines(self) -> dict:
        counts = Counter(_normalise(text) for _, _, text in self.lines)
        return {line: n for line, n in counts.items() if line and n >= CHORUS_MIN_REPEATS}

    def _cut_is_clear_of_words(self, t: float) -> bool:
        return not any(ws < t < we for ws, we in self.words)


def _scope(ev: MediaEvidence) -> str:
    return "video's" if ev.is_music or not ev.speech else "speaker's"


def _normalise(text: str) -> str:
    return " ".join(_NORMALISE.sub(" ", text.lower()).split())


def snap_to_shot_changes(clip: ClipCandidate, ev: MediaEvidence) -> Optional[str]:
    """Trim a sub-second flash of another shot at either edge, never cutting a word."""
    notes = []
    opening = [c for c in ev.scene_cuts if clip.start_time < c <= clip.start_time + SHOT_FLASH_SECONDS]
    if opening and ev._cut_is_clear_of_words(opening[-1]):
        first_word = next((ws for ws, _ in ev.words if ws >= clip.start_time - 0.05), None)
        if first_word is None or opening[-1] <= first_word + 0.05:
            clip.start_time = round(opening[-1], 3)
            notes.append("start moved onto the shot change")
    closing = [c for c in ev.scene_cuts if clip.end_time - SHOT_FLASH_SECONDS <= c < clip.end_time]
    if closing and ev._cut_is_clear_of_words(closing[0]):
        last_word = max((we for _, we in ev.words if we <= clip.end_time + 0.05), default=None)
        if last_word is None or closing[0] >= last_word - 0.05:
            clip.end_time = round(closing[0], 3)
            notes.append("end moved onto the shot change")
    return "; ".join(notes) or None


def assess(clip: ClipCandidate, ev: MediaEvidence, chorus: dict) -> Tuple[float, List[str]]:
    """Return a bounded score factor and the reasons behind it."""
    factor, reasons = 1.0, []

    # Decibels, not percentiles: when a speaker is evenly loud, a percentile
    # turns a 0.5 dB difference into "quieter than 85 %" (seen on real media).
    offset = ev.energy_offset_db(clip.start_time, clip.end_time)
    if offset is not None:
        factor *= 1.0 + ENERGY_WEIGHT * max(-1.0, min(1.0, offset / ENERGY_FULL_DB))
        if offset >= ENERGY_NOTICE_DB:
            reasons.append(f"louder, more energetic delivery (+{offset:.1f} dB above the {_scope(ev)} overall level)")
        elif offset <= -ENERGY_NOTICE_DB:
            reasons.append(f"quieter delivery ({offset:.1f} dB below the {_scope(ev)} overall level)")

    if not ev.is_music:
        share = ev.speech_share(clip.start_time, clip.end_time)
        if share is not None and share < MIN_SPEECH_SHARE:
            factor *= 0.7 + 0.3 * share / MIN_SPEECH_SHARE
            reasons.append(f"{1 - share:.0%} of the clip has no speech")

    if chorus:
        inside = [
            (_normalise(text), chorus[_normalise(text)])
            for s, e, text in ev.lines
            if s >= clip.start_time - 0.5 and e <= clip.end_time + 0.5 and _normalise(text) in chorus
        ]
        if inside:
            line, repeats = max(inside, key=lambda item: item[1])
            factor *= 1.0 + CHORUS_BONUS
            reasons.append(f'contains the hook "{line}" (sung {repeats} times)')

    return factor, reasons


def apply_evidence(clips: Sequence[ClipCandidate], ev: MediaEvidence) -> List[ClipCandidate]:
    """Snap edges to shot changes, rescore with evidence, return sorted by score."""
    chorus = ev.chorus_lines() if ev.is_music else {}
    for clip in clips:
        note = snap_to_shot_changes(clip, ev)
        factor, reasons = assess(clip, ev, chorus)
        clip.engagement_score = max(0.0, min(1.0, clip.engagement_score * factor))
        clip.reasons = list(clip.reasons) + reasons + ([note] if note else [])
    return sorted(clips, key=lambda c: c.engagement_score, reverse=True)


def align_windows_to_shots(
    windows: Sequence[Tuple[float, float]], cuts: Sequence[float], reach: float = 5.0
) -> List[Tuple[float, float]]:
    """Move time-window edges onto the nearest shot change within ``reach`` s."""
    def snap(t: float) -> float:
        near = [c for c in cuts if abs(c - t) <= reach]
        return min(near, key=lambda c: abs(c - t)) if near else t

    aligned = []
    for start, end in windows:
        s, e = (start if start == 0.0 else snap(start)), snap(end)
        if e - s >= 2.0:
            aligned.append((round(s, 3), round(e, 3)))
    return aligned
