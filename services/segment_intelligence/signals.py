"""
services/segment_intelligence/signals.py

Deterministic signal extractors for semantic segment boundary detection.

Each extractor inspects one or more Video Intelligence Graph layers and
returns typed boundary signal data. Extractors are isolated, stateless,
testable, and never raise — missing data produces empty results.

V1 uses word-overlap TF-IDF similarity, speaker tracking, pause detection,
scene cut analysis, and prosody analysis. No external ML models required.

Design:
  - Each extractor returns a list of BoundarySignal named tuples.
  - No extractor depends on another extractor's output.
  - New extractors can be added by creating a new function and
    registering it in the engine's extractor list.
  - Future ML replacement: keep the same return contract and swap
    the implementation inside each extractor function.
"""

from __future__ import annotations

import logging
import math
import re
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from services.video_intelligence_graph.models import (
        FeatureLayer,
        GraphMetadata,
        StructureLayer,
        TranscriptLayer,
        VideoBrain,
    )

logger = logging.getLogger(__name__)


# ── Signal data types ──────────────────────────────────────────────────

class BoundarySignal(NamedTuple):
    """A single boundary signal detected at a specific time."""
    time: float
    signal_type: str
    strength: float
    label: str = ""


# ── TF-IDF similarity utilities ────────────────────────────────────────

_STOP_WORDS: set[str] = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "as", "is", "was", "are", "were", "be",
    "been", "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "could", "should", "may", "might", "shall", "can", "need",
    "this", "that", "these", "those", "it", "its", "they", "them", "their",
    "we", "us", "our", "you", "your", "he", "she", "him", "her", "his",
    "i", "me", "my", "not", "no", "nor", "so", "if", "then", "than",
    "just", "about", "up", "out", "also", "very", "too", "really",
}


def _tokenize(text: str) -> list[str]:
    """Lowercase, strip punctuation, filter short tokens and stop words."""
    tokens = re.findall(r"[a-zA-Z]\w+(?:'\w+)?", text.lower())
    return [t for t in tokens if len(t) > 2 and t not in _STOP_WORDS]


def _term_frequencies(tokens: list[str]) -> dict[str, float]:
    """Normalised term frequency dict from a token list."""
    total = len(tokens)
    if total == 0:
        return {}
    counts: dict[str, float] = {}
    for t in tokens:
        counts[t] = counts.get(t, 0) + 1
    return {t: c / total for t, c in counts.items()}


def _cosine_similarity(a: dict[str, float], b: dict[str, float]) -> float:
    """Cosine similarity between two sparse term-frequency vectors.

    Returns 1.0 when both vectors are empty (identical lack of content).
    Returns 0.0 when only one vector is empty (no overlap with anything).
    """
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    intersection = set(a) & set(b)
    dot = sum(a[w] * b[w] for w in intersection)
    norm_a = math.sqrt(sum(v ** 2 for v in a.values()))
    norm_b = math.sqrt(sum(v ** 2 for v in b.values()))
    if norm_a < 1e-9 or norm_b < 1e-9:
        return 0.0
    return dot / (norm_a * norm_b)


# ── Signal extractors ──────────────────────────────────────────────────

def extract_semantic_shifts(
    transcript: TranscriptLayer | None,
    config: object | None = None,
) -> list[BoundarySignal]:
    """Detect topic shifts via word-overlap cosine similarity between
    adjacent transcript segments.

    A low similarity score between consecutive segments suggests a
    semantic boundary. Uses TF-IDF-like term frequency vectors without
    requiring an external embedding model.

    Returns empty list when transcript is missing or has < 2 segments.
    """
    signals: list[BoundarySignal] = []
    if transcript is None or len(transcript.segments) < 2:
        return signals

    # Build TF vectors for each transcript segment
    tf_vectors: list[dict[str, float]] = []
    for seg in transcript.segments:
        tokens = _tokenize(seg.text)
        tf_vectors.append(_term_frequencies(tokens))

    # Compare adjacent segments
    for i in range(len(tf_vectors) - 1):
        sim = _cosine_similarity(tf_vectors[i], tf_vectors[i + 1])
        shift_strength = 1.0 - sim  # low similarity = high shift
        if shift_strength > 0.2:
            # Use the mid-point between the two segments as the boundary time
            boundary_time = (transcript.segments[i].end + transcript.segments[i + 1].start) / 2
            signals.append(BoundarySignal(
                time=boundary_time,
                signal_type="semantic_shift",
                strength=min(1.0, shift_strength),
                label=f"semantic similarity={sim:.3f}",
            ))

    if signals:
        logger.debug("extract_semantic_shifts: %d boundaries at %s",
                     len(signals), [f"{s.time:.1f}s" for s in signals[:5]])

    return signals


def extract_speaker_changes(
    transcript: TranscriptLayer | None,
) -> list[BoundarySignal]:
    """Detect speaker boundaries by tracking speaker field changes
    between consecutive transcript segments.

    Returns empty list when transcript is missing, has < 2 segments,
    or no segments have speaker attribution.
    """
    signals: list[BoundarySignal] = []
    if transcript is None or len(transcript.segments) < 2:
        return signals

    has_speaker = any(s.speaker is not None for s in transcript.segments)
    if not has_speaker:
        return signals

    for i in range(len(transcript.segments) - 1):
        spk_a = transcript.segments[i].speaker
        spk_b = transcript.segments[i + 1].speaker
        if spk_a is not None and spk_b is not None and spk_a != spk_b:
            boundary_time = (transcript.segments[i].end + transcript.segments[i + 1].start) / 2
            signals.append(BoundarySignal(
                time=boundary_time,
                signal_type="speaker_change",
                strength=0.9,
                label=f"{spk_a} → {spk_b}",
            ))

    return signals


def extract_pause_boundaries(
    features: FeatureLayer | None,
    pause_threshold: float = 2.0,
) -> list[BoundarySignal]:
    """Detect long pauses from audio events that indicate segment breaks.

    The threshold is the minimum contiguous *silence duration* reported by
    the audio extractor, not the gap between transcript segments. The default
    is intentionally 2.0s: shorter natural pauses are common in conversational
    media and should not become segment boundaries. A caller may lower the
    threshold explicitly when its content model requires it, but the default
    is not tuned to manufacture pause events for a particular fixture.

    Longer pauses produce stronger boundary signals.

    Returns empty list when features are missing or no silence events.
    """
    signals: list[BoundarySignal] = []
    if (
        features is None
        or not features.has_usable_analysis
        or not features.audio_events
    ):
        return signals

    for event in features.audio_events:
        if event.event_type != "silence":
            continue
        duration = event.end - event.start
        if duration >= pause_threshold:
            strength = min(1.0, (duration - pause_threshold) / 10.0)
            boundary_time = (event.start + event.end) / 2
            signals.append(BoundarySignal(
                time=boundary_time,
                signal_type="pause",
                strength=strength,
                label=f"pause={duration:.1f}s",
            ))

    return signals


def extract_scene_cuts(
    structure: StructureLayer | None,
) -> list[BoundarySignal]:
    """Extract actual scene-cut boundaries from the StructureLayer.

    Converts ``SceneCut`` points into boundary signals with strength derived
    from cut type (hard cuts are stronger) and confidence. Structure-segment
    starts are *not* scene cuts: they are emitted separately by
    :func:`extract_segment_boundaries`. This prevents the same visual event
    from being counted once as a cut and again as the start of the segment
    created by that cut.

    Returns empty list when structure is missing or no scene cuts.
    """
    signals: list[BoundarySignal] = []
    if structure is None or not structure.segments:
        return signals

    seen_cut_times: set[float] = set()
    for seg in structure.segments:
        for cut in seg.scene_cuts:
            # The same cut can be attached to more than one segment in
            # externally-produced StructureLayers. It is still one event.
            cut_time_key = round(cut.time, 6)
            if cut_time_key in seen_cut_times:
                continue
            seen_cut_times.add(cut_time_key)

            cut_strength = 0.6
            if cut.cut_type == "hard":
                cut_strength = 0.8
            elif cut.cut_type in ("fade", "dissolve"):
                cut_strength = 0.5
            else:
                cut_strength = 0.4
            cut_strength *= cut.confidence
            signals.append(BoundarySignal(
                time=cut.time,
                signal_type="scene_cut",
                strength=cut_strength,
                label=f"cut_type={cut.cut_type}",
            ))

    return signals


def extract_segment_boundaries(
    structure: StructureLayer | None,
) -> list[BoundarySignal]:
    """Extract structure-segment starts that are not already represented.

    A ``SegmentStructure.start`` is a structural boundary, not a visual scene
    cut. The visual extractor creates a segment at every detected cut, so most
    segment starts coincide with a real ``SceneCut``. Those coincident starts
    are skipped here because the cut signal already represents the same event.

    Starts at t=0 are also skipped: the segment engine inserts an implicit
    boundary there. Chapter/section starts are skipped because
    :func:`extract_chapter_markers` already emits a stronger marker for them.

    Returns empty list when structure is missing or no distinct starts remain.
    """
    signals: list[BoundarySignal] = []
    if structure is None or not structure.segments:
        return signals

    cut_times = {
        round(cut.time, 6)
        for seg in structure.segments
        for cut in seg.scene_cuts
    }
    chapter_starts = {
        round(seg.start, 6)
        for seg in structure.segments
        if seg.segment_type in ("chapter", "section")
    }

    for seg in structure.segments:
        if seg.start <= 0.0:
            continue
        start_key = round(seg.start, 6)
        if start_key in cut_times or start_key in chapter_starts:
            continue
        signals.append(BoundarySignal(
            time=seg.start,
            signal_type="segment_boundary",
            strength=0.5 * seg.confidence,
            label=f"segment_start type={seg.segment_type}",
        ))

    return signals


def extract_prosody_changes(
    features: FeatureLayer | None,
) -> list[BoundarySignal]:
    """Detect significant prosodic changes that may indicate segment
    boundaries (e.g., energy spike after a pause, pitch shift).

    Uses pitch and energy differences between consecutive prosody
    points. Large deltas produce stronger boundary signals.

    Returns empty list when features are missing or have < 2 prosody points.
    """
    signals: list[BoundarySignal] = []
    if (
        features is None
        or not features.has_usable_analysis
        or len(features.prosody) < 2
    ):
        return signals

    for i in range(len(features.prosody) - 1):
        p_a = features.prosody[i]
        p_b = features.prosody[i + 1]
        delta = 0.0
        count = 0

        if p_a.pitch_hz is not None and p_b.pitch_hz is not None:
            pitch_delta = abs(p_b.pitch_hz - p_a.pitch_hz) / max(p_a.pitch_hz, 1.0)
            delta += pitch_delta
            count += 1

        if p_a.energy_db is not None and p_b.energy_db is not None:
            energy_delta = abs(p_b.energy_db - p_a.energy_db) / max(abs(p_a.energy_db), 1.0)
            delta += energy_delta
            count += 1

        if count > 0:
            avg_delta = delta / count
            if avg_delta > 0.3:
                strength = min(1.0, avg_delta)
                signals.append(BoundarySignal(
                    time=(p_a.time + p_b.time) / 2,
                    signal_type="prosody_change",
                    strength=strength,
                    label=f"delta={avg_delta:.3f}",
                ))

    return signals


def extract_chapter_markers(
    structure: StructureLayer | None,
) -> list[BoundarySignal]:
    """Extract chapter/structural markers from the StructureLayer.

    Segments with type "chapter" or "section" are treated as strong
    structural boundaries.

    Returns empty list when structure is missing or no chapter markers.
    """
    signals: list[BoundarySignal] = []
    if structure is None or not structure.segments:
        return signals

    for seg in structure.segments:
        if seg.segment_type in ("chapter", "section"):
            signals.append(BoundarySignal(
                time=seg.start,
                signal_type="chapter_marker",
                strength=0.95 * seg.confidence,
                label=f"{seg.segment_type}: {seg.label or ''}",
            ))

    return signals


def extract_all_signals(
    brain: VideoBrain,
    pause_threshold: float = 2.0,
) -> dict[str, list[BoundarySignal]]:
    """Run all signal extractors against the Video Brain.

    Aggregates results from semantic, speaker, pause, scene-cut,
    structure-segment, prosody, and chapter extractors. Missing layers
    produce empty lists. Actual scene cuts and structure-segment starts are
    kept in separate keys so they cannot be double-counted as the same event.

    Returns a dict keyed by signal type name for downstream fusion.
    """
    return {
        "semantic_shift": extract_semantic_shifts(brain.transcript),
        "speaker_change": extract_speaker_changes(brain.transcript),
        "pause": extract_pause_boundaries(brain.features, pause_threshold),
        "scene_cut": extract_scene_cuts(brain.structure),
        "segment_boundary": extract_segment_boundaries(brain.structure),
        "prosody_change": extract_prosody_changes(brain.features),
        "chapter_marker": extract_chapter_markers(brain.structure),
    }
