"""
services/boundary_refinement/signals.py

Temporal signal extraction for Boundary Refinement.

Extracts boundary-relevant signals from all available Video Intelligence
Graph layers. Each signal is a timestamped event with strength and
confidence. Signals are fused by the optimization engine to find
optimal clip boundaries.

Design:
  - Each extractor function is independent — new signal types can be added
    without modifying existing extractors.
  - Extractors never raise — missing layers produce empty signal lists.
  - All signals are returned as SignalContribution objects with source_layer
    metadata for explainability.
  - Evidence fusion happens in the engine, not here.
"""

from __future__ import annotations

import logging
from functools import partial
from typing import TYPE_CHECKING, Optional

from .models import SignalContribution
from .speech import SpeechBoundaryIndex, build_speech_boundary_index

if TYPE_CHECKING:
    from services.video_intelligence_graph.models import VideoBrain

logger = logging.getLogger(__name__)


def extract_all_signals(
    brain: VideoBrain,
    start_search_window: float,
    end_search_window: float,
    config: object,
    speech_index: SpeechBoundaryIndex | None = None,
) -> list[SignalContribution]:
    """Extract all temporal signals within the search window from all layers.

    Each extractor runs independently. Missing layers are silently skipped.
    The returned list is sorted by time for efficient consumption.

    Args:
        brain: The complete VideoBrain with all available layers.
        start_search_window: Earliest time to consider (seconds).
        end_search_window: Latest time to consider (seconds).
        config: RefinementConfig controlling which signals are enabled.

    Returns:
        Sorted list of all SignalContribution objects found.
    """
    signals: list[SignalContribution] = []
    if speech_index is None:
        speech_index = build_speech_boundary_index(brain)

    extractors = [
        (
            partial(_extract_sentence_boundaries, speech_index=speech_index),
            getattr(config, "enable_sentence_boundary_detection", True),
        ),
        (
            partial(_extract_sentence_starts, speech_index=speech_index),
            getattr(config, "enable_sentence_start_detection", True),
        ),
        (
            partial(_extract_word_boundaries, speech_index=speech_index),
            getattr(config, "enable_word_boundary_detection", True),
        ),
        (_extract_scene_cuts, getattr(config, "enable_scene_cut_detection", True)),
        (_extract_speaker_turns, getattr(config, "enable_speaker_turn_detection", True)),
        (_extract_prosody_valleys, getattr(config, "enable_prosody_valley_detection", True)),
        (_extract_silence, getattr(config, "enable_silence_detection", True)),
        (_extract_story_beats, getattr(config, "enable_story_beat_detection", True)),
        (_extract_emotion_shifts, getattr(config, "enable_emotion_shift_detection", True)),
        (_extract_topic_transitions, getattr(config, "enable_topic_transition_detection", True)),
        (_extract_segment_boundaries, getattr(config, "enable_segment_boundary_detection", True)),
    ]

    for extractor, enabled in extractors:
        if not enabled:
            continue
        try:
            extracted = extractor(brain, start_search_window, end_search_window)
            signals.extend(extracted)
        except Exception:
            name = getattr(
                extractor,
                "__name__",
                getattr(getattr(extractor, "func", None), "__name__", "unknown"),
            )
            logger.exception("Signal extractor failed: %s", name)

    signals.sort(key=lambda s: s.time)
    return signals


def _in_window(time: float, start: float, end: float) -> bool:
    """Check if a time falls within the search window (with small padding)."""
    return (time >= start - 0.01) and (time <= end + 0.01)


# ── Sentence boundary extraction ──────────────────────────────────────────

def _extract_sentence_boundaries(
    brain: VideoBrain,
    start_window: float,
    end_window: float,
    *,
    speech_index: SpeechBoundaryIndex | None = None,
) -> list[SignalContribution]:
    """Extract true sentence ends using validated word timing.

    Segment end times are used only as an explicit fallback when the transcript
    has no usable word timestamps. This prevents a segment that ends mid-sentence
    from being treated as a strong sentence boundary.
    """
    signals: list[SignalContribution] = []
    index = speech_index or build_speech_boundary_index(brain)
    for sentence in index.sentences:
        if not _in_window(sentence.end, start_window, end_window):
            continue
        strength = 0.95 if sentence.source == "words" else 0.8
        signals.append(
            SignalContribution(
                signal_type="sentence_boundary",
                time=sentence.end,
                strength=strength,
                confidence=sentence.confidence,
                source_layer="transcript",
                detail=f"Sentence end: '{sentence.text[-60:]}'",
            )
        )
    return signals


def _extract_sentence_starts(
    brain: VideoBrain,
    start_window: float,
    end_window: float,
    *,
    speech_index: SpeechBoundaryIndex | None = None,
) -> list[SignalContribution]:
    """Extract sentence starts as natural places to begin a clip."""
    signals: list[SignalContribution] = []
    index = speech_index or build_speech_boundary_index(brain)
    for sentence in index.sentences:
        if not _in_window(sentence.start, start_window, end_window):
            continue
        signals.append(
            SignalContribution(
                signal_type="sentence_start",
                time=sentence.start,
                strength=0.9 if sentence.source == "words" else 0.7,
                confidence=sentence.confidence,
                source_layer="transcript",
                detail=f"Sentence start: '{sentence.text[:60]}'",
            )
        )
    return signals


def _extract_word_boundaries(
    brain: VideoBrain,
    start_window: float,
    end_window: float,
    *,
    speech_index: SpeechBoundaryIndex | None = None,
) -> list[SignalContribution]:
    """Extract low-strength word edges.

    The engine applies a proximity limit to these signals so they can snap a
    boundary off a clipped word without pulling it arbitrarily far away.
    """
    signals: list[SignalContribution] = []
    index = speech_index or build_speech_boundary_index(brain)
    for word in index.words:
        for edge, label in ((word.start, "start"), (word.end, "end")):
            if not _in_window(edge, start_window, end_window):
                continue
            signals.append(
                SignalContribution(
                    signal_type="word_boundary",
                    time=edge,
                    strength=0.35,
                    confidence=word.confidence,
                    source_layer="transcript",
                    detail=f"Word {label}: '{word.text}'",
                )
            )
    return signals


# ── Scene cut extraction ──────────────────────────────────────────────────

def _extract_scene_cuts(
    brain: VideoBrain,
    start_window: float,
    end_window: float,
) -> list[SignalContribution]:
    """Extract scene cuts from the structure layer.

    Scene cuts are strong signals for clip boundaries — they represent
    intentional editing decisions by the content creator.
    """
    signals: list[SignalContribution] = []
    structure = getattr(brain, "structure", None)
    if structure is None:
        return signals

    segments = getattr(structure, "segments", [])
    for seg in segments:
        scene_cuts = getattr(seg, "scene_cuts", [])
        for cut in scene_cuts:
            cut_time = getattr(cut, "time", None)
            if cut_time is not None and _in_window(cut_time, start_window, end_window):
                cut_type = getattr(cut, "cut_type", "hard")
                confidence = getattr(cut, "confidence", 0.5)
                # Hard cuts are stronger signals than fades/dissolves
                strength = 0.9 if cut_type == "hard" else 0.6
                signals.append(SignalContribution(
                    signal_type="scene_cut",
                    time=cut_time,
                    strength=strength,
                    confidence=confidence,
                    source_layer="structure",
                    detail=f"Scene cut: {cut_type}",
                ))

    return signals


# ── Speaker turn extraction ───────────────────────────────────────────────

def _extract_speaker_turns(
    brain: VideoBrain,
    start_window: float,
    end_window: float,
) -> list[SignalContribution]:
    """Extract speaker turn boundaries.

    Speaker transitions are natural clip boundaries — they represent
    changes in who is speaking.
    """
    signals: list[SignalContribution] = []
    speaker_layer = getattr(brain, "speakers", None)
    if speaker_layer is None:
        return signals

    all_turns = getattr(speaker_layer, "all_turns", [])
    for turn in all_turns:
        turn_start = getattr(turn, "start", None)
        turn_end = getattr(turn, "end", None)
        turn_id = getattr(turn, "turn_id", "")

        if turn_end is not None and _in_window(turn_end, start_window, end_window):
            confidence = getattr(turn, "identification_confidence", 0.5)
            strength = 0.7
            signals.append(SignalContribution(
                signal_type="speaker_turn",
                time=turn_end,
                strength=strength,
                confidence=confidence,
                source_layer="speaker",
                detail=f"Speaker turn end: {turn_id}",
            ))

        if turn_start is not None and _in_window(turn_start, start_window, end_window):
            confidence = getattr(turn, "identification_confidence", 0.5)
            strength = 0.6  # Slightly lower for turn starts
            signals.append(SignalContribution(
                signal_type="speaker_turn",
                time=turn_start,
                strength=strength,
                confidence=confidence,
                source_layer="speaker",
                detail=f"Speaker turn start: {turn_id}",
            ))

    return signals


# ── Prosody valley extraction ─────────────────────────────────────────────

def _extract_prosody_valleys(
    brain: VideoBrain,
    start_window: float,
    end_window: float,
) -> list[SignalContribution]:
    """Extract prosody valleys (energy minima) from the features layer.

    Prosody valleys often correspond to natural pause points — good
    candidates for clip boundaries.
    """
    signals: list[SignalContribution] = []
    features = getattr(brain, "features", None)
    if features is None or not getattr(features, "has_usable_analysis", False):
        return signals

    prosody = getattr(features, "prosody", [])
    if len(prosody) < 3:
        return signals

    # Find local minima in energy
    for i in range(1, len(prosody) - 1):
        prev_energy = getattr(prosody[i - 1], "energy_db", None)
        curr_energy = getattr(prosody[i], "energy_db", None)
        next_energy = getattr(prosody[i + 1], "energy_db", None)
        curr_time = getattr(prosody[i], "time", None)

        if None in (prev_energy, curr_energy, next_energy, curr_time):
            continue

        if curr_energy < prev_energy and curr_energy < next_energy:
            if _in_window(curr_time, start_window, end_window):
                # Deeper valley = stronger signal
                depth = min(abs(curr_energy - prev_energy), abs(curr_energy - next_energy))
                strength = min(0.4 + depth / 20.0, 0.8)
                signals.append(SignalContribution(
                    signal_type="prosody_valley",
                    time=curr_time,
                    strength=strength,
                    confidence=0.5,
                    source_layer="features",
                    detail=f"Prosody valley: energy={curr_energy:.1f}dB",
                ))

    return signals


# ── Silence extraction ────────────────────────────────────────────────────

def _extract_silence(
    brain: VideoBrain,
    start_window: float,
    end_window: float,
) -> list[SignalContribution]:
    """Extract silence periods from audio events.

    Silence periods are strong signals for clip boundaries — they represent
    natural pause points in the audio.
    """
    signals: list[SignalContribution] = []
    features = getattr(brain, "features", None)
    if features is None or not getattr(features, "has_usable_analysis", False):
        return signals

    audio_events = getattr(features, "audio_events", [])
    for event in audio_events:
        event_type = getattr(event, "event_type", "")
        if event_type != "silence":
            continue

        event_start = getattr(event, "start", None)
        event_end = getattr(event, "end", None)
        confidence = getattr(event, "confidence", 0.5)

        # Use silence start and end as boundary signals
        for time_val, boundary_type in [(event_start, "start"), (event_end, "end")]:
            if time_val is not None and _in_window(time_val, start_window, end_window):
                strength = 0.6 if boundary_type == "start" else 0.7
                signals.append(SignalContribution(
                    signal_type="silence",
                    time=time_val,
                    strength=strength,
                    confidence=confidence,
                    source_layer="features",
                    detail=f"Silence {boundary_type}: {event_start:.1f}s-{event_end:.1f}s",
                ))

    return signals


# ── Story beat extraction ─────────────────────────────────────────────────

def _extract_story_beats(
    brain: VideoBrain,
    start_window: float,
    end_window: float,
) -> list[SignalContribution]:
    """Extract story beat boundaries from the story intelligence layer.

    Story beat transitions are strong signals — they represent narrative
    phase changes. Beat ends are natural clip boundaries because they
    mark the completion of a narrative unit.
    """
    signals: list[SignalContribution] = []
    story = getattr(brain, "story", None)
    if story is None:
        return signals

    beats = getattr(story, "beats", [])
    for beat in beats:
        beat_end = getattr(beat, "end", None)
        beat_importance = getattr(beat, "importance", 0.0)
        narrative_phase = getattr(beat, "narrative_phase", None)
        beat_confidence = getattr(beat, "confidence", 0.5)

        if beat_end is not None and _in_window(beat_end, start_window, end_window):
            # More important beats = stronger boundary signal at their end
            strength = min(0.5 + beat_importance * 0.4, 0.9)
            phase_str = narrative_phase.value if narrative_phase else "unknown"
            signals.append(SignalContribution(
                signal_type="story_beat",
                time=beat_end,
                strength=strength,
                confidence=beat_confidence,
                source_layer="story",
                detail=f"Story beat end: phase={phase_str}, importance={beat_importance:.2f}",
            ))

    return signals


# ── Emotion shift extraction ──────────────────────────────────────────────

def _extract_emotion_shifts(
    brain: VideoBrain,
    start_window: float,
    end_window: float,
) -> list[SignalContribution]:
    """Extract emotion shift points from the emotion intelligence layer.

    Transitions between emotional states (energy state changes) are
    natural boundary candidates — they represent shifts in the video's
    emotional energy.
    """
    signals: list[SignalContribution] = []
    emotion = getattr(brain, "emotions", None)
    if emotion is None:
        return signals

    segments = getattr(emotion, "segments", [])
    prev_state = None
    for seg in segments:
        seg_end = getattr(seg, "end", None)
        state = getattr(seg, "dominant_energy_state", None)

        if seg_end is not None and _in_window(seg_end, start_window, end_window):
            intensity = getattr(seg, "emotional_intensity", 0.0)
            # End of an emotion segment is a boundary signal
            strength = min(0.3 + intensity * 0.4, 0.8)
            state_str = state.value if state else "unknown"
            signals.append(SignalContribution(
                signal_type="emotion_shift",
                time=seg_end,
                strength=strength,
                confidence=getattr(seg, "confidence", 0.5),
                source_layer="emotion",
                detail=f"Emotion segment end: state={state_str}, intensity={intensity:.2f}",
            ))

        prev_state = state

    return signals


# ── Topic transition extraction ───────────────────────────────────────────

def _extract_topic_transitions(
    brain: VideoBrain,
    start_window: float,
    end_window: float,
) -> list[SignalContribution]:
    """Extract topic transition points from the topic intelligence layer.

    Topic transitions are strong clip boundary signals — they represent
    changes in the subject matter.
    """
    signals: list[SignalContribution] = []
    topic_layer = getattr(brain, "topics", None)
    if topic_layer is None:
        return signals

    topics = getattr(topic_layer, "topics", [])
    for topic in topics:
        time_range = getattr(topic, "time_range", None)
        if time_range is None:
            continue

        topic_end = getattr(time_range, "end", None)
        if topic_end is not None and _in_window(topic_end, start_window, end_window):
            label = getattr(topic, "label", "")
            confidence = getattr(topic, "confidence", 0.5)
            strength = 0.7
            signals.append(SignalContribution(
                signal_type="topic_transition",
                time=topic_end,
                strength=strength,
                confidence=confidence,
                source_layer="topic",
                detail=f"Topic end: '{label}'" if label else "Topic boundary",
            ))

    return signals


# ── Segment boundary extraction ───────────────────────────────────────────

def _extract_segment_boundaries(
    brain: VideoBrain,
    start_window: float,
    end_window: float,
) -> list[SignalContribution]:
    """Extract semantic segment boundaries from the segment intelligence layer.

    Segment boundaries combine multiple signal types (visual, audio, textual)
    into unified boundary strength scores.
    """
    signals: list[SignalContribution] = []
    segment_layer = getattr(brain, "segments", None)
    if segment_layer is None:
        return signals

    boundaries = getattr(segment_layer, "boundaries", [])
    for boundary in boundaries:
        boundary_time = getattr(boundary, "time", None)
        if boundary_time is not None and _in_window(boundary_time, start_window, end_window):
            strength = getattr(boundary, "strength", 0.5)
            boundary_types = getattr(boundary, "boundary_types", [])
            types_str = ", ".join(bt.value if hasattr(bt, "value") else str(bt) for bt in boundary_types)
            signals.append(SignalContribution(
                signal_type="boundary",
                time=boundary_time,
                strength=strength,
                confidence=strength,  # Segment boundary strength doubles as confidence
                source_layer="segment",
                detail=f"Semantic boundary: types=[{types_str}], strength={strength:.2f}",
            ))

    return signals
