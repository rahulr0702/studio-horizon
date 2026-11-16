"""
services/story_intelligence/engine.py

Story Intelligence Engine — Studio Horizon's FIRST reasoning layer.

Combines every previous intelligence layer into a coherent narrative
understanding. Answers ONE question: "Why is this moment important
in the overall story?"

Pipeline:
   1. Collect semantic segments from SegmentLayer
   2. Extract signals from every available layer
      (TopicLayer, EmotionLayer, SpeakerLayer, SceneLayer, FeatureLayer)
   3. For each segment, compute narrative importance from signal fusion
   4. For each segment, detect narrative phase from signal patterns
   5. Build StoryBeats (V1: one beat per segment)
   6. Detect narrative transitions between consecutive beats
   7. Group beats into StoryArcs via emotional landscape analysis
   8. Build StoryProfile aggregates
   9. Return StoryLayer

Reasoning patterns (signal combination examples):
   - Topic change + Emotion increase → Potential story beat
   - Topic continuity + Increasing emotional intensity → Narrative build-up
   - Speaker reaction + Scene transition + Emotion spike → Possible reveal

V1 is fully deterministic — no ML models required.
Future ML replacement: swap the reasoning pipeline while keeping
the StoryLayer output contract unchanged.
"""

from __future__ import annotations

import logging
import statistics
import time as time_module
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from services.video_intelligence_graph.models import VideoBrain

from services.video_intelligence_graph.models import TimeRange

from .models import (
    NarrativeTransition,
    NarrativeTransitionType,
    StoryArc,
    StoryBeat,
    StoryConfig,
    StoryLayer,
    StoryPhase,
    StoryProfile,
)

logger = logging.getLogger(__name__)

# ── Default signal weights (used when no ContentProcessingProfile) ─────

DEFAULT_SIGNAL_WEIGHTS: dict[str, float] = {
    "prosody": 0.15,
    "audio_event": 0.15,
    "speaker": 0.10,
    "scene": 0.10,
    "emotion": 0.25,
    "topic_change": 0.15,
    "narrative_position": 0.10,
}

# ── Phase detection thresholds ─────────────────────────────────────────

HOOK_END_RATIO: float = 0.05
INTRODUCTION_END_RATIO: float = 0.15
CLIMAX_START_RATIO: float = 0.55
CLIMAX_END_RATIO: float = 0.75
RESOLUTION_START_RATIO: float = 0.80
CONCLUSION_START_RATIO: float = 0.92

IMPORTANCE_HIGH: float = 0.65
IMPORTANCE_MEDIUM: float = 0.40
IMPORTANCE_LOW: float = 0.20

EMOTION_HIGH: float = 0.60
EMOTION_MEDIUM: float = 0.35
EMOTION_LOW: float = 0.20

# ── Content type → narrative style profile ─────────────────────────────

NARRATIVE_STYLE_PROFILES: dict[str, dict[str, float]] = {
    "tutorial": {"hook_intensity": 0.10, "climax_intensity": 0.40, "has_climax": 0.3},
    "lecture": {"hook_intensity": 0.05, "climax_intensity": 0.30, "has_climax": 0.2},
    "coding": {"hook_intensity": 0.08, "climax_intensity": 0.35, "has_climax": 0.3},
    "interview": {"hook_intensity": 0.15, "climax_intensity": 0.55, "has_climax": 0.6},
    "podcast": {"hook_intensity": 0.20, "climax_intensity": 0.50, "has_climax": 0.5},
    "vlog": {"hook_intensity": 0.25, "climax_intensity": 0.60, "has_climax": 0.7},
    "entertainment": {"hook_intensity": 0.30, "climax_intensity": 0.70, "has_climax": 0.8},
    "gaming": {"hook_intensity": 0.20, "climax_intensity": 0.65, "has_climax": 0.7},
    "sports": {"hook_intensity": 0.15, "climax_intensity": 0.70, "has_climax": 0.8},
    "reaction": {"hook_intensity": 0.25, "climax_intensity": 0.65, "has_climax": 0.7},
    "commentary": {"hook_intensity": 0.20, "climax_intensity": 0.60, "has_climax": 0.6},
    "news": {"hook_intensity": 0.25, "climax_intensity": 0.50, "has_climax": 0.5},
    "documentary": {"hook_intensity": 0.20, "climax_intensity": 0.55, "has_climax": 0.6},
    "movie_breakdown": {"hook_intensity": 0.30, "climax_intensity": 0.70, "has_climax": 0.8},
    "music": {"hook_intensity": 0.30, "climax_intensity": 0.75, "has_climax": 0.9},
    "presentation": {"hook_intensity": 0.10, "climax_intensity": 0.40, "has_climax": 0.4},
    "educational": {"hook_intensity": 0.08, "climax_intensity": 0.35, "has_climax": 0.3},
    "explainer": {"hook_intensity": 0.12, "climax_intensity": 0.40, "has_climax": 0.4},
    "livestream": {"hook_intensity": 0.15, "climax_intensity": 0.50, "has_climax": 0.5},
    "unknown": {"hook_intensity": 0.15, "climax_intensity": 0.50, "has_climax": 0.5},
}


# ── Internal helpers ──────────────────────────────────────────────────

def _get_segment_times(seg: object) -> tuple[float, float]:
    tr = getattr(seg, "time_range", None)
    if tr is not None:
        return tr.start, tr.end
    start = getattr(seg, "start", 0.0)
    end = getattr(seg, "end", 0.0)
    return start, end


def _get_segment_id(seg: object) -> str:
    return getattr(seg, "segment_id", "")


def _get_emotion_for_segment(
    emotion_layer: object,
    segment_id: str,
    start: float,
    end: float,
) -> tuple[float, str, list[str], float]:
    """Get emotional intensity, dominant state, and evidence for a segment.

    Returns (intensity, dominant_state, event_types, confidence).
    """
    if emotion_layer is None:
        return 0.0, "unknown", [], 0.0

    segments = getattr(emotion_layer, "segments", [])
    for es in segments:
        es_seg_id = getattr(es, "segment_id", "")
        es_start = getattr(es, "start", -1)
        es_end = getattr(es, "end", -1)
        if es_seg_id == segment_id or (es_start < end and es_end > start):
            intensity = getattr(es, "emotional_intensity", 0.0)
            state = getattr(es, "dominant_energy_state", "unknown")
            conf = getattr(es, "confidence", 0.0)
            evidence = getattr(es, "supporting_evidence", {})
            event_types = evidence.get("event_types", []) if isinstance(evidence, dict) else []
            return intensity, state.value if hasattr(state, "value") else str(state), event_types, conf

    return 0.0, "unknown", [], 0.0


def _get_topic_for_segment(
    topic_layer: object,
    segment_id: str,
    start: float,
    end: float,
) -> tuple[Optional[str], list[str], float]:
    """Get topic info for a segment.

    Returns (topic_id, keywords, confidence).
    """
    if topic_layer is None:
        return None, [], 0.0

    topics = getattr(topic_layer, "topics", [])
    for tp in topics:
        seg_ids = getattr(tp, "segment_ids", [])
        if segment_id in seg_ids:
            tid = getattr(tp, "topic_id", None)
            kw = getattr(tp, "keywords", [])
            conf = getattr(tp, "confidence", 0.0)
            return tid, kw, conf
        tp_start = getattr(getattr(tp, "time_range", None), "start", -1)
        tp_end = getattr(getattr(tp, "time_range", None), "end", -1)
        if tp_start < end and tp_end > start:
            tid = getattr(tp, "topic_id", None)
            kw = getattr(tp, "keywords", [])
            conf = getattr(tp, "confidence", 0.0)
            return tid, kw, conf

    return None, [], 0.0


def _get_speaker_ids_for_segment(
    speaker_layer: object,
    start: float,
    end: float,
) -> list[str]:
    if speaker_layer is None:
        return []
    ids: list[str] = []
    for sp in getattr(speaker_layer, "speakers", []):
        sid = getattr(sp, "speaker_id", None)
        if not sid:
            continue
        for turn in getattr(sp, "turns", []):
            t_start = getattr(turn, "start", 0)
            t_end = getattr(turn, "end", 0)
            if t_start < end and t_end > start:
                if sid not in ids:
                    ids.append(sid)
    return ids


def _get_scene_ids_for_segment(
    scene_layer: object,
    start: float,
    end: float,
) -> list[str]:
    if scene_layer is None:
        return []
    ids: list[str] = []
    for sc in getattr(scene_layer, "scenes", []):
        sc_start = getattr(sc, "start", -1)
        sc_end = getattr(sc, "end", -1)
        if sc_start < end and sc_end > start:
            sid = getattr(sc, "scene_id", None)
            if sid and sid not in ids:
                ids.append(sid)
    return ids


def _get_prosody_for_segment(
    prosody_points: list,
    start: float,
    end: float,
) -> tuple[int, float, float]:
    """Get prosody statistics for a segment.

    Returns (point_count, variance_score, energy_score).
    """
    in_segment = [
        p for p in prosody_points
        if start <= getattr(p, "time", -1) <= end
    ]
    if len(in_segment) < 2:
        return len(in_segment), 0.0, 0.0

    pitch_vals = [p.pitch_hz for p in in_segment if p.pitch_hz is not None]
    energy_vals = [p.energy_db for p in in_segment if p.energy_db is not None]

    var_score = 0.0
    if len(pitch_vals) >= 2:
        try:
            pitch_var = statistics.pvariance(pitch_vals)
            var_score = min(pitch_var / 5000.0, 1.0)
        except statistics.StatisticsError:
            pass

    energy_score = 0.0
    if energy_vals:
        avg_energy = sum(energy_vals) / len(energy_vals)
        energy_score = max(0.0, min((avg_energy + 40.0) / 40.0, 1.0))

    return len(in_segment), var_score, energy_score


def _get_audio_events_for_segment(
    audio_events: list,
    start: float,
    end: float,
) -> tuple[list[str], float]:
    """Get audio events for a segment.

    Returns (event_types, contribution_strength).
    """
    in_range = [
        e for e in audio_events
        if start <= getattr(e, "start", -1) <= end
        or start <= getattr(e, "end", -1) <= end
    ]
    if not in_range:
        return [], 0.0

    types: list[str] = []
    strength = 0.0
    for event in in_range:
        etype = getattr(event, "event_type", "")
        conf = getattr(event, "confidence", 0.5)
        types.append(etype)
        if etype == "laughter":
            strength += 0.15 * conf
        elif etype == "applause":
            strength += 0.20 * conf
        elif etype == "music":
            strength += 0.10 * conf

    return sorted(set(types)), min(strength, 0.3)


def _collect_segments(brain: VideoBrain) -> list:
    seg_layer = getattr(brain, "segments", None)
    if seg_layer is not None:
        segs = getattr(seg_layer, "segments", [])
        if segs:
            return segs
    return []


# ── Narrative importance computation ──────────────────────────────────

def _compute_importance(
    emotion_intensity: float,
    topic_change: float,
    prosody_var: float,
    prosody_energy: float,
    audio_strength: float,
    speaker_count: int,
    scene_change: float,
    position_ratio: float,
    is_peak: bool,
    config: StoryConfig,
) -> float:
    """Compute narrative importance from fused signals.

    Returns importance in [0.0, 1.0].
    """
    emotion_signal = emotion_intensity * config.importance_emotion_weight
    topic_signal = topic_change * config.importance_topic_change_weight
    prosody_combined = (prosody_var * 0.6 + prosody_energy * 0.4) * config.importance_prosody_weight
    audio_signal = audio_strength * config.importance_audio_event_weight
    speaker_signal = min(speaker_count / 4.0, 1.0) * config.importance_speaker_weight
    scene_signal = scene_change * config.importance_scene_weight

    # Position modulation: peak zone (30-70%) gets slight boost
    if 0.25 <= position_ratio <= 0.75:
        pos_mod = 1.0 + 0.2 * (1.0 - abs(position_ratio - 0.50) * 2.0)
    else:
        pos_mod = 0.9 - 0.3 * min(position_ratio, 1.0 - position_ratio) * 5.0 if position_ratio < 0.10 or position_ratio > 0.90 else 0.95
    position_signal = pos_mod * config.importance_position_weight

    base = emotion_signal + topic_signal + prosody_combined + audio_signal + speaker_signal + scene_signal + position_signal

    # Peak boost
    if is_peak:
        base += 0.15

    return max(0.0, min(base, 1.0))


def _compute_topic_change(
    current_topic_id: Optional[str],
    prev_topic_id: Optional[str],
) -> float:
    """Compute topic change weight between consecutive segments.

    Returns 1.0 if topics are different, 0.0 if same or missing.
    """
    if current_topic_id is None or prev_topic_id is None:
        return 0.0
    return 1.0 if current_topic_id != prev_topic_id else 0.0


def _compute_scene_change(
    current_scene_ids: list[str],
    prev_scene_ids: list[str],
) -> float:
    """Compute scene change weight between consecutive segments.

    Returns 1.0 if scenes are different, 0.5 if partial overlap, 0.0 if same.
    """
    if not current_scene_ids or not prev_scene_ids:
        return 0.0
    if current_scene_ids == prev_scene_ids:
        return 0.0
    overlap = set(current_scene_ids) & set(prev_scene_ids)
    if overlap:
        return 0.5
    return 1.0


# ── Narrative phase detection ─────────────────────────────────────────

def _detect_phase(
    beat_index: int,
    total_beats: int,
    importance: float,
    emotion_intensity: float,
    topic_change: float,
    scene_change: float,
    speaker_count: int,
    audio_event_types: list[str],
    is_peak: bool,
    prev_phase: Optional[StoryPhase],
    prev_importance: float,
    content_type_str: str,
) -> StoryPhase:
    """Detect the narrative phase for a story beat from signal context.

    Uses a rule-based classifier with signal-driven overrides and
    positional fallbacks. Phases are detected bottom-up:
      1. Override patterns (climax, revelation, hook)
      2. Signal-driven patterns (build-up, conflict, reaction, resolution)
      3. Positional defaults (context, introduction, conclusion)
    """
    ratio = beat_index / max(total_beats - 1, 1) if total_beats > 1 else 0.0

    # ── Override patterns ─────────────────────────────────────────

    # Climax: global importance peak with high emotion
    if is_peak and importance >= IMPORTANCE_HIGH and emotion_intensity >= EMOTION_HIGH:
        return StoryPhase.CLIMAX

    # Hook: first segment with sufficient importance
    if beat_index == 0 and importance >= IMPORTANCE_MEDIUM:
        return StoryPhase.HOOK

    # Revelation: topic change + emotion spike + scene change
    if topic_change >= 0.5 and emotion_intensity >= EMOTION_MEDIUM and scene_change >= 0.5:
        return StoryPhase.REVELATION

    # Reaction: laughter/applause event (high-certainty override)
    if any(et in audio_event_types for et in ["laughter", "applause"]):
        return StoryPhase.REACTION

    # Discovery: scene change + emotion increase (no topic change)
    if scene_change >= 0.5 and emotion_intensity >= EMOTION_MEDIUM and topic_change < 0.5:
        return StoryPhase.DISCOVERY

    # ── Signal-driven patterns ────────────────────────────────────

    # Build-up: increasing importance and emotion, topic continuity
    if prev_phase and importance > prev_importance and emotion_intensity >= EMOTION_MEDIUM and topic_change < 0.5:
        return StoryPhase.BUILD_UP

    # Escalation: increasing importance with multiple speakers
    if speaker_count >= 2 and importance >= IMPORTANCE_MEDIUM and importance > prev_importance:
        return StoryPhase.ESCALATION

    # Conflict: many speakers, high emotion, topic stability
    if speaker_count >= 2 and emotion_intensity >= EMOTION_MEDIUM and topic_change < 0.5:
        return StoryPhase.CONFLICT

    # Demonstration: steady emotion, topic continuity
    if emotion_intensity >= IMPORTANCE_LOW and topic_change < 0.5 and speaker_count <= 2:
        return StoryPhase.DEMONSTRATION

    # Problem: moderate importance with topic change (new issue introduced)
    if topic_change >= 0.5 and importance >= IMPORTANCE_MEDIUM:
        return StoryPhase.PROBLEM

    # ── Positional fallbacks ───────────────────────────────────────

    # Call to action: final few segments
    if ratio >= 0.95 and importance >= IMPORTANCE_MEDIUM:
        return StoryPhase.CALL_TO_ACTION

    # Conclusion: very final position (checked before resolution)
    if ratio >= CONCLUSION_START_RATIO:
        return StoryPhase.CONCLUSION

    # Resolution: post-climax, decreasing importance
    if ratio >= RESOLUTION_START_RATIO and importance <= IMPORTANCE_MEDIUM:
        return StoryPhase.RESOLUTION

    # Introduction: early position
    if ratio <= INTRODUCTION_END_RATIO:
        return StoryPhase.INTRODUCTION

    # Context: mid-video default when nothing else matches
    return StoryPhase.CONTEXT


# ── Transition detection ─────────────────────────────────────────────

def _detect_transitions(
    beats: list[StoryBeat],
) -> list[NarrativeTransition]:
    """Detect narrative transitions between consecutive story beats.

    Each transition is determined by the combined signal difference
    between consecutive beats.
    """
    transitions: list[NarrativeTransition] = []

    for i in range(1, len(beats)):
        prev = beats[i - 1]
        curr = beats[i]

        trans_types: list[NarrativeTransitionType] = []
        strength = 0.0
        signals: dict[str, float] = {}
        evidence: dict[str, Any] = {}

        # Topic shift?
        prev_topic_ids = set(prev.topic_ids)
        curr_topic_ids = set(curr.topic_ids)
        if prev_topic_ids and curr_topic_ids and prev_topic_ids != curr_topic_ids:
            trans_types.append(NarrativeTransitionType.TOPIC_SHIFT)
            strength += 0.25

        # Emotion escalation?
        prev_emotion = prev.signals.get("emotion_intensity", 0.0)
        curr_emotion = curr.signals.get("emotion_intensity", 0.0)
        emotion_delta = curr_emotion - prev_emotion
        if emotion_delta > 0.15:
            trans_types.append(NarrativeTransitionType.EMOTION_ESCALATION)
            strength += min(emotion_delta * 1.5, 0.30)
        elif emotion_delta < -0.15:
            trans_types.append(NarrativeTransitionType.EMOTION_DECELERATION)
            strength += min(abs(emotion_delta) * 1.0, 0.20)

        # Scene shift?
        prev_scene_ids = set(prev.scene_ids)
        curr_scene_ids = set(curr.scene_ids)
        if prev_scene_ids and curr_scene_ids and prev_scene_ids != curr_scene_ids:
            trans_types.append(NarrativeTransitionType.SCENE_SHIFT)
            strength += 0.20

        # Speaker transition?
        prev_speakers = set(prev.speaker_ids)
        curr_speakers = set(curr.speaker_ids)
        if prev_speakers and curr_speakers and prev_speakers != curr_speakers:
            if prev_speakers.isdisjoint(curr_speakers):
                trans_types.append(NarrativeTransitionType.SPEAKER_TRANSITION)
                strength += 0.15

        # Revelation pattern: topic + emotion + scene all change
        if (NarrativeTransitionType.TOPIC_SHIFT in trans_types
                and NarrativeTransitionType.EMOTION_ESCALATION in trans_types
                and NarrativeTransitionType.SCENE_SHIFT in trans_types):
            trans_types.append(NarrativeTransitionType.REVELATION)
            strength += 0.20

        # Continuation if no significant changes
        if not trans_types:
            trans_types.append(NarrativeTransitionType.CONTINUATION)
            strength = 0.05
        elif strength < 0.10:
            trans_types.append(NarrativeTransitionType.CONTINUATION)
            strength += 0.05

        # Pause: low emotion, low importance on both sides
        if (prev.importance < 0.20 and curr.importance < 0.20
                and prev_emotion < 0.20 and curr_emotion < 0.20):
            trans_types.append(NarrativeTransitionType.PAUSE)
            strength = max(strength, 0.10)

        signals = {
            "emotion_delta": round(emotion_delta, 4),
            "importance_delta": round(curr.importance - prev.importance, 4),
            "prev_importance": round(prev.importance, 4),
            "curr_importance": round(curr.importance, 4),
            "prev_emotion": round(prev_emotion, 4),
            "curr_emotion": round(curr_emotion, 4),
        }
        evidence = {
            "prev_phase": prev.narrative_phase.value,
            "curr_phase": curr.narrative_phase.value,
        }

        transitions.append(NarrativeTransition(
            from_beat_index=prev.beat_index,
            to_beat_index=curr.beat_index,
            transition_types=trans_types,
            transition_strength=round(min(strength, 1.0), 4),
            signals=signals,
            evidence=evidence,
        ))

    return transitions


# ── Arc detection ─────────────────────────────────────────────────────

def _detect_arcs(
    beats: list[StoryBeat],
    config: StoryConfig,
) -> list[StoryArc]:
    """Detect narrative arcs from emotional energy landscape.

    Arc boundaries are detected where emotional intensity resets
    to near-baseline after a peak. Returns at least one arc.
    """
    if not beats:
        return []

    # Extract emotional intensities
    intensities = [b.signals.get("emotion_intensity", 0.0) for b in beats]
    if not any(intensities):
        return [StoryArc(
            arc_index=0,
            label="Main",
            start_beat_index=0,
            end_beat_index=len(beats) - 1,
            peak_beat_index=max(range(len(beats)), key=lambda i: beats[i].importance),
            beat_count=len(beats),
            importance=round(sum(b.importance for b in beats) / len(beats), 4),
        )]

    # Find arc boundaries: local minima where intensity drops close to baseline
    baseline = min(intensities)
    reset_threshold = baseline + config.arc_emotion_reset_threshold

    arc_boundaries: list[int] = [0]  # start index
    for i in range(1, len(beats) - 1):
        if intensities[i] <= reset_threshold and intensities[i] <= intensities[i - 1] <= intensities[i + 1]:
            if i - arc_boundaries[-1] >= 2:  # minimum arc length
                arc_boundaries.append(i)
    if arc_boundaries[-1] != len(beats) - 1:
        arc_boundaries.append(len(beats) - 1)

    if len(arc_boundaries) == 1:
        # Single arc covering everything (one beat or no resets found)
        arc_boundaries.append(len(beats) - 1)

    arc_labels = ["Setup", "Confrontation", "Resolution"]
    arcs: list[StoryArc] = []
    for j in range(len(arc_boundaries) - 1):
        start_idx = arc_boundaries[j]
        end_idx = arc_boundaries[j + 1]
        if end_idx < start_idx:
            continue
        arc_beats = beats[start_idx:end_idx + 1]
        peak_idx = max(range(len(arc_beats)), key=lambda i: arc_beats[i].importance)
        arc_importance = round(sum(b.importance for b in arc_beats) / len(arc_beats), 4)

        # Determine dominant phase
        phase_counts: dict[str, int] = {}
        for b in arc_beats:
            p = b.narrative_phase.value
            phase_counts[p] = phase_counts.get(p, 0) + 1
        dominant = max(phase_counts, key=phase_counts.get) if phase_counts else "unknown"

        # Intensity trend
        if len(arc_beats) >= 3:
            first_half = [b.signals.get("emotion_intensity", 0.0) for b in arc_beats[:len(arc_beats)//2]]
            second_half = [b.signals.get("emotion_intensity", 0.0) for b in arc_beats[len(arc_beats)//2:]]
            avg_first = sum(first_half) / len(first_half) if first_half else 0
            avg_second = sum(second_half) / len(second_half) if second_half else 0
            if avg_second > avg_first + 0.1:
                trend = "rising"
            elif avg_first > avg_second + 0.1:
                trend = "falling"
            else:
                trend = "steady"
        else:
            trend = "steady"

        arcs.append(StoryArc(
            arc_index=j,
            label=arc_labels[j] if j < len(arc_labels) else f"Arc {j + 1}",
            start_beat_index=start_idx,
            end_beat_index=end_idx,
            peak_beat_index=start_idx + peak_idx,
            beat_count=len(arc_beats),
            importance=arc_importance,
            intensity_trend=trend,
            dominant_phase=StoryPhase(dominant) if dominant in [e.value for e in StoryPhase] else StoryPhase.UNKNOWN,
            signals={
                "avg_intensity": round(sum(intensities[start_idx:end_idx + 1]) / len(arc_beats), 4) if arc_beats else 0.0,
                "peak_intensity": round(max(intensities[start_idx:end_idx + 1]), 4) if arc_beats else 0.0,
            },
        ))

    return arcs


# ── Profile building ──────────────────────────────────────────────────

def _build_profile(beats: list[StoryBeat], arcs: list[StoryArc]) -> StoryProfile:
    """Aggregate StoryBeats and StoryArcs into a StoryProfile."""
    if not beats:
        return StoryProfile(video_id="")

    importances = [b.importance for b in beats]
    peak = max(importances)
    avg = sum(importances) / len(importances)
    variance = 0.0
    if len(importances) >= 2:
        try:
            variance = statistics.pvariance(importances)
        except statistics.StatisticsError:
            pass

    peak_ids = [b.story_beat_id for b in beats if b.importance == peak]

    phase_counts: dict[str, int] = {}
    for b in beats:
        p = b.narrative_phase.value
        phase_counts[p] = phase_counts.get(p, 0) + 1
    total = max(sum(phase_counts.values()), 1)
    phase_dist = {k: round(v / total, 4) for k, v in phase_counts.items()}

    dominant_phase_str = max(phase_counts, key=phase_counts.get) if phase_counts else "unknown"
    dominant_phase = StoryPhase(dominant_phase_str) if dominant_phase_str in [e.value for e in StoryPhase] else StoryPhase.UNKNOWN

    has_climax = any(b.narrative_phase == StoryPhase.CLIMAX for b in beats)
    complexity = min(len(phase_counts) / 7.0, 1.0)  # 7+ phases = fully complex
    if total <= 2:
        complexity = 0.0

    return StoryProfile(
        video_id=beats[0].video_id,
        total_beats=len(beats),
        total_arcs=len(arcs),
        overall_importance=round(peak, 4),
        peak_importance=round(peak, 4),
        average_importance=round(avg, 4),
        peak_beat_ids=peak_ids,
        phase_distribution=phase_dist,
        dominant_phase=dominant_phase,
        has_narrative_arc=len(arcs) >= 1,
        has_climax=has_climax,
        narrative_complexity=round(complexity, 4),
        has_intensity_variation=variance > 0.005,
    )


# ── Main engine class ─────────────────────────────────────────────────

class StoryIntelligenceEngine:
    """Orchestrates narrative understanding for one video.

    This is Studio Horizon's FIRST reasoning layer. It combines
    every previous intelligence layer into a coherent narrative
    understanding.

    Usage:
        engine = StoryIntelligenceEngine(config=my_config)
        story_layer = engine.analyze(brain)

    Stateless and reusable — call analyze() for each video.
    """

    def __init__(self, config: StoryConfig | None = None) -> None:
        self._config = config or StoryConfig()

    def analyze(self, brain: VideoBrain) -> StoryLayer:
        """Run the full narrative understanding pipeline.

        Pipeline stages:
          1. Collect segments from SegmentLayer
          2. Extract signals from TopicLayer, EmotionLayer, SpeakerLayer,
             SceneLayer, FeatureLayer
          3. For each segment, compute narrative importance
          4. For each segment, detect narrative phase
          5. Build StoryBeats
          6. Detect narrative transitions
          7. Group beats into StoryArcs
          8. Build StoryProfile
          9. Return StoryLayer

        Never raises — missing layers produce empty StoryLayer.
        """
        start_time = time_module.perf_counter()

        # Stage 1: Collect segments
        segments = _collect_segments(brain)

        if not segments:
            elapsed = time_module.perf_counter() - start_time
            return StoryLayer(
                schema_version=1,
                video_id=brain.video_id,
                profile=StoryProfile(video_id=brain.video_id),
                engine_version="1.0",
                elapsed_seconds=elapsed,
                generated_at=datetime.now(timezone.utc),
            )

        # Stage 2: Extract signals
        topic_layer = getattr(brain, "topics", None)
        emotion_layer = getattr(brain, "emotions", None)
        speaker_layer = getattr(brain, "speakers", None)
        scene_layer = getattr(brain, "scenes", None)
        features = getattr(brain, "features", None)
        if features is not None and getattr(
            features, "has_usable_analysis", False
        ):
            prosody_points = getattr(features, "prosody", [])
            audio_events = getattr(features, "audio_events", [])
        else:
            prosody_points = []
            audio_events = []

        # Content type for narrative style profile
        primary_type_str = "unknown"
        if brain.routing is not None:
            classification = getattr(brain.routing, "classification", None)
            if classification is not None:
                pt = getattr(classification, "primary_type", None)
                if pt is not None:
                    primary_type_str = pt.value if hasattr(pt, "value") else str(pt)

        total_segments = len(segments)

        # Stage 3: Compute per-segment signal data
        seg_data: list[dict[str, Any]] = []

        for i, seg in enumerate(segments):
            seg_start, seg_end = _get_segment_times(seg)
            if seg_end - seg_start < self._config.min_beat_duration:
                continue

            seg_id = _get_segment_id(seg)
            speaker_ids = _get_speaker_ids_for_segment(speaker_layer, seg_start, seg_end)
            scene_ids = _get_scene_ids_for_segment(scene_layer, seg_start, seg_end)
            topic_id, keywords, topic_conf = _get_topic_for_segment(topic_layer, seg_id, seg_start, seg_end)
            emotion_intensity, emotion_state, event_types, emotion_conf = _get_emotion_for_segment(
                emotion_layer, seg_id, seg_start, seg_end,
            )
            prosody_count, prosody_var, prosody_energy = _get_prosody_for_segment(
                prosody_points, seg_start, seg_end,
            )
            audio_types, audio_strength = _get_audio_events_for_segment(
                audio_events, seg_start, seg_end,
            )

            seg_data.append({
                "seg": seg,
                "seg_id": seg_id,
                "seg_start": seg_start,
                "seg_end": seg_end,
                "speaker_ids": speaker_ids,
                "scene_ids": scene_ids,
                "topic_id": topic_id,
                "topic_keywords": keywords,
                "topic_conf": topic_conf,
                "emotion_intensity": emotion_intensity,
                "emotion_state": emotion_state,
                "emotion_conf": emotion_conf,
                "event_types": event_types,
                "prosody_count": prosody_count,
                "prosody_var": prosody_var,
                "prosody_energy": prosody_energy,
                "audio_strength": audio_strength,
                "index": i,
            })

        if not seg_data:
            elapsed = time_module.perf_counter() - start_time
            return StoryLayer(
                schema_version=1,
                video_id=brain.video_id,
                profile=StoryProfile(video_id=brain.video_id),
                engine_version="1.0",
                elapsed_seconds=elapsed,
                generated_at=datetime.now(timezone.utc),
            )

        # Stage 4: Compute topic changes, scene changes, peaks
        for idx, sd in enumerate(seg_data):
            prev_sd = seg_data[idx - 1] if idx > 0 else None
            sd["topic_change"] = _compute_topic_change(
                sd["topic_id"],
                prev_sd["topic_id"] if prev_sd else None,
            )
            sd["scene_change"] = _compute_scene_change(
                sd["scene_ids"],
                prev_sd["scene_ids"] if prev_sd else [],
            )

        # Identify global peak segment
        emotions = [sd["emotion_intensity"] for sd in seg_data]
        global_peak = max(emotions) if emotions else 0.0

        # Stage 5: Build StoryBeats
        beats: list[StoryBeat] = []
        prev_phase: Optional[StoryPhase] = None
        prev_importance = 0.0

        for idx, sd in enumerate(seg_data):
            position_ratio = idx / max(len(seg_data) - 1, 1)
            is_peak = sd["emotion_intensity"] >= global_peak and global_peak > 0.0

            importance = _compute_importance(
                emotion_intensity=sd["emotion_intensity"],
                topic_change=sd["topic_change"],
                prosody_var=sd["prosody_var"],
                prosody_energy=sd["prosody_energy"],
                audio_strength=sd["audio_strength"],
                speaker_count=len(sd["speaker_ids"]),
                scene_change=sd["scene_change"],
                position_ratio=position_ratio,
                is_peak=is_peak,
                config=self._config,
            )

            phase = _detect_phase(
                beat_index=idx,
                total_beats=len(seg_data),
                importance=importance,
                emotion_intensity=sd["emotion_intensity"],
                topic_change=sd["topic_change"],
                scene_change=sd["scene_change"],
                speaker_count=len(sd["speaker_ids"]),
                audio_event_types=sd["event_types"],
                is_peak=is_peak,
                prev_phase=prev_phase,
                prev_importance=prev_importance,
                content_type_str=primary_type_str,
            )

            # Confidence: weighted by available signals
            signal_count = sum([
                1 if sd["emotion_intensity"] > 0 else 0,
                1 if sd["topic_change"] > 0 else 0,
                1 if sd["scene_change"] > 0 else 0,
                1 if len(sd["speaker_ids"]) > 0 else 0,
                1 if sd["prosody_count"] >= 2 else 0,
                1 if sd["audio_strength"] > 0 else 0,
            ])
            confidence = min(0.3 + signal_count * 0.12, 0.95)

            beat = StoryBeat(
                story_beat_id=f"{brain.video_id}_beat_{idx}",
                video_id=brain.video_id,
                beat_index=idx,
                segment_ids=[sd["seg_id"]] if sd["seg_id"] else [],
                topic_ids=[sd["topic_id"]] if sd["topic_id"] else [],
                speaker_ids=sd["speaker_ids"],
                scene_ids=sd["scene_ids"],
                emotion_segment_ids=[],
                start=sd["seg_start"],
                end=sd["seg_end"],
                narrative_phase=phase,
                importance=round(importance, 4),
                confidence=round(confidence, 4),
                signals={
                    "emotion_intensity": round(sd["emotion_intensity"], 4),
                    "topic_change": round(sd["topic_change"], 4),
                    "scene_change": round(sd["scene_change"], 4),
                    "emotion_confidence": round(sd["emotion_conf"], 4),
                    "topic_confidence": round(sd["topic_conf"], 4),
                    "prosody_var": round(sd["prosody_var"], 4),
                    "prosody_energy": round(sd["prosody_energy"], 4),
                    "audio_strength": round(sd["audio_strength"], 4),
                    "speaker_count": len(sd["speaker_ids"]),
                    "position_ratio": round(position_ratio, 4),
                    "is_global_peak": 1.0 if is_peak else 0.0,
                },
                evidence={
                    "emotion_state": sd["emotion_state"],
                    "event_types": sd["event_types"],
                    "topic_id": sd["topic_id"] or "none",
                    "segment_id": sd["seg_id"] or "none",
                },
            )

            beats.append(beat)
            prev_phase = phase
            prev_importance = importance

            if len(beats) >= self._config.max_beats:
                break

        # Stage 6: Detect transitions
        transitions = _detect_transitions(beats)

        # Stage 7: Detect arcs
        arcs = _detect_arcs(beats, self._config)

        # Stage 8: Build profile
        profile = _build_profile(beats, arcs)

        elapsed = time_module.perf_counter() - start_time

        # Apply narrative style profile from content type
        style = NARRATIVE_STYLE_PROFILES.get(primary_type_str, NARRATIVE_STYLE_PROFILES["unknown"])

        logger.info(
            "StoryAnalyze video=%s content_type=%s segments=%d beats=%d arcs=%d peak_importance=%.4f elapsed=%.4fs",
            brain.video_id,
            primary_type_str,
            len(segments),
            len(beats),
            len(arcs),
            profile.peak_importance,
            elapsed,
        )

        return StoryLayer(
            schema_version=1,
            video_id=brain.video_id,
            beats=beats,
            arcs=arcs,
            transitions=transitions,
            profile=profile,
            total_beats=len(beats),
            total_arcs=len(arcs),
            total_transitions=len(transitions),
            signal_weights={
                "prosody_weight": self._config.importance_prosody_weight,
                "audio_event_weight": self._config.importance_audio_event_weight,
                "speaker_weight": self._config.importance_speaker_weight,
                "scene_weight": self._config.importance_scene_weight,
                "emotion_weight": self._config.importance_emotion_weight,
                "topic_change_weight": self._config.importance_topic_change_weight,
                "position_weight": self._config.importance_position_weight,
            },
            engine_version="1.0",
            elapsed_seconds=elapsed,
            generated_at=datetime.now(timezone.utc),
        )
