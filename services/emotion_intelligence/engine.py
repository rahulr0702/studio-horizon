"""
services/emotion_intelligence/engine.py

Emotion Intelligence Engine — deterministic emotional energy estimation.

Answers the question "how emotionally intense is each semantic segment?"
using content profile baselines, prosody, audio events, speaker dynamics,
and scene type context.

Pipeline:
  1. Collect input segments from SegmentLayer
  2. Compute baseline intensity from ContentProcessingProfile
  3. Modulate by prosody (pitch, energy, speaking rate)
  4. Modulate by audio events (laughter, applause, music, silence)
  5. Modulate by speaker dynamics (conversational energy)
  6. Modulate by scene type context
  7. Modulate by narrative position
  8. Determine dominant energy state from intensity + signal context
  9. Build EmotionProfile aggregates
  10. Return EmotionLayer

V1 is fully deterministic — no ML models required.
Future ML replacement: swap the intensity computer while keeping
the EmotionLayer output contract unchanged.
"""

from __future__ import annotations

import logging
import statistics
import time as time_module
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from services.video_intelligence_graph.models import VideoBrain

from services.content_type_router.models import ContentType
from services.video_intelligence_graph.models import TimeRange

from .models import (
    EmotionConfig,
    EmotionLayer,
    EmotionProfile,
    EmotionSegment,
    EnergyState,
)

logger = logging.getLogger(__name__)

# ── Content type → baseline emotional intensity ──────────────────────

CONTENT_INTENSITY_BASELINE: dict[ContentType, float] = {
    ContentType.CODING: 0.10,
    ContentType.LECTURE: 0.15,
    ContentType.TUTORIAL: 0.20,
    ContentType.PRESENTATION: 0.30,
    ContentType.EDUCATIONAL: 0.25,
    ContentType.EXPLAINER: 0.25,
    ContentType.DOCUMENTARY: 0.35,
    ContentType.NEWS: 0.30,
    ContentType.PODCAST: 0.40,
    ContentType.INTERVIEW: 0.45,
    ContentType.VLOG: 0.45,
    ContentType.ENTERTAINMENT: 0.50,
    ContentType.SPORTS: 0.55,
    ContentType.GAMING: 0.55,
    ContentType.COMMENTARY: 0.55,
    ContentType.REACTION: 0.60,
    ContentType.MOVIE_BREAKDOWN: 0.65,
    ContentType.MUSIC: 0.70,
    ContentType.LIVESTREAM: 0.50,
    ContentType.MIXED: 0.40,
}

DEFAULT_INTENSITY_BASELINE: float = 0.30

# ── Scene type → intensity modulators ────────────────────────────────

SCENE_INTENSITY_MODULATOR: dict[str, float] = {
    "talking_head": -0.05,
    "interview": 0.05,
    "zoom_call": 0.0,
    "presentation": -0.02,
    "slides": -0.08,
    "screen_recording": -0.10,
    "code_editor": -0.10,
    "gameplay": 0.15,
    "product_demo": 0.0,
    "whiteboard": -0.05,
    "animation": 0.10,
    "documentary_footage": 0.10,
    "outdoor": 0.10,
    "indoor": 0.0,
    "b_roll": 0.05,
    "reaction": 0.15,
    "split_screen": 0.05,
    "multi_camera": 0.10,
    "picture_in_picture": 0.05,
    "title_card": -0.10,
    "transition": -0.05,
}

# ── Intensity thresholds for energy state mapping ───────────────────

INTENSITY_TO_ENERGY_STATE: list[tuple[float, EnergyState]] = [
    (0.10, EnergyState.CALM),
    (0.25, EnergyState.NEUTRAL),
    (0.40, EnergyState.REFLECTIVE),
    (0.55, EnergyState.ENGAGED),
    (0.65, EnergyState.EXCITED),
    (0.75, EnergyState.INTENSE),
    (0.85, EnergyState.DRAMATIC),
    (1.01, EnergyState.CELEBRATORY),
]


def _get_content_baseline(primary_type: Optional[ContentType]) -> float:
    """Return baseline emotional intensity for a content type."""
    if primary_type and primary_type in CONTENT_INTENSITY_BASELINE:
        return CONTENT_INTENSITY_BASELINE[primary_type]
    return DEFAULT_INTENSITY_BASELINE


def _compute_prosody_contribution(
    prosody_points: list,
    start: float,
    end: float,
) -> float:
    """Compute emotional intensity contribution from prosody signals.

    Uses pitch variance, average energy_db, and speaking rate variance
    within the segment's time range. Returns normalized contribution
    in [0.0, 0.3].
    """
    in_segment = [
        p for p in prosody_points
        if start <= getattr(p, "time", -1) <= end
    ]
    if len(in_segment) < 2:
        return 0.0

    pitch_vals = [p.pitch_hz for p in in_segment if p.pitch_hz is not None]
    energy_vals = [p.energy_db for p in in_segment if p.energy_db is not None]
    rate_vals = [p.speaking_rate_wps for p in in_segment if p.speaking_rate_wps is not None]

    contribution = 0.0

    # Pitch variance → higher variance = higher arousal
    if len(pitch_vals) >= 2:
        try:
            pitch_var = statistics.pvariance(pitch_vals)
            # Normalize: typical pitch ranges 80-300 Hz → variance up to ~5000
            norm_var = min(pitch_var / 5000.0, 1.0)
            contribution += norm_var * 0.12
        except statistics.StatisticsError:
            pass

    # Energy db → higher average energy = higher intensity
    if energy_vals:
        avg_energy = sum(energy_vals) / len(energy_vals)
        # energy_db typical range: -60 to 0 → normalize
        norm_energy = max(0.0, min((avg_energy + 40.0) / 40.0, 1.0))
        contribution += norm_energy * 0.10

    # Speaking rate variance → higher = more emotional engagement
    if len(rate_vals) >= 2:
        try:
            rate_var = statistics.pvariance(rate_vals)
            norm_rate = min(rate_var / 4.0, 1.0)
            contribution += norm_rate * 0.08
        except statistics.StatisticsError:
            pass

    return min(contribution, 0.3)


def _compute_audio_event_contribution(
    audio_events: list,
    start: float,
    end: float,
) -> tuple[float, set[str]]:
    """Compute intensity contribution from audio events.

    Returns (contribution, set of event types in range).
    """
    in_range = [
        e for e in audio_events
        if start <= getattr(e, "start", -1) <= end
        or start <= getattr(e, "end", -1) <= end
    ]
    if not in_range:
        return 0.0, set()

    contribution = 0.0
    event_types: set[str] = set()

    for event in in_range:
        etype = getattr(event, "event_type", "")
        conf = getattr(event, "confidence", 0.5)
        event_types.add(etype)
        if etype == "laughter":
            contribution += 0.15 * conf
        elif etype == "applause":
            contribution += 0.20 * conf
        elif etype == "music":
            contribution += 0.10 * conf
        elif etype == "silence":
            contribution -= 0.05 * conf

    return min(max(contribution, -0.10), 0.3), event_types


def _compute_speaker_contribution(
    speaker_layer: object,
    start: float,
    end: float,
) -> tuple[float, int]:
    """Compute intensity contribution from speaker dynamics.

    Returns (contribution, unique_speaker_count).
    """
    if speaker_layer is None:
        return 0.0, 0

    speakers = getattr(speaker_layer, "speakers", [])
    active_speaker_ids: set[str] = set()
    turn_count = 0

    for sp in speakers:
        sid = getattr(sp, "speaker_id", None)
        for turn in getattr(sp, "turns", []):
            t_start = getattr(turn, "start", 0)
            t_end = getattr(turn, "end", 0)
            if t_start < end and t_end > start:
                active_speaker_ids.add(sid)
                turn_count += 1

    n_speakers = len(active_speaker_ids)
    if n_speakers <= 1:
        return 0.0, n_speakers

    # Multiple speakers → conversational energy
    contribution = 0.05 * min(n_speakers, 4)

    # Rapid turn-taking (many turns relative to duration)
    seg_duration = max(end - start, 1.0)
    turns_per_10s = turn_count / seg_duration * 10.0
    if turns_per_10s > 3:
        contribution += 0.05

    return min(contribution, 0.2), n_speakers


def _compute_scene_contribution(
    scene_layer: object,
    start: float,
    end: float,
) -> float:
    """Compute intensity contribution from scene types."""
    if scene_layer is not None:
        scenes = getattr(scene_layer, "scenes", [])
        for sc in scenes:
            sc_start = getattr(sc, "start", -1)
            sc_end = getattr(sc, "end", -1)
            if sc_start < end and sc_end > start:
                st = getattr(sc, "scene_type", None)
                if st is not None:
                    return SCENE_INTENSITY_MODULATOR.get(st.value, 0.0)
    return 0.0


def _compute_narrative_position_modulator(
    segment_index: int,
    total_segments: int,
) -> float:
    """Compute intensity multiplier based on narrative position.

    Opening → lower, middle peak → higher, closing → lower.
    """
    if total_segments <= 1:
        return 1.0

    ratio = segment_index / max(total_segments - 1, 1)

    # Opening (first 10%)
    if ratio < 0.10:
        return 0.80

    # Closing (last 10%)
    if ratio > 0.90:
        return 0.85

    # Peak zone (30-60%)
    if 0.30 <= ratio <= 0.60:
        return 1.10

    # Build-up zones
    if 0.10 <= ratio < 0.30:
        return 0.90 + (ratio - 0.10) / 0.20 * 0.20  # 0.90 → 1.10

    # Cool-down zones
    if 0.60 < ratio <= 0.90:
        return 1.10 - (ratio - 0.60) / 0.30 * 0.25  # 1.10 → 0.85

    return 1.0


def _determine_energy_state(
    intensity: float,
    event_types: set[str],
    speaker_count: int,
    prosody_points_in_segment: int,
) -> tuple[EnergyState, float]:
    """Map intensity + signal context to a dominant energy state.

    Returns (EnergyState, confidence_in_state).
    """
    # Signal-modulated overrides (low thresholds because audio events
    # are direct observable signals, not proxy estimates)
    if "laughter" in event_types and intensity >= 0.10:
        return EnergyState.HUMOROUS, 0.70
    if "applause" in event_types and intensity >= 0.20:
        return EnergyState.CELEBRATORY, 0.75
    if "music" in event_types:
        if intensity >= 0.20 and prosody_points_in_segment < 2:
            return EnergyState.SUSPENSEFUL, 0.55
        if intensity >= 0.40:
            return EnergyState.DRAMATIC, 0.65
        if intensity >= 0.15:
            return EnergyState.SUSPENSEFUL, 0.50
    if "silence" in event_types and intensity < 0.30:
        return EnergyState.REFLECTIVE, 0.50

    # Intensity-based mapping
    for threshold, state in INTENSITY_TO_ENERGY_STATE:
        if intensity < threshold:
            # Refine mid-range states with speaker context
            if state == EnergyState.REFLECTIVE and speaker_count >= 2:
                return EnergyState.ENGAGED, 0.50
            if state == EnergyState.REFLECTIVE:
                return EnergyState.REFLECTIVE, 0.55
            if state == EnergyState.ENGAGED and speaker_count >= 2:
                return EnergyState.ENGAGED, 0.60
            return state, 0.50 + abs(intensity - threshold * 0.5) * 0.5

    return EnergyState.CELEBRATORY, 0.50


def _compute_progression(
    prosody_points: list,
    start: float,
    end: float,
    event_types: set[str],
    speaker_count: int,
) -> list[EnergyState]:
    """Compute energy state progression within a segment.

    V1: splits segment into thirds and computes state per third.
    Falls back to empty list if insufficient data.
    """
    in_segment = [
        p for p in prosody_points
        if start <= getattr(p, "time", -1) <= end
    ]

    if len(in_segment) < 3:
        return []

    thirds = len(in_segment) // 3
    states: list[EnergyState] = []

    for i in range(3):
        chunk = in_segment[i * thirds: (i + 1) * thirds]
        if not chunk:
            continue
        energy_vals = [p.energy_db for p in chunk if p.energy_db is not None]
        if not energy_vals:
            continue
        avg_energy = sum(energy_vals) / len(energy_vals)
        norm = max(0.0, min((avg_energy + 40.0) / 40.0, 1.0))
        # Compute intensity for this chunk (simplified: just energy)
        chunk_intensity = norm * 0.3
        state, _ = _determine_energy_state(
            chunk_intensity, event_types, speaker_count, len(chunk),
        )
        states.append(state)

    return states


def _collect_segments(brain: VideoBrain) -> list:
    """Collect semantic segments from the brain."""
    seg_layer = getattr(brain, "segments", None)
    if seg_layer is not None:
        segs = getattr(seg_layer, "segments", [])
        if segs:
            return segs
    return []


def _build_profile(segments: list[EmotionSegment]) -> EmotionProfile:
    """Aggregate EmotionSegments into an EmotionProfile."""
    if not segments:
        return EmotionProfile(video_id=segments[0].video_id if segments else "")

    intensities = [s.emotional_intensity for s in segments]
    peak = max(intensities)
    avg = sum(intensities) / len(intensities)
    variance = 0.0
    if len(intensities) >= 2:
        try:
            variance = statistics.pvariance(intensities)
        except statistics.StatisticsError:
            pass

    peak_ids = [
        s.segment_id for s in segments
        if s.emotional_intensity == peak
    ]

    dist: dict[str, float] = {}
    for s in segments:
        key = s.dominant_energy_state.value
        dist[key] = dist.get(key, 0.0) + 1.0
    total = max(sum(dist.values()), 1)
    dist = {k: round(v / total, 4) for k, v in dist.items()}

    return EmotionProfile(
        video_id=segments[0].video_id,
        overall_intensity=round(peak, 4),
        peak_intensity=round(peak, 4),
        average_intensity=round(avg, 4),
        intensity_std=round(variance ** 0.5, 4),
        peak_segment_ids=peak_ids,
        intensity_range_min=round(min(intensities), 4),
        intensity_range_max=round(peak, 4),
        dominant_energy_distribution=dist,
        segment_count=len(segments),
        has_intensity_variation=variance > 0.01,
    )


class EmotionIntelligenceEngine:
    """Orchestrates emotional energy estimation for one video.

    Usage:
        engine = EmotionIntelligenceEngine(config=my_config)
        emotion_layer = engine.analyze(brain)

    Stateless and reusable — call analyze() for each video.
    """

    def __init__(self, config: EmotionConfig | None = None) -> None:
        self._config = config or EmotionConfig()

    def analyze(self, brain: VideoBrain) -> EmotionLayer:
        """Run the full emotional energy estimation pipeline.

        Pipeline stages:
          1. Collect segments from SegmentLayer
          2. Extract signals from FeatureLayer, SpeakerLayer, SceneLayer
          3. For each segment, compute emotional intensity
          4. Determine dominant energy state
          5. Build EmotionProfile
          6. Return EmotionLayer

        Never raises — missing layers produce empty emotion layer.
        """
        start_time = time_module.perf_counter()

        # Stage 1: Collect segments
        segments = _collect_segments(brain)

        if not segments:
            elapsed = time_module.perf_counter() - start_time
            return EmotionLayer(
                schema_version=1,
                video_id=brain.video_id,
                profile=EmotionProfile(video_id=brain.video_id),
                engine_version="1.0",
                elapsed_seconds=elapsed,
                generated_at=datetime.now(timezone.utc),
            )

        # Stage 2: Extract signals
        features = getattr(brain, "features", None)
        if features is not None and getattr(
            features, "has_usable_analysis", False
        ):
            prosody_points = getattr(features, "prosody", [])
            audio_events = getattr(features, "audio_events", [])
        else:
            prosody_points = []
            audio_events = []
        speaker_layer = getattr(brain, "speakers", None)
        scene_layer = getattr(brain, "scenes", None)

        primary_type = None
        emotion_weight = 0.3
        if brain.routing is not None:
            classification = getattr(brain.routing, "classification", None)
            if classification is not None:
                primary_type = getattr(classification, "primary_type", None)
            profile = getattr(brain.routing, "processing_profile", None)
            if profile is not None:
                emotion_weight = getattr(profile, "emotion_weight", 0.3)

        baseline = _get_content_baseline(primary_type)
        total_segments = len(segments)

        # Stage 3: Classify each segment
        emotion_segments: list[EmotionSegment] = []

        for i, seg in enumerate(segments):
            seg_start, seg_end = _get_segment_times(seg)
            if seg_end - seg_start < self._config.min_segment_duration:
                continue

            seg_id = getattr(seg, "segment_id", "")
            seg_speakers = _get_speaker_ids_for_segment(speaker_layer, seg_start, seg_end)

            # Compute signal contributions
            prosody_contrib = _compute_prosody_contribution(
                prosody_points, seg_start, seg_end,
            )
            audio_contrib, event_types = _compute_audio_event_contribution(
                audio_events, seg_start, seg_end,
            )
            speaker_contrib, n_speakers = _compute_speaker_contribution(
                speaker_layer, seg_start, seg_end,
            )
            scene_contrib = _compute_scene_contribution(
                scene_layer, seg_start, seg_end,
            )

            # Base intensity from content profile and prosody (proxy/noisy signals)
            base_intensity = (
                baseline * self._config.content_baseline_weight
                + prosody_contrib * self._config.prosody_weight
            )

            # Audio events, speaker dynamics, and scene context are direct
            # observable signals added without dampening
            direct_contrib = audio_contrib + speaker_contrib + scene_contrib
            raw_intensity = base_intensity + direct_contrib

            # Narrative position modulation
            pos_mod = _compute_narrative_position_modulator(i, total_segments)
            raw_intensity *= pos_mod

            # Apply global boost multiplier
            raw_intensity *= self._config.intensity_boost_multiplier

            # Clamp
            intensity = max(0.0, min(raw_intensity, 1.0))

            prosody_in_seg = len([
                p for p in prosody_points
                if seg_start <= getattr(p, "time", -1) <= seg_end
            ])

            # Determine energy state
            state, state_conf = _determine_energy_state(
                intensity, event_types, n_speakers, prosody_in_seg,
            )

            # Compute progression
            progression = _compute_progression(
                prosody_points, seg_start, seg_end,
                event_types, n_speakers,
            )

            # Final confidence: weighted by available signals
            signal_count = sum([
                1 if prosody_contrib > 0 else 0,
                1 if audio_contrib != 0 else 0,
                1 if speaker_contrib > 0 else 0,
                1 if scene_contrib != 0 else 0,
            ])
            data_confidence = min(0.3 + signal_count * 0.15, 0.95)

            emotion_segments.append(EmotionSegment(
                emotion_segment_id=f"{brain.video_id}_emotion_{i}",
                video_id=brain.video_id,
                segment_index=i,
                segment_id=seg_id,
                speaker_ids=seg_speakers,
                start=seg_start,
                end=seg_end,
                emotional_intensity=round(intensity, 4),
                dominant_energy_state=state,
                energy_state_progression=progression,
                confidence=round(min(state_conf, data_confidence) * emotion_weight, 4),
                supporting_evidence={
                    "baseline_intensity": round(baseline, 4),
                    "content_type": primary_type.value if primary_type else "unknown",
                    "prosody_contribution": round(prosody_contrib, 4),
                    "audio_event_contribution": round(audio_contrib, 4),
                    "speaker_contribution": round(speaker_contrib, 4),
                    "scene_contribution": round(scene_contrib, 4),
                    "narrative_position_modulator": round(pos_mod, 4),
                    "final_intensity": round(intensity, 4),
                    "event_types": sorted(event_types),
                    "narrative_position_ratio": round(i / max(total_segments - 1, 1), 4),
                    "prosody_points_in_segment": prosody_in_seg,
                },
                metadata={
                    "speaker_count": n_speakers,
                    "direct_contributions": round(direct_contrib, 4),
                },
            ))

            if len(emotion_segments) >= self._config.max_segments:
                break

        # Stage 4: Build profile
        profile = _build_profile(emotion_segments)

        elapsed = time_module.perf_counter() - start_time

        logger.info(
            "EmotionAnalyze video=%s content_type=%s segments=%d emotion_segments=%d peak=%.4f avg=%.4f elapsed=%.4fs",
            brain.video_id,
            primary_type.value if primary_type else "unknown",
            len(segments),
            len(emotion_segments),
            profile.peak_intensity,
            profile.average_intensity,
            elapsed,
        )

        return EmotionLayer(
            schema_version=1,
            video_id=brain.video_id,
            segments=emotion_segments,
            profile=profile,
            timeline=sorted(emotion_segments, key=lambda s: s.start),
            total_segments=len(emotion_segments),
            signal_weights={
                "emotion_weight": emotion_weight,
                "prosody_weight": self._config.prosody_weight,
                "audio_event_weight": self._config.audio_event_weight,
                "content_baseline_weight": self._config.content_baseline_weight,
            },
            engine_version="1.0",
            elapsed_seconds=elapsed,
            generated_at=datetime.now(timezone.utc),
        )


# ── Internal helpers ────────────────────────────────────────────────

def _get_segment_times(seg: object) -> tuple[float, float]:
    """Extract start and end times from a segment."""
    tr = getattr(seg, "time_range", None)
    if tr is not None:
        return tr.start, tr.end
    start = getattr(seg, "start", 0.0)
    end = getattr(seg, "end", 0.0)
    return start, end


def _get_speaker_ids_for_segment(
    speaker_layer: object,
    start: float,
    end: float,
) -> list[str]:
    """Collect speaker IDs active during a segment's time range."""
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
