"""
services/candidate_evaluation/dimensions.py

Independent dimension evaluators for candidate clip assessment.

Each evaluator is a standalone function that:
  1. Reads signals from VideoBrain + a CandidateClip
  2. Applies deterministic rules to produce an EvaluationDimension
  3. Returns a rich assessment with positive/negative evidence

Evaluators are independently replaceable — future ML models can
replace individual dimensions without affecting others.

Design:
  - Every evaluator accepts (brain, candidate) and returns EvaluationDimension
  - Evaluators gracefully degrade when their required signals are missing
  - Evaluators are stateless — all configuration is in EvaluationConfig
  - No evaluator performs ranking, comparison, or quality scoring
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from services.video_intelligence_graph.models import VideoBrain

from services.candidate_generation.models import CandidateClip
from services.story_intelligence.models import StoryPhase

from .models import EvaluationConfig, EvaluationDimension

logger = logging.getLogger(__name__)


# ═════════════════════════════════════════════════════════════════════
# Helper utilities
# ═════════════════════════════════════════════════════════════════════

def _has_overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> bool:
    """Check if two time ranges overlap."""
    return a_start < b_end and b_start < a_end


def _get_story_beats_in_range(
    brain: VideoBrain, start: float, end: float,
) -> list[Any]:
    """Get story beats that overlap with the candidate time range."""
    story = getattr(brain, "story", None)
    if story is None:
        return []
    beats = getattr(story, "beats", [])
    return [b for b in beats if _has_overlap(start, end, b.start, b.end)]


def _get_emotion_segments_in_range(
    brain: VideoBrain, start: float, end: float,
) -> list[Any]:
    """Get emotion segments that overlap with the candidate time range."""
    emotion = getattr(brain, "emotions", None)
    if emotion is None:
        return []
    segments = getattr(emotion, "segments", [])
    return [s for s in segments if _has_overlap(start, end, s.start, s.end)]


def _get_scenes_in_range(
    brain: VideoBrain, start: float, end: float,
) -> list[Any]:
    """Get scene segments that overlap with the candidate time range."""
    scene = getattr(brain, "scenes", None)
    if scene is None:
        return []
    scenes = getattr(scene, "scenes", [])
    return [s for s in scenes if _has_overlap(start, end, s.start, s.end)]


def _get_boundary_count(
    brain: VideoBrain, start: float, end: float,
) -> int:
    """Count segment boundaries within the candidate time range."""
    seg_layer = getattr(brain, "segments", None)
    if seg_layer is None:
        return 0
    boundaries = getattr(seg_layer, "boundaries", [])
    return sum(1 for b in boundaries if start < b.time < end)


def _get_transcript_word_count(
    brain: VideoBrain, start: float, end: float,
) -> int:
    """Count transcript words within the candidate time range."""
    transcript = getattr(brain, "transcript", None)
    if transcript is None:
        return 0
    segments = getattr(transcript, "segments", [])
    total = 0
    for seg in segments:
        if _has_overlap(start, end, seg.start, seg.end):
            total += len(getattr(seg, "words", []))
    return total


def _count_unique_layers(
    brain: VideoBrain,
) -> list[str]:
    """Return names of available intelligence layers."""
    layers = []
    if getattr(brain, "story", None) is not None:
        layers.append("story")
    if getattr(brain, "emotions", None) is not None:
        layers.append("emotion")
    if getattr(brain, "topics", None) is not None:
        layers.append("topic")
    if getattr(brain, "speakers", None) is not None:
        layers.append("speaker")
    if getattr(brain, "scenes", None) is not None:
        layers.append("scene")
    if getattr(brain, "segments", None) is not None:
        layers.append("segment")
    if getattr(brain, "transcript", None) is not None:
        layers.append("transcript")
    return layers


def _get_narrative_phase_weight(phase: Any) -> float:
    """Assign weight to narrative phases based on clip-worthiness."""
    if phase is None:
        return 0.5
    phase_str = phase.value if hasattr(phase, "value") else str(phase)
    high_impact = {
        StoryPhase.CLIMAX.value, StoryPhase.HOOK.value,
        StoryPhase.REVELATION.value, StoryPhase.CONFLICT.value,
        StoryPhase.CALL_TO_ACTION.value,
    }
    medium_impact = {
        StoryPhase.RESOLUTION.value, StoryPhase.DISCOVERY.value,
        StoryPhase.BUILD_UP.value, StoryPhase.ESCALATION.value,
        StoryPhase.DEMONSTRATION.value,
    }
    if phase_str in high_impact:
        return 1.0
    if phase_str in medium_impact:
        return 0.7
    return 0.4


# ═════════════════════════════════════════════════════════════════════
# 1. NARRATIVE IMPORTANCE
# ═════════════════════════════════════════════════════════════════════

def evaluate_narrative_importance(
    brain: VideoBrain,
    candidate: CandidateClip,
    config: EvaluationConfig,
) -> EvaluationDimension:
    """Assess how important this candidate is within the video's narrative.

    Uses story beat importance, narrative phase, and story arc position.
    Higher scores for climax, hook, revelation phases with high importance.
    """
    start = candidate.start_time
    end = candidate.end_time
    story = getattr(brain, "story", None)

    evidence_pos: list[str] = []
    evidence_neg: list[str] = []
    signals: dict[str, float] = {}
    missing: list[str] = []
    reasoning_parts: list[str] = []

    if story is None:
        missing.append("story_layer")
        # Fall back to candidate's own generation confidence
        gen_conf = candidate.generation_confidence
        score = min(0.3 + gen_conf * 0.4, 0.7)
        confidence = 0.3
        reasoning_parts.append(
            f"No story layer available; using generation confidence ({gen_conf:.2f})"
        )
        evidence_neg.append("Story layer unavailable — narrative importance estimated from generation metadata")
        return EvaluationDimension(
            dimension_name="narrative_importance",
            score=round(score, 4),
            confidence=round(confidence, 4),
            positive_evidence=evidence_pos,
            negative_evidence=evidence_neg,
            supporting_signals=signals,
            missing_signals=missing,
            reasoning="; ".join(reasoning_parts),
        )

    beats = getattr(story, "beats", [])
    overlapping_beats = [b for b in beats if _has_overlap(start, end, b.start, b.end)]

    if not overlapping_beats:
        score = 0.3
        confidence = 0.3
        evidence_neg.append("Candidate does not overlap with any story beat")
        reasoning_parts.append("No overlapping story beats found")
        return EvaluationDimension(
            dimension_name="narrative_importance",
            score=round(score, 4),
            confidence=round(confidence, 4),
            positive_evidence=evidence_pos,
            negative_evidence=evidence_neg,
            supporting_signals=signals,
            missing_signals=missing,
            reasoning="; ".join(reasoning_parts),
        )

    max_importance = max(b.importance for b in overlapping_beats)
    avg_importance = sum(b.importance for b in overlapping_beats) / len(overlapping_beats)
    phases = set(b.narrative_phase.value for b in overlapping_beats)
    max_phase_weight = max(_get_narrative_phase_weight(b.narrative_phase) for b in overlapping_beats)

    signals["max_story_importance"] = round(max_importance, 4)
    signals["avg_story_importance"] = round(avg_importance, 4)
    signals["max_phase_weight"] = round(max_phase_weight, 4)
    signals["overlapping_beat_count"] = float(len(overlapping_beats))

    for beat in overlapping_beats:
        if beat.importance >= 0.7:
            evidence_pos.append(
                f"Story beat {beat.beat_index} has high importance ({beat.importance:.2f})"
            )
        if _get_narrative_phase_weight(beat.narrative_phase) >= 0.8:
            evidence_pos.append(
                f"Story beat {beat.beat_index} is in high-impact phase ({beat.narrative_phase.value})"
            )

    low_imp_beats = [b for b in overlapping_beats if b.importance < 0.3]
    if low_imp_beats:
        evidence_neg.append(
            f"{len(low_imp_beats)} overlapping beat(s) have low importance"
        )

    lifecycle_weight = 1.0
    profile = getattr(story, "profile", None)
    if profile:
        total_beats = getattr(profile, "total_beats", 0)
        if total_beats > 0:
            avg_beat_idx = sum(b.beat_index for b in overlapping_beats) / len(overlapping_beats)
            position = avg_beat_idx / total_beats
            # Beats in first or last 20% get slight bonus (hooks, conclusions)
            if position < 0.2 or position > 0.8:
                lifecycle_weight = 1.1
                signals["position_in_story"] = round(position, 4)
                if position < 0.2:
                    evidence_pos.append("Candidate is in early narrative position (hook/conclusion zone)")
                else:
                    evidence_pos.append("Candidate is in late narrative position (climax/resolution zone)")

    score = min((avg_importance * 0.4 + max_importance * 0.3 + max_phase_weight * 0.3) * lifecycle_weight, 1.0)
    confidence = min(0.5 + len(overlapping_beats) * 0.1, 0.9)

    reasoning_parts.append(
        f"Overlaps {len(overlapping_beats)} beat(s); "
        f"max importance={max_importance:.2f}, avg={avg_importance:.2f}, "
        f"phases={phases}"
    )

    return EvaluationDimension(
        dimension_name="narrative_importance",
        score=round(score, 4),
        confidence=round(confidence, 4),
        positive_evidence=evidence_pos,
        negative_evidence=evidence_neg,
        supporting_signals=signals,
        missing_signals=missing,
        reasoning="; ".join(reasoning_parts),
    )


# ═════════════════════════════════════════════════════════════════════
# 2. STORY COHERENCE
# ═════════════════════════════════════════════════════════════════════

def evaluate_story_coherence(
    brain: VideoBrain,
    candidate: CandidateClip,
    config: EvaluationConfig,
) -> EvaluationDimension:
    """Assess how well this candidate aligns with story beat boundaries.

    High coherence = candidate boundaries align with story beat boundaries.
    Low coherence = candidate starts/ends in the middle of a story beat.
    """
    start = candidate.start_time
    end = candidate.end_time
    story = getattr(brain, "story", None)

    evidence_pos: list[str] = []
    evidence_neg: list[str] = []
    signals: dict[str, float] = {}
    missing: list[str] = []

    if story is None:
        score = 0.5
        confidence = 0.2
        missing.append("story_layer")
        evidence_neg.append("Story layer unavailable — coherence estimated as neutral")
        return EvaluationDimension(
            dimension_name="story_coherence",
            score=round(score, 4),
            confidence=round(confidence, 4),
            positive_evidence=evidence_pos,
            negative_evidence=evidence_neg,
            supporting_signals=signals,
            missing_signals=missing,
            reasoning="No story layer available; defaulting to neutral coherence",
        )

    beats = getattr(story, "beats", [])
    overlapping = [b for b in beats if _has_overlap(start, end, b.start, b.end)]

    if not overlapping:
        score = 0.3
        confidence = 0.3
        evidence_neg.append("Candidate does not overlap with any story beat")
        return EvaluationDimension(
            dimension_name="story_coherence",
            score=round(score, 4),
            confidence=round(confidence, 4),
            positive_evidence=evidence_pos,
            negative_evidence=evidence_neg,
            supporting_signals=signals,
            missing_signals=missing,
            reasoning="No overlapping story beats",
        )

    # Check boundary alignment
    aligned_starts = sum(1 for b in overlapping if abs(b.start - start) < 0.5)
    aligned_ends = sum(1 for b in overlapping if abs(b.end - end) < 0.5)
    total_boundaries = len(overlapping) * 2

    if aligned_starts > 0:
        evidence_pos.append(f"Start aligns with {aligned_starts} story beat start(s)")
    if aligned_ends > 0:
        evidence_pos.append(f"End aligns with {aligned_ends} story beat end(s)")

    misaligned = total_boundaries - (aligned_starts + aligned_ends)
    if misaligned > 0:
        evidence_neg.append(f"{misaligned} boundary/boundaries misaligned with story beats")

    # Check for complete beats (candidate fully contains a beat)
    complete_beats = sum(1 for b in overlapping if b.start >= start - 0.5 and b.end <= end + 0.5)
    if complete_beats:
        evidence_pos.append(f"Fully contains {complete_beats} complete story beat(s)")

    signals["aligned_starts"] = float(aligned_starts)
    signals["aligned_ends"] = float(aligned_ends)
    signals["complete_beats_contained"] = float(complete_beats)
    signals["overlapping_beat_count"] = float(len(overlapping))

    alignment_ratio = (aligned_starts + aligned_ends) / max(total_boundaries, 1)
    completeness_ratio = complete_beats / max(len(overlapping), 1)
    score = min(alignment_ratio * 0.5 + completeness_ratio * 0.5, 1.0)
    confidence = min(0.4 + len(overlapping) * 0.1, 0.85)

    return EvaluationDimension(
        dimension_name="story_coherence",
        score=round(score, 4),
        confidence=round(confidence, 4),
        positive_evidence=evidence_pos,
        negative_evidence=evidence_neg,
        supporting_signals=signals,
        missing_signals=missing,
        reasoning=(
            f"Boundary alignment: {aligned_starts}/{total_boundaries // 2} starts, "
            f"{aligned_ends}/{total_boundaries // 2} ends; "
            f"{complete_beats}/{len(overlapping)} complete beats"
        ),
    )


# ═════════════════════════════════════════════════════════════════════
# 3. TOPIC RELEVANCE
# ═════════════════════════════════════════════════════════════════════

def evaluate_topic_relevance(
    brain: VideoBrain,
    candidate: CandidateClip,
    config: EvaluationConfig,
) -> EvaluationDimension:
    """Assess topic focus and coherence within this candidate.

    High relevance = single topic, well-aligned with candidate boundaries.
    Low relevance = multiple fragmented topics or misaligned boundaries.
    """
    start = candidate.start_time
    end = candidate.end_time
    topic_layer = getattr(brain, "topics", None)

    evidence_pos: list[str] = []
    evidence_neg: list[str] = []
    signals: dict[str, float] = {}
    missing: list[str] = []

    if topic_layer is None:
        score = 0.5
        confidence = 0.2
        missing.append("topic_layer")
        evidence_neg.append("Topic layer unavailable — relevance estimated as neutral")
        return EvaluationDimension(
            dimension_name="topic_relevance",
            score=round(score, 4),
            confidence=round(confidence, 4),
            positive_evidence=evidence_pos,
            negative_evidence=evidence_neg,
            supporting_signals=signals,
            missing_signals=missing,
            reasoning="No topic layer available",
        )

    topics = getattr(topic_layer, "topics", [])
    overlapping = [t for t in topics if _has_overlap(start, end, t.time_range.start, t.time_range.end)]

    unique_topic_ids = set(candidate.referenced_topic_ids)
    signals["unique_topic_ids"] = float(len(unique_topic_ids))

    if len(unique_topic_ids) == 0 and not overlapping:
        score = 0.5
        confidence = 0.3
        evidence_neg.append("No topics referenced or overlapping")
        return EvaluationDimension(
            dimension_name="topic_relevance",
            score=round(score, 4),
            confidence=round(confidence, 4),
            positive_evidence=evidence_pos,
            negative_evidence=evidence_neg,
            supporting_signals=signals,
            missing_signals=missing,
            reasoning="No topic data available for this candidate",
        )

    if len(unique_topic_ids) == 1:
        evidence_pos.append("Single topic: high topical focus")
        score = 0.8
    elif len(unique_topic_ids) <= 2:
        evidence_pos.append(f"{len(unique_topic_ids)} related topics")
        score = 0.6
    else:
        evidence_neg.append(f"{len(unique_topic_ids)} distinct topics may reduce focus")
        score = 0.4

    # Check if candidate spans a topic transition
    if overlapping:
        topic_start_aligned = any(abs(t.time_range.start - start) < 1.0 for t in overlapping)
        topic_end_aligned = any(abs(t.time_range.end - end) < 1.0 for t in overlapping)
        if topic_start_aligned:
            evidence_pos.append("Start aligns with topic boundary")
        if topic_end_aligned:
            evidence_pos.append("End aligns with topic boundary")
        if topic_start_aligned and topic_end_aligned:
            score = min(score + 0.15, 1.0)
            signals["topic_boundary_alignment"] = 1.0

    # Use candidate's own topic references for confidence boost
    confidence = min(0.5 + len(unique_topic_ids) * 0.1, 0.85)

    return EvaluationDimension(
        dimension_name="topic_relevance",
        score=round(score, 4),
        confidence=round(confidence, 4),
        positive_evidence=evidence_pos,
        negative_evidence=evidence_neg,
        supporting_signals=signals,
        missing_signals=missing,
        reasoning=(
            f"{len(unique_topic_ids)} unique topic(s) referenced; "
            f"{len(overlapping)} overlapping topic(s) in range"
        ),
    )


# ═════════════════════════════════════════════════════════════════════
# 4. SPEAKER ENGAGEMENT
# ═════════════════════════════════════════════════════════════════════

def evaluate_speaker_engagement(
    brain: VideoBrain,
    candidate: CandidateClip,
    config: EvaluationConfig,
) -> EvaluationDimension:
    """Assess speaker dynamics and engagement within this candidate.

    High engagement = multiple speakers, balanced turns, interesting roles.
    Low engagement = single speaker, limited interaction.
    """
    speaker_layer = getattr(brain, "speakers", None)

    evidence_pos: list[str] = []
    evidence_neg: list[str] = []
    signals: dict[str, float] = {}
    missing: list[str] = []

    if speaker_layer is None:
        score = 0.5
        confidence = 0.2
        missing.append("speaker_layer")
        evidence_neg.append("Speaker layer unavailable — engagement estimated as neutral")
        return EvaluationDimension(
            dimension_name="speaker_engagement",
            score=round(score, 4),
            confidence=round(confidence, 4),
            positive_evidence=evidence_pos,
            negative_evidence=evidence_neg,
            supporting_signals=signals,
            missing_signals=missing,
            reasoning="No speaker layer available",
        )

    speaker_ids = candidate.referenced_speaker_ids
    unique_speakers = len(set(speaker_ids))
    signals["unique_speaker_count"] = float(unique_speakers)

    if unique_speakers == 0:
        score = 0.3
        confidence = 0.3
        evidence_neg.append("No speakers referenced")
        return EvaluationDimension(
            dimension_name="speaker_engagement",
            score=round(score, 4),
            confidence=round(confidence, 4),
            positive_evidence=evidence_pos,
            negative_evidence=evidence_neg,
            supporting_signals=signals,
            missing_signals=missing,
            reasoning="No speaker references found",
        )

    # Check speaker roles
    profiles = getattr(speaker_layer, "speakers", [])
    role_types = set()
    for sp in profiles:
        if getattr(sp, "speaker_id", "") in speaker_ids:
            role = getattr(sp, "role", None)
            if role is not None:
                role_types.add(role.value if hasattr(role, "value") else str(role))

    signals["role_diversity"] = float(len(role_types))
    if unique_speakers >= 2:
        evidence_pos.append(f"{unique_speakers} speakers: multi-speaker dynamics")
        score = 0.7
        if len(role_types) >= 2:
            evidence_pos.append(f"Diverse speaker roles: {', '.join(sorted(role_types))}")
            score = 0.85
    else:
        evidence_neg.append("Single speaker: limited interaction dynamics")
        score = 0.4

    # Check for guest/host dynamic
    has_host = any("host" in r for r in role_types)
    has_guest = any(r in ("guest", "interviewee") for r in role_types)
    if has_host and has_guest:
        evidence_pos.append("Host-guest dynamic present")
        score = min(score + 0.1, 1.0)

    confidence = min(0.4 + unique_speakers * 0.15, 0.9)

    return EvaluationDimension(
        dimension_name="speaker_engagement",
        score=round(score, 4),
        confidence=round(confidence, 4),
        positive_evidence=evidence_pos,
        negative_evidence=evidence_neg,
        supporting_signals=signals,
        missing_signals=missing,
        reasoning=(
            f"{unique_speakers} unique speaker(s); "
            f"{len(role_types)} role type(s): {', '.join(sorted(role_types)) if role_types else 'none'}"
        ),
    )


# ═════════════════════════════════════════════════════════════════════
# 5. EMOTIONAL DEPTH
# ═════════════════════════════════════════════════════════════════════

def evaluate_emotional_depth(
    brain: VideoBrain,
    candidate: CandidateClip,
    config: EvaluationConfig,
) -> EvaluationDimension:
    """Assess the emotional intensity and richness of this candidate.

    High depth = high emotional intensity, varied energy states.
    Low depth = flat or neutral emotional profile.
    """
    start = candidate.start_time
    end = candidate.end_time

    evidence_pos: list[str] = []
    evidence_neg: list[str] = []
    signals: dict[str, float] = {}
    missing: list[str] = []

    emotion_segs = _get_emotion_segments_in_range(brain, start, end)
    emotion_layer = getattr(brain, "emotions", None)

    if not emotion_segs or emotion_layer is None:
        score = 0.5
        confidence = 0.2
        missing.append("emotion_layer")
        evidence_neg.append("Emotion layer unavailable — emotional depth estimated as neutral")
        return EvaluationDimension(
            dimension_name="emotional_depth",
            score=round(score, 4),
            confidence=round(confidence, 4),
            positive_evidence=evidence_pos,
            negative_evidence=evidence_neg,
            supporting_signals=signals,
            missing_signals=missing,
            reasoning="No emotion layer or segments available",
        )

    intensities = [s.emotional_intensity for s in emotion_segs if hasattr(s, "emotional_intensity")]
    if not intensities:
        score = 0.5
        confidence = 0.3
        evidence_neg.append("No emotional intensity values in overlapping segments")
        return EvaluationDimension(
            dimension_name="emotional_depth",
            score=round(score, 4),
            confidence=round(confidence, 4),
            positive_evidence=evidence_pos,
            negative_evidence=evidence_neg,
            supporting_signals=signals,
            missing_signals=missing,
            reasoning="No intensity data in overlapping emotion segments",
        )

    avg_intensity = sum(intensities) / len(intensities)
    max_intensity = max(intensities)
    min_intensity = min(intensities)

    signals["avg_emotional_intensity"] = round(avg_intensity, 4)
    signals["max_emotional_intensity"] = round(max_intensity, 4)
    signals["intensity_range"] = round(max_intensity - min_intensity, 4)
    signals["segment_count"] = float(len(emotion_segs))

    if avg_intensity >= 0.6:
        evidence_pos.append(f"High average emotional intensity ({avg_intensity:.2f})")
    elif avg_intensity >= 0.4:
        evidence_pos.append(f"Moderate emotional intensity ({avg_intensity:.2f})")
    else:
        evidence_neg.append(f"Low emotional intensity ({avg_intensity:.2f})")

    if max_intensity >= 0.7:
        evidence_pos.append(f"Peak emotional intensity ({max_intensity:.2f})")

    # Check for diverse energy states
    states = set()
    for s in emotion_segs:
        state = getattr(s, "dominant_energy_state", None)
        if state is not None:
            states.add(state.value if hasattr(state, "value") else str(state))
    signals["energy_state_diversity"] = float(len(states))
    if len(states) >= 2:
        evidence_pos.append(f"Multiple energy states: {', '.join(sorted(states))}")

    score = min(avg_intensity * 0.5 + max_intensity * 0.3 + min(len(states) * 0.1, 0.2), 1.0)
    confidence = min(0.4 + len(emotion_segs) * 0.08, 0.9)

    return EvaluationDimension(
        dimension_name="emotional_depth",
        score=round(score, 4),
        confidence=round(confidence, 4),
        positive_evidence=evidence_pos,
        negative_evidence=evidence_neg,
        supporting_signals=signals,
        missing_signals=missing,
        reasoning=(
            f"Avg intensity={avg_intensity:.2f}, max={max_intensity:.2f}, "
            f"{len(states)} energy state(s) in {len(emotion_segs)} segment(s)"
        ),
    )


# ═════════════════════════════════════════════════════════════════════
# 6. EMOTIONAL ARC
# ═════════════════════════════════════════════════════════════════════

def evaluate_emotional_arc(
    brain: VideoBrain,
    candidate: CandidateClip,
    config: EvaluationConfig,
) -> EvaluationDimension:
    """Assess emotional progression and change within this candidate.

    High arc score = meaningful emotional progression (rise, fall, or change).
    Low arc score = flat or no emotional change.
    """
    start = candidate.start_time
    end = candidate.end_time

    evidence_pos: list[str] = []
    evidence_neg: list[str] = []
    signals: dict[str, float] = {}
    missing: list[str] = []

    emotion_segs = _get_emotion_segments_in_range(brain, start, end)

    if len(emotion_segs) < 2:
        score = 0.5
        confidence = 0.2
        if len(emotion_segs) == 0:
            missing.append("emotion_segments")
            evidence_neg.append("No emotion segments in range")
        else:
            evidence_neg.append("Single emotion segment: no progression to measure")
        return EvaluationDimension(
            dimension_name="emotional_arc",
            score=round(score, 4),
            confidence=round(confidence, 4),
            positive_evidence=evidence_pos,
            negative_evidence=evidence_neg,
            supporting_signals=signals,
            missing_signals=missing,
            reasoning=f"{len(emotion_segs)} segment(s): insufficient for arc measurement",
        )

    intensities = [s.emotional_intensity for s in emotion_segs if hasattr(s, "emotional_intensity")]
    if len(intensities) < 2:
        score = 0.5
        confidence = 0.2
        evidence_neg.append("Insufficient intensity data for arc measurement")
        return EvaluationDimension(
            dimension_name="emotional_arc",
            score=round(score, 4),
            confidence=round(confidence, 4),
            positive_evidence=evidence_pos,
            negative_evidence=evidence_neg,
            supporting_signals=signals,
            missing_signals=missing,
            reasoning="Insufficient intensity values for progression analysis",
        )

    arc_delta = intensities[-1] - intensities[0]
    max_delta = max(abs(intensities[i] - intensities[i - 1]) for i in range(1, len(intensities)))
    abs_delta = abs(arc_delta)

    signals["arc_delta"] = round(arc_delta, 4)
    signals["max_step_delta"] = round(max_delta, 4)
    signals["abs_arc_delta"] = round(abs_delta, 4)

    if abs_delta >= 0.4:
        evidence_pos.append(f"Strong emotional arc: delta={arc_delta:.2f} ({'rising' if arc_delta > 0 else 'falling'})")
    elif abs_delta >= 0.2:
        evidence_pos.append(f"Moderate emotional change: delta={arc_delta:.2f}")
    else:
        evidence_neg.append(f"Minimal emotional change: delta={arc_delta:.2f}")

    if max_delta >= 0.3:
        evidence_pos.append(f"Sharp emotional shift detected: step delta={max_delta:.2f}")

    direction_bonus = 0.0
    if abs_delta >= 0.3:
        direction_bonus = 0.1
    if max_delta >= 0.5:
        direction_bonus += 0.1

    score = min(abs_delta * 0.6 + max_delta * 0.3 + direction_bonus, 1.0)
    confidence = min(0.4 + len(emotion_segs) * 0.06, 0.85)

    return EvaluationDimension(
        dimension_name="emotional_arc",
        score=round(score, 4),
        confidence=round(confidence, 4),
        positive_evidence=evidence_pos,
        negative_evidence=evidence_neg,
        supporting_signals=signals,
        missing_signals=missing,
        reasoning=(
            f"Arc delta={arc_delta:.2f} over {len(emotion_segs)} segments; "
            f"max step={max_delta:.2f}"
        ),
    )


# ═════════════════════════════════════════════════════════════════════
# 7. VISUAL INTEREST
# ═════════════════════════════════════════════════════════════════════

def evaluate_visual_interest(
    brain: VideoBrain,
    candidate: CandidateClip,
    config: EvaluationConfig,
) -> EvaluationDimension:
    """Assess visual variety and interest within this candidate.

    High interest = multiple scene types, scene transitions, dynamic visuals.
    Low interest = static scene, single scene type, no transitions.
    """
    start = candidate.start_time
    end = candidate.end_time

    evidence_pos: list[str] = []
    evidence_neg: list[str] = []
    signals: dict[str, float] = {}
    missing: list[str] = []

    scene_layer = getattr(brain, "scenes", None)
    scenes_in_range = _get_scenes_in_range(brain, start, end)

    if scene_layer is None or not scenes_in_range:
        score = 0.5
        confidence = 0.2
        missing.append("scene_layer")
        evidence_neg.append("Scene layer unavailable — visual interest estimated as neutral")
        return EvaluationDimension(
            dimension_name="visual_interest",
            score=round(score, 4),
            confidence=round(confidence, 4),
            positive_evidence=evidence_pos,
            negative_evidence=evidence_neg,
            supporting_signals=signals,
            missing_signals=missing,
            reasoning="No scene layer available",
        )

    # Scene type variety
    scene_types = set()
    for s in scenes_in_range:
        st = getattr(s, "scene_type", None)
        if st is not None:
            scene_types.add(st.value if hasattr(st, "value") else str(st))

    signals["scene_count"] = float(len(scenes_in_range))
    signals["scene_type_diversity"] = float(len(scene_types))

    if len(scene_types) >= 3:
        evidence_pos.append(f"High scene type diversity: {', '.join(sorted(scene_types))}")
    elif len(scene_types) >= 2:
        evidence_pos.append(f"Multiple scene types: {', '.join(sorted(scene_types))}")
    else:
        evidence_neg.append(f"Single scene type: {', '.join(sorted(scene_types)) if scene_types else 'unknown'}")

    # Scene transitions within candidate
    transitions = []
    for s in scenes_in_range:
        trans = getattr(s, "detected_transitions", [])
        transitions.extend(trans)
    signals["transition_count"] = float(len(transitions))
    if transitions:
        evidence_pos.append(f"{len(transitions)} scene transition(s) within candidate")

    # Visual complexity
    avg_complexity = 0.0
    complexity_values = [getattr(s, "visual_complexity", 0.5) for s in scenes_in_range if hasattr(s, "visual_complexity")]
    if complexity_values:
        avg_complexity = sum(complexity_values) / len(complexity_values)
        signals["avg_visual_complexity"] = round(avg_complexity, 4)
        if avg_complexity >= 0.6:
            evidence_pos.append(f"High visual complexity ({avg_complexity:.2f})")

    # Also check for scene changes from structure layer
    structure = getattr(brain, "structure", None)
    boundary_count = 0
    if structure:
        segs = getattr(structure, "segments", [])
        boundary_count = sum(1 for s in segs if start < s.start < end)
    signals["structural_boundaries"] = float(boundary_count)

    type_bonus = min(len(scene_types) * 0.15, 0.4)
    transition_bonus = min(len(transitions) * 0.08, 0.2)
    complexity_bonus = avg_complexity * 0.2
    boundary_bonus = min(boundary_count * 0.05, 0.15)

    score = min(0.3 + type_bonus + transition_bonus + complexity_bonus + boundary_bonus, 1.0)
    confidence = min(0.4 + len(scenes_in_range) * 0.08, 0.85)

    return EvaluationDimension(
        dimension_name="visual_interest",
        score=round(score, 4),
        confidence=round(confidence, 4),
        positive_evidence=evidence_pos,
        negative_evidence=evidence_neg,
        supporting_signals=signals,
        missing_signals=missing,
        reasoning=(
            f"{len(scenes_in_range)} scene(s), {len(scene_types)} type(s), "
            f"{len(transitions)} transition(s), complexity={avg_complexity:.2f}"
        ),
    )


# ═════════════════════════════════════════════════════════════════════
# 8. CONTENT DENSITY
# ═════════════════════════════════════════════════════════════════════

def evaluate_content_density(
    brain: VideoBrain,
    candidate: CandidateClip,
    config: EvaluationConfig,
) -> EvaluationDimension:
    """Assess information density within this candidate.

    High density = many words per second, rich transcript content.
    Low density = sparse speech, long pauses, little content.
    """
    start = candidate.start_time
    end = candidate.end_time
    duration = end - start

    evidence_pos: list[str] = []
    evidence_neg: list[str] = []
    signals: dict[str, float] = {}
    missing: list[str] = []

    if duration <= 0:
        return EvaluationDimension(
            dimension_name="content_density",
            score=0.0,
            confidence=0.0,
            negative_evidence=["Zero-duration candidate"],
            reasoning="Candidate has no duration",
        )

    transcript = getattr(brain, "transcript", None)
    if transcript is None:
        score = 0.5
        confidence = 0.2
        missing.append("transcript_layer")
        evidence_neg.append("Transcript unavailable — density estimated as neutral")
        return EvaluationDimension(
            dimension_name="content_density",
            score=round(score, 4),
            confidence=round(confidence, 4),
            positive_evidence=evidence_pos,
            negative_evidence=evidence_neg,
            supporting_signals=signals,
            missing_signals=missing,
            reasoning="No transcript layer available",
        )

    word_count = _get_transcript_word_count(brain, start, end)
    words_per_second = word_count / duration if duration > 0 else 0

    signals["word_count"] = float(word_count)
    signals["words_per_second"] = round(words_per_second, 4)
    signals["duration"] = round(duration, 4)

    # Typical speaking rate: ~2.5-4.0 words/second
    if words_per_second >= 3.0:
        evidence_pos.append(f"High content density: {words_per_second:.1f} words/sec")
        score = 0.9
    elif words_per_second >= 2.0:
        evidence_pos.append(f"Good content density: {words_per_second:.1f} words/sec")
        score = 0.7
    elif words_per_second >= 1.0:
        evidence_neg.append(f"Moderate content density: {words_per_second:.1f} words/sec")
        score = 0.5
    else:
        evidence_neg.append(f"Low content density: {words_per_second:.1f} words/sec")
        score = 0.3

    # Check if candidate has any transcript content
    if word_count == 0:
        evidence_neg.append("No transcript words in candidate range")

    # Feature layer fallback for silence ratio. Only consume a layer whose
    # producer explicitly marked the analysis as completed/partial; a
    # transcription-seed or failed layer is not a measured zero.
    features = getattr(brain, "features", None)
    if features is not None and getattr(
        features, "has_usable_analysis", False
    ):
        silence_ratio = getattr(features, "silence_ratio", None)
        if silence_ratio is not None:
            signals["silence_ratio"] = round(silence_ratio, 4)
            if silence_ratio > 0.5:
                evidence_neg.append(f"High silence ratio ({silence_ratio:.2f}) suggests sparse content")

    confidence = min(0.5 + words_per_second * 0.1, 0.9)

    return EvaluationDimension(
        dimension_name="content_density",
        score=round(score, 4),
        confidence=round(confidence, 4),
        positive_evidence=evidence_pos,
        negative_evidence=evidence_neg,
        supporting_signals=signals,
        missing_signals=missing,
        reasoning=(
            f"{word_count} words over {duration:.1f}s = {words_per_second:.2f} words/sec"
        ),
    )


# ═════════════════════════════════════════════════════════════════════
# 9. BOUNDARY QUALITY
# ═════════════════════════════════════════════════════════════════════

def evaluate_boundary_quality(
    brain: VideoBrain,
    candidate: CandidateClip,
    config: EvaluationConfig,
) -> EvaluationDimension:
    """Assess how well candidate boundaries align with natural video boundaries.

    High quality = start/end align with segment, story beat, scene, or
    topic boundaries. Low quality = boundaries cut through important content.

    Considers multiple signal types and rewards alignment with any of them.
    """
    start = candidate.start_time
    end = candidate.end_time

    evidence_pos: list[str] = []
    evidence_neg: list[str] = []
    signals: dict[str, float] = {}
    missing: list[str] = []

    alignment_sources: list[tuple[str, list[float]]] = []

    # 1. Story beat boundaries
    story = getattr(brain, "story", None)
    if story and getattr(story, "beats", []):
        beat_boundaries = set()
        for b in story.beats:
            beat_boundaries.add(b.start)
            beat_boundaries.add(b.end)
        alignment_sources.append(("story_beat", sorted(beat_boundaries)))
    else:
        missing.append("story_beat_boundaries")

    # 2. Scene boundaries (from structure layer)
    structure = getattr(brain, "structure", None)
    if structure and getattr(structure, "segments", []):
        seg_boundaries = set()
        for s in structure.segments:
            seg_boundaries.add(s.start)
            seg_boundaries.add(s.end)
        alignment_sources.append(("structure_segment", sorted(seg_boundaries)))
    else:
        missing.append("structure_segment_boundaries")

    # 3. Segment boundaries
    seg_layer = getattr(brain, "segments", None)
    if seg_layer and getattr(seg_layer, "boundaries", []):
        seg_bounds = sorted(set(b.time for b in seg_layer.boundaries))
        alignment_sources.append(("segment_boundary", seg_bounds))
    else:
        missing.append("segment_boundaries")

    # 4. Topic boundaries
    topic_layer = getattr(brain, "topics", None)
    if topic_layer and getattr(topic_layer, "topics", []):
        topic_bounds = set()
        for t in topic_layer.topics:
            tr = getattr(t, "time_range", None)
            if tr is not None:
                topic_bounds.add(tr.start)
                topic_bounds.add(tr.end)
            else:
                topic_bounds.add(getattr(t, "start", 0.0))
                topic_bounds.add(getattr(t, "end", 0.0))
        alignment_sources.append(("topic", sorted(topic_bounds)))
    else:
        missing.append("topic_boundaries")

    if not alignment_sources:
        score = 0.5
        confidence = 0.2
        evidence_neg.append("No boundary data available — quality estimated as neutral")
        return EvaluationDimension(
            dimension_name="boundary_quality",
            score=round(score, 4),
            confidence=round(confidence, 4),
            positive_evidence=evidence_pos,
            negative_evidence=evidence_neg,
            supporting_signals=signals,
            missing_signals=missing,
            reasoning="No boundary alignment sources available",
        )

    # Check alignment for start and end against all sources
    total_checks = 0
    aligned_checks = 0
    tolerance = 0.5  # seconds

    for source_name, boundaries in alignment_sources:
        start_aligned = any(abs(b - start) <= tolerance for b in boundaries)
        end_aligned = any(abs(b - end) <= tolerance for b in boundaries)

        if start_aligned:
            evidence_pos.append(f"Start aligns with {source_name} boundary")
            aligned_checks += 1
        total_checks += 1

        if end_aligned:
            evidence_pos.append(f"End aligns with {source_name} boundary")
            aligned_checks += 1
        total_checks += 1

        signals[f"{source_name}_start_aligned"] = 1.0 if start_aligned else 0.0
        signals[f"{source_name}_end_aligned"] = 1.0 if end_aligned else 0.0

    signals["total_alignment_checks"] = float(total_checks)
    signals["aligned_checks"] = float(aligned_checks)

    if total_checks > 0:
        alignment_ratio = aligned_checks / total_checks
    else:
        alignment_ratio = 0.0

    if alignment_ratio >= 0.75:
        evidence_pos.append(f"Strong boundary alignment ({alignment_ratio:.0%})")
    elif alignment_ratio >= 0.5:
        evidence_pos.append(f"Moderate boundary alignment ({alignment_ratio:.0%})")
    else:
        evidence_neg.append(f"Weak boundary alignment ({alignment_ratio:.0%})")

    score = min(alignment_ratio * 0.7 + min(len(alignment_sources) * 0.05, 0.2), 1.0)
    confidence = min(0.3 + len(alignment_sources) * 0.12, 0.85)

    return EvaluationDimension(
        dimension_name="boundary_quality",
        score=round(score, 4),
        confidence=round(confidence, 4),
        positive_evidence=evidence_pos,
        negative_evidence=evidence_neg,
        supporting_signals=signals,
        missing_signals=missing,
        reasoning=(
            f"Alignment: {aligned_checks}/{total_checks} boundary pairs "
            f"({alignment_ratio:.0%}) across {len(alignment_sources)} source(s)"
        ),
    )


# ═════════════════════════════════════════════════════════════════════
# 10. SELF-CONTAINMENT
# ═════════════════════════════════════════════════════════════════════

def evaluate_self_containment(
    brain: VideoBrain,
    candidate: CandidateClip,
    config: EvaluationConfig,
) -> EvaluationDimension:
    """Assess whether this candidate can stand alone without context.

    High containment = starts at a natural beginning, ends at a natural
    end, covers complete narrative/topic units.
    Low containment = mid-conversation cut, references outside content,
    depends on preceding/following context.
    """
    start = candidate.start_time
    end = candidate.end_time

    evidence_pos: list[str] = []
    evidence_neg: list[str] = []
    signals: dict[str, float] = {}
    missing: list[str] = []

    containment_score = 0.5
    confidence = 0.3

    # 1. Check if start is at video beginning (high containment)
    if start <= 0.5:
        evidence_pos.append("Starts at video beginning — fully self-contained")
        containment_score += 0.2

    # 2. Check if end is at video end (high containment)
    meta = getattr(brain, "metadata", None)
    video_duration = getattr(meta, "duration_seconds", None) if meta else None
    if video_duration and abs(end - video_duration) <= 0.5:
        evidence_pos.append("Ends at video end — fully self-contained")
        containment_score += 0.2
    signals["video_duration"] = video_duration or 0.0

    # 3. Check boundary alignment (from boundary quality signals)
    story = getattr(brain, "story", None)
    if story and getattr(story, "beats", []):
        beat_boundaries = set()
        for b in story.beats:
            beat_boundaries.add(b.start)
            beat_boundaries.add(b.end)
        start_aligned = any(abs(b - start) <= 0.5 for b in beat_boundaries)
        end_aligned = any(abs(b - end) <= 0.5 for b in beat_boundaries)
        if start_aligned:
            evidence_pos.append("Start aligns with story beat boundary")
            containment_score += 0.1
        if end_aligned:
            evidence_pos.append("End aligns with story beat boundary")
            containment_score += 0.1
        if not start_aligned:
            evidence_neg.append("Start does not align with story beat boundary — may begin mid-narrative")
        if not end_aligned:
            evidence_neg.append("End does not align with story beat boundary — may end mid-narrative")
    else:
        missing.append("story_beat_boundaries")

    # 4. Check topic boundaries
    topic_layer = getattr(brain, "topics", None)
    if topic_layer and getattr(topic_layer, "topics", []):
        topic_starts = set()
        topic_ends = set()
        for t in topic_layer.topics:
            tr = getattr(t, "time_range", None)
            if tr is not None:
                topic_starts.add(tr.start)
                topic_ends.add(tr.end)
            else:
                topic_starts.add(getattr(t, "start", 0.0))
                topic_ends.add(getattr(t, "end", 0.0))
        start_aligned = any(abs(b - start) <= 0.5 for b in topic_starts)
        end_aligned = any(abs(b - end) <= 0.5 for b in topic_ends)
        if start_aligned:
            evidence_pos.append("Start aligns with topic boundary")
            containment_score += 0.1
        if end_aligned:
            evidence_pos.append("End aligns with topic boundary")
            containment_score += 0.1

    # 5. Referenced story beats — does candidate fully contain them?
    if story and candidate.referenced_story_beat_ids:
        beats = {b.story_beat_id: b for b in story.beats}
        partially_referenced = 0
        fully_referenced = 0
        for bid in candidate.referenced_story_beat_ids:
            beat = beats.get(bid)
            if beat:
                if beat.start >= start - 0.5 and beat.end <= end + 0.5:
                    fully_referenced += 1
                else:
                    partially_referenced += 1
        if fully_referenced > partially_referenced:
            evidence_pos.append(f"Fully contains {fully_referenced} referenced story beat(s)")
            containment_score += 0.1
        if partially_referenced > fully_referenced:
            evidence_neg.append(f"Partially contains {partially_referenced} story beat(s) — contextual dependency")

    signals["containment_score_raw"] = round(containment_score, 4)
    score = min(containment_score, 1.0)
    confidence = min(0.3 + sum(1 for m in missing if False) * 0.05, 0.8)
    confidence = max(confidence, 0.3)

    return EvaluationDimension(
        dimension_name="self_containment",
        score=round(score, 4),
        confidence=round(confidence, 4),
        positive_evidence=evidence_pos,
        negative_evidence=evidence_neg,
        supporting_signals=signals,
        missing_signals=missing,
        reasoning=(
            f"Start={'aligned' if containment_score > 0.6 else 'misaligned'}, "
            f"end={'aligned' if containment_score > 0.6 else 'misaligned'}, "
            f"containment score={containment_score:.2f}"
        ),
    )


# ═════════════════════════════════════════════════════════════════════
# 11. EVALUATION CONFIDENCE
# ═════════════════════════════════════════════════════════════════════

def evaluate_confidence(
    brain: VideoBrain,
    candidate: CandidateClip,
    config: EvaluationConfig,
    dimension_scores: dict[str, float] | None = None,
    dimension_confidences: dict[str, float] | None = None,
) -> EvaluationDimension:
    """Assess overall confidence in the evaluation of this candidate.

    High confidence = many layers available, consistent signals,
    high-quality candidate metadata.
    Low confidence = few layers, missing signals, sparse metadata.

    This dimension evaluates the EVALUATION itself, not the candidate.
    """
    evidence_pos: list[str] = []
    evidence_neg: list[str] = []
    signals: dict[str, float] = {}
    missing: list[str] = []

    available_layers = _count_unique_layers(brain)
    signals["available_layers_count"] = float(len(available_layers))

    if available_layers:
        evidence_pos.append(f"{len(available_layers)} intelligence layer(s) available: {', '.join(available_layers)}")

    # Check what the candidate provides
    has_story_refs = len(candidate.referenced_story_beat_ids) > 0
    has_topic_refs = len(candidate.referenced_topic_ids) > 0
    has_speaker_refs = len(candidate.referenced_speaker_ids) > 0
    has_scene_refs = len(candidate.referenced_scene_ids) > 0
    has_emotion_refs = len(candidate.referenced_emotion_segment_ids) > 0

    signals["has_story_refs"] = 1.0 if has_story_refs else 0.0
    signals["has_topic_refs"] = 1.0 if has_topic_refs else 0.0
    signals["has_speaker_refs"] = 1.0 if has_speaker_refs else 0.0
    signals["has_scene_refs"] = 1.0 if has_scene_refs else 0.0
    signals["has_emotion_refs"] = 1.0 if has_emotion_refs else 0.0

    ref_count = sum([has_story_refs, has_topic_refs, has_speaker_refs, has_scene_refs, has_emotion_refs])
    if ref_count >= 3:
        evidence_pos.append(f"Candidate references {ref_count}/5 intelligence types")
    elif ref_count <= 1:
        evidence_neg.append(f"Candidate references only {ref_count}/5 intelligence types — limited evaluation data")
        missing.append("candidate_references")

    # Use generation confidence as a baseline signal
    gen_conf = candidate.generation_confidence
    signals["generation_confidence"] = gen_conf

    # Layer coverage
    all_possible_layers = {"story", "emotion", "topic", "speaker", "scene", "segment", "transcript"}
    missing_layers = all_possible_layers - set(available_layers)
    if missing_layers:
        for ml in sorted(missing_layers):
            missing.append(f"{ml}_layer")

    # Compute confidence from signals
    layer_score = len(available_layers) / len(all_possible_layers)
    ref_score = ref_count / 5.0
    gen_conf_score = gen_conf * 0.5 + 0.2  # map 0-1 to 0.2-0.7

    # If dimension scores are provided, use their average confidence
    avg_dim_conf = 0.5
    if dimension_confidences and len(dimension_confidences) > 0:
        avg_dim_conf = sum(dimension_confidences.values()) / len(dimension_confidences)
        signals["avg_dimension_confidence"] = round(avg_dim_conf, 4)

    score = min(layer_score * 0.3 + ref_score * 0.2 + gen_conf_score * 0.2 + avg_dim_conf * 0.3, 1.0)
    confidence = score  # self-referential but honest

    return EvaluationDimension(
        dimension_name="evaluation_confidence",
        score=round(score, 4),
        confidence=round(score, 4),
        positive_evidence=evidence_pos,
        negative_evidence=evidence_neg,
        supporting_signals=signals,
        missing_signals=missing,
        reasoning=(
            f"{len(available_layers)}/{len(all_possible_layers)} layers, "
            f"{ref_count}/5 reference types, "
            f"gen_confidence={gen_conf:.2f}, "
            f"avg_dim_confidence={avg_dim_conf:.2f}"
        ),
    )
