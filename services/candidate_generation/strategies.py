"""
services/candidate_generation/strategies.py

Independent candidate generation strategies.

Each strategy is a standalone function that:
  1. Reads signals from the VideoBrain
  2. Applies deterministic rules to identify candidate moments
  3. Returns a list of CandidateClip objects

Strategies are independently replaceable — future ML models can
replace individual strategies without affecting others.

Design:
  - Every strategy accepts (brain, config, video_id) and returns list[CandidateClip]
  - Strategies gracefully degrade when their required signals are missing
  - Strategies are stateless — all configuration is in GenerationConfig
  - No strategy performs ranking, scoring, or quality assessment
"""

from __future__ import annotations

import hashlib
import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from services.video_intelligence_graph.models import VideoBrain

from services.story_intelligence.models import StoryPhase, NarrativeTransitionType
from services.scene_intelligence.models import SceneType
from services.speaker_intelligence.models import SpeakerRole
from services.emotion_intelligence.models import EnergyState

from .models import CandidateClip, GenerationConfig, GenerationStrategyType

logger = logging.getLogger(__name__)

_candidate_counter: dict[str, int] = {}
_MAX_ID_LENGTH = 64  # production clip_id column

def _next_id(video_id: str, strategy: str) -> str:
    key = f"{video_id}_{strategy}"
    _candidate_counter[key] = _candidate_counter.get(key, 0) + 1
    candidate_id = f"{video_id}_cg_{strategy}_{_candidate_counter[key]}"
    if len(candidate_id) > _MAX_ID_LENGTH:
        # Upload IDs are 32 hex and URL IDs 64 hex; the clip_id column holds 64.
        digest = hashlib.sha1(f"{video_id}|{strategy}".encode()).hexdigest()[:24]
        candidate_id = f"cg_{digest}_{_candidate_counter[key]}"
    return candidate_id

def _reset_counter(video_id: str) -> None:
    global _candidate_counter
    _candidate_counter = {k: v for k, v in _candidate_counter.items() if not k.startswith(video_id)}

def _clip(
    video_id: str,
    start: float,
    end: float,
    strategy: GenerationStrategyType,
    reason: str,
    confidence: float = 0.5,
    segment_ids: list[str] | None = None,
    story_beat_ids: list[str] | None = None,
    topic_ids: list[str] | None = None,
    speaker_ids: list[str] | None = None,
    scene_ids: list[str] | None = None,
    emotion_segment_ids: list[str] | None = None,
    evidence: dict[str, Any] | None = None,
) -> CandidateClip:
    return CandidateClip(
        candidate_id=_next_id(video_id, strategy.value),
        video_id=video_id,
        start_time=round(start, 4),
        end_time=round(end, 4),
        referenced_segment_ids=segment_ids or [],
        referenced_story_beat_ids=story_beat_ids or [],
        referenced_topic_ids=topic_ids or [],
        referenced_speaker_ids=speaker_ids or [],
        referenced_scene_ids=scene_ids or [],
        referenced_emotion_segment_ids=emotion_segment_ids or [],
        generation_strategies_used=[strategy.value],
        generation_reason=reason,
        supporting_evidence=evidence or {},
        generation_confidence=round(confidence, 4),
    )


# ── Helper: get segment times ────────────────────────────────────────

def _get_seg_times(seg: object) -> tuple[float, float]:
    tr = getattr(seg, "time_range", None)
    if tr is not None:
        return tr.start, tr.end
    return getattr(seg, "start", 0.0), getattr(seg, "end", 0.0)

def _get_seg_id(seg: object) -> str:
    return getattr(seg, "segment_id", "")


# ═════════════════════════════════════════════════════════════════════
# 1. STORY STRATEGY
# ═════════════════════════════════════════════════════════════════════

def generate_story_candidates(
    brain: VideoBrain,
    config: GenerationConfig,
    video_id: str,
) -> list[CandidateClip]:
    """Generate candidates from narrative structure (story beats + transitions)."""
    candidates: list[CandidateClip] = []
    story = getattr(brain, "story", None)
    if story is None:
        return candidates

    beats = getattr(story, "beats", [])
    if not beats:
        return candidates

    transitions = getattr(story, "transitions", [])

    max_per = config.max_candidates_per_strategy
    importance_threshold = config.story_importance_threshold

    # ── Hook candidates ──────────────────────────────────────────
    hook_beats = [b for b in beats if b.narrative_phase == StoryPhase.HOOK]
    for beat in hook_beats[:max_per // 5]:
        candidates.append(_clip(
            video_id, beat.start, beat.end,
            GenerationStrategyType.STORY_HOOK,
            f"Hook: {beat.narrative_phase.value} beat at {beat.start:.1f}s (importance={beat.importance:.2f})",
            confidence=min(0.5 + beat.importance * 0.4, 0.9),
            segment_ids=beat.segment_ids,
            story_beat_ids=[beat.story_beat_id],
            topic_ids=beat.topic_ids,
            speaker_ids=beat.speaker_ids,
            scene_ids=beat.scene_ids,
            evidence={
                "narrative_phase": beat.narrative_phase.value,
                "importance": beat.importance,
                "beat_index": beat.beat_index,
            },
        ))

    # ── Climax candidates ─────────────────────────────────────────
    climax_beats = [b for b in beats if b.narrative_phase == StoryPhase.CLIMAX]
    for beat in climax_beats[:max_per // 5]:
        candidates.append(_clip(
            video_id, beat.start, beat.end,
            GenerationStrategyType.STORY_CLIMAX,
            f"Climax: peak narrative beat at {beat.start:.1f}s (importance={beat.importance:.2f})",
            confidence=min(0.6 + beat.importance * 0.3, 0.95),
            segment_ids=beat.segment_ids,
            story_beat_ids=[beat.story_beat_id],
            topic_ids=beat.topic_ids,
            speaker_ids=beat.speaker_ids,
            scene_ids=beat.scene_ids,
            evidence={
                "narrative_phase": beat.narrative_phase.value,
                "importance": beat.importance,
                "beat_index": beat.beat_index,
            },
        ))

    # ── Revelation candidates (from transitions) ──────────────────
    revelation_transitions = [
        t for t in transitions
        if NarrativeTransitionType.REVELATION in t.transition_types
    ]
    for trans in revelation_transitions[:max_per // 5]:
        from_beat = beats[trans.from_beat_index] if trans.from_beat_index < len(beats) else None
        to_beat = beats[trans.to_beat_index] if trans.to_beat_index < len(beats) else None
        if from_beat and to_beat:
            start = from_beat.start
            end = to_beat.end
            candidates.append(_clip(
                video_id, start, end,
                GenerationStrategyType.STORY_REVELATION,
                f"Revelation: topic+emotion+scene shift at beat {trans.from_beat_index}→{trans.to_beat_index}",
                confidence=min(0.5 + trans.transition_strength * 0.3, 0.85),
                story_beat_ids=[from_beat.story_beat_id, to_beat.story_beat_id],
                segment_ids=list(set(from_beat.segment_ids + to_beat.segment_ids)),
                topic_ids=list(set(from_beat.topic_ids + to_beat.topic_ids)),
                speaker_ids=list(set(from_beat.speaker_ids + to_beat.speaker_ids)),
                scene_ids=list(set(from_beat.scene_ids + to_beat.scene_ids)),
                evidence={
                    "transition_types": [t.value for t in trans.transition_types],
                    "transition_strength": trans.transition_strength,
                    "from_beat_index": trans.from_beat_index,
                    "to_beat_index": trans.to_beat_index,
                },
            ))

    # ── Resolution candidates ─────────────────────────────────────
    resolution_beats = [b for b in beats if b.narrative_phase == StoryPhase.RESOLUTION]
    for beat in resolution_beats[:max_per // 5]:
        candidates.append(_clip(
            video_id, beat.start, beat.end,
            GenerationStrategyType.STORY_RESOLUTION,
            f"Resolution: narrative resolution at {beat.start:.1f}s",
            confidence=min(0.4 + beat.importance * 0.3, 0.7),
            segment_ids=beat.segment_ids,
            story_beat_ids=[beat.story_beat_id],
            topic_ids=beat.topic_ids,
            speaker_ids=beat.speaker_ids,
            scene_ids=beat.scene_ids,
            evidence={
                "narrative_phase": beat.narrative_phase.value,
                "importance": beat.importance,
            },
        ))

    # ── Turning point candidates (high-importance transitions) ────
    strong_transitions = [
        t for t in transitions
        if t.transition_strength >= 0.5
        and NarrativeTransitionType.REVELATION not in t.transition_types
    ]
    for trans in strong_transitions[:max_per // 5]:
        from_beat = beats[trans.from_beat_index] if trans.from_beat_index < len(beats) else None
        to_beat = beats[trans.to_beat_index] if trans.to_beat_index < len(beats) else None
        if from_beat and to_beat:
            start = from_beat.start
            end = to_beat.end
            candidates.append(_clip(
                video_id, start, end,
                GenerationStrategyType.STORY_TURNING_POINT,
                f"Turning point: strong transition at beat {trans.from_beat_index}→{trans.to_beat_index}",
                confidence=min(0.4 + trans.transition_strength * 0.3, 0.8),
                story_beat_ids=[from_beat.story_beat_id, to_beat.story_beat_id],
                segment_ids=list(set(from_beat.segment_ids + to_beat.segment_ids)),
                evidence={
                    "transition_types": [t.value for t in trans.transition_types],
                    "transition_strength": trans.transition_strength,
                },
            ))

    return candidates[:max_per]


# ═════════════════════════════════════════════════════════════════════
# 2. EMOTION STRATEGY
# ═════════════════════════════════════════════════════════════════════

def generate_emotion_candidates(
    brain: VideoBrain,
    config: GenerationConfig,
    video_id: str,
) -> list[CandidateClip]:
    """Generate candidates from emotional energy signals."""
    candidates: list[CandidateClip] = []
    emotion = getattr(brain, "emotions", None)
    # Emotion segments are optional: audio events alone (laughter, applause)
    # are still valid emotional signals for a short clip.
    segments = getattr(emotion, "segments", []) if emotion is not None else []
    features = getattr(brain, "features", None)
    if features is not None and getattr(
        features, "has_usable_analysis", False
    ):
        audio_events = getattr(features, "audio_events", [])
    else:
        audio_events = []

    max_per = config.max_candidates_per_strategy
    intensity_threshold = config.emotion_intensity_threshold

    # Audio events are useful even when the emotion layer is empty (for
    # example a short clip with laughter but no scored emotion segments).
    if not segments:
        for event in audio_events:
            etype = getattr(event, "event_type", "")
            e_start = getattr(event, "start", 0.0)
            e_end = getattr(event, "end", 0.0)
            e_conf = getattr(event, "confidence", 0.5)
            if etype == "applause":
                candidates.append(_clip(
                    video_id, e_start, e_end,
                    GenerationStrategyType.EMOTION_CELEBRATION,
                    f"Celebration: applause at {e_start:.1f}s",
                    confidence=min(0.5 + e_conf * 0.3, 0.8),
                    evidence={"audio_event": "applause", "confidence": e_conf},
                ))
            elif etype == "laughter":
                candidates.append(_clip(
                    video_id, e_start, e_end,
                    GenerationStrategyType.EMOTION_LAUGHTER,
                    f"Laughter at {e_start:.1f}s",
                    confidence=min(0.4 + e_conf * 0.3, 0.75),
                    evidence={"audio_event": "laughter", "confidence": e_conf},
                ))
        return candidates[:max_per]

    # ── Emotion peak candidates (local maxima) ────────────────────
    for i in range(1, len(segments) - 1):
        prev_int = getattr(segments[i - 1], "emotional_intensity", 0.0)
        curr_int = getattr(segments[i], "emotional_intensity", 0.0)
        next_int = getattr(segments[i + 1], "emotional_intensity", 0.0)
        if curr_int > prev_int and curr_int > next_int and curr_int >= intensity_threshold:
            seg = segments[i]
            s = getattr(seg, "start", 0.0)
            e = getattr(seg, "end", 0.0)
            sid = getattr(seg, "segment_id", "")
            esid = getattr(seg, "emotion_segment_id", "")
            candidates.append(_clip(
                video_id, s, e,
                GenerationStrategyType.EMOTION_PEAK,
                f"Emotion peak: intensity={curr_int:.2f} at {s:.1f}s",
                confidence=min(0.4 + curr_int * 0.4, 0.85),
                segment_ids=[sid] if sid else [],
                emotion_segment_ids=[esid] if esid else [],
                speaker_ids=getattr(seg, "speaker_ids", []),
                evidence={
                    "emotional_intensity": curr_int,
                    "prev_intensity": prev_int,
                    "next_intensity": next_int,
                    "energy_state": getattr(seg, "dominant_energy_state", "unknown"),
                },
            ))
        if len(candidates) >= max_per // 4:
            break

    # ── Rapid emotion change candidates ───────────────────────────
    for i in range(1, len(segments)):
        prev_int = getattr(segments[i - 1], "emotional_intensity", 0.0)
        curr_int = getattr(segments[i], "emotional_intensity", 0.0)
        delta = abs(curr_int - prev_int)
        if delta >= 0.25:
            seg = segments[i]
            s = getattr(seg, "start", 0.0)
            e = getattr(seg, "end", 0.0)
            sid = getattr(seg, "segment_id", "")
            esid = getattr(seg, "emotion_segment_id", "")
            candidates.append(_clip(
                video_id, s, e,
                GenerationStrategyType.EMOTION_RAPID_CHANGE,
                f"Rapid emotion change: delta={delta:.2f} at {s:.1f}s",
                confidence=min(0.3 + delta * 0.6, 0.8),
                segment_ids=[sid] if sid else [],
                emotion_segment_ids=[esid] if esid else [],
                evidence={
                    "emotion_delta": delta,
                    "prev_intensity": prev_int,
                    "curr_intensity": curr_int,
                    "direction": "up" if curr_int > prev_int else "down",
                },
            ))
        if len([c for c in candidates if GenerationStrategyType.EMOTION_RAPID_CHANGE.value in c.generation_strategies_used]) >= max_per // 5:
            break

    # ── Audio event candidates (celebration, laughter, suspense) ─
    for event in audio_events:
        etype = getattr(event, "event_type", "")
        e_start = getattr(event, "start", 0.0)
        e_end = getattr(event, "end", 0.0)
        e_conf = getattr(event, "confidence", 0.5)

        if etype == "applause":
            candidates.append(_clip(
                video_id, e_start, e_end,
                GenerationStrategyType.EMOTION_CELEBRATION,
                f"Celebration: applause at {e_start:.1f}s",
                confidence=min(0.5 + e_conf * 0.3, 0.8),
                evidence={"audio_event": "applause", "confidence": e_conf},
            ))
        elif etype == "laughter":
            candidates.append(_clip(
                video_id, e_start, e_end,
                GenerationStrategyType.EMOTION_LAUGHTER,
                f"Laughter at {e_start:.1f}s",
                confidence=min(0.4 + e_conf * 0.3, 0.75),
                evidence={"audio_event": "laughter", "confidence": e_conf},
            ))

    # ── Suspense candidates ───────────────────────────────────────
    for seg in segments:
        state = getattr(seg, "dominant_energy_state", None)
        if state == EnergyState.SUSPENSEFUL:
            s = getattr(seg, "start", 0.0)
            e = getattr(seg, "end", 0.0)
            sid = getattr(seg, "segment_id", "")
            esid = getattr(seg, "emotion_segment_id", "")
            intensity = getattr(seg, "emotional_intensity", 0.0)
            candidates.append(_clip(
                video_id, s, e,
                GenerationStrategyType.EMOTION_SUSPENSE,
                f"Suspense: suspenseful segment at {s:.1f}s",
                confidence=min(0.3 + intensity * 0.4, 0.75),
                segment_ids=[sid] if sid else [],
                emotion_segment_ids=[esid] if esid else [],
                evidence={
                    "energy_state": "suspenseful",
                    "emotional_intensity": intensity,
                },
            ))

    return candidates[:max_per]


# ═════════════════════════════════════════════════════════════════════
# 3. TOPIC STRATEGY
# ═════════════════════════════════════════════════════════════════════

def generate_topic_candidates(
    brain: VideoBrain,
    config: GenerationConfig,
    video_id: str,
) -> list[CandidateClip]:
    """Generate candidates from topic structure."""
    candidates: list[CandidateClip] = []
    topic = getattr(brain, "topics", None)
    segments = getattr(brain, "segments", None)
    story = getattr(brain, "story", None)

    max_per = config.max_candidates_per_strategy

    # ── Topic change candidates ───────────────────────────────────
    if story:
        transitions = getattr(story, "transitions", [])
        beats = getattr(story, "beats", [])
        topic_shift_transitions = [
            t for t in transitions
            if NarrativeTransitionType.TOPIC_SHIFT in t.transition_types
        ]
        for trans in topic_shift_transitions[:max_per // 4]:
            from_beat = beats[trans.from_beat_index] if trans.from_beat_index < len(beats) else None
            to_beat = beats[trans.to_beat_index] if trans.to_beat_index < len(beats) else None
            if from_beat and to_beat:
                candidates.append(_clip(
                    video_id, from_beat.start, to_beat.end,
                    GenerationStrategyType.TOPIC_CHANGE,
                    f"Topic change at beat {trans.from_beat_index}→{trans.to_beat_index}",
                    confidence=0.5,
                    story_beat_ids=[from_beat.story_beat_id, to_beat.story_beat_id],
                    topic_ids=list(set(from_beat.topic_ids + to_beat.topic_ids)),
                    segment_ids=list(set(from_beat.segment_ids + to_beat.segment_ids)),
                    evidence={
                        "transition_types": [t.value for t in trans.transition_types],
                    },
                ))

    # ── High-value explanation candidates ─────────────────────────
    if story:
        demo_beats = [b for b in story.beats
                      if b.narrative_phase == StoryPhase.DEMONSTRATION
                      and b.importance >= config.story_importance_threshold]
        for beat in demo_beats[:max_per // 4]:
            candidates.append(_clip(
                video_id, beat.start, beat.end,
                GenerationStrategyType.TOPIC_HIGH_VALUE_EXPLANATION,
                f"High-value explanation at {beat.start:.1f}s (importance={beat.importance:.2f})",
                confidence=min(0.3 + beat.importance * 0.4, 0.75),
                segment_ids=beat.segment_ids,
                story_beat_ids=[beat.story_beat_id],
                topic_ids=beat.topic_ids,
                evidence={
                    "narrative_phase": beat.narrative_phase.value,
                    "importance": beat.importance,
                },
            ))

    # ── Long coherent explanation candidates ──────────────────────
    if story:
        context_beats = [
            b for b in story.beats
            if b.narrative_phase in (StoryPhase.CONTEXT, StoryPhase.DEMONSTRATION)
            and b.duration >= 20.0
        ]
        for beat in context_beats[:max_per // 4]:
            candidates.append(_clip(
                video_id, beat.start, beat.end,
                GenerationStrategyType.TOPIC_LONG_EXPLANATION,
                f"Long explanation: {beat.duration:.0f}s at {beat.start:.1f}s",
                confidence=min(0.3 + min(beat.duration / 60.0, 1.0) * 0.3, 0.7),
                segment_ids=beat.segment_ids,
                story_beat_ids=[beat.story_beat_id],
                topic_ids=beat.topic_ids,
                evidence={
                    "duration": beat.duration,
                    "narrative_phase": beat.narrative_phase.value,
                },
            ))

    # ── Q&A pair candidates (speaker transitions in Q&A context) ─
    if topic:
        speaker_layer = getattr(brain, "speakers", None)
        if speaker_layer:
            profiles = getattr(speaker_layer, "speakers", [])
            # Find segments where interviewer/interviewee exchange occurs
            interviewer_turns = []
            interviewee_turns = []
            for sp in profiles:
                role = getattr(sp, "role", None)
                if role == SpeakerRole.INTERVIEWER:
                    interviewer_turns.extend(getattr(sp, "turns", []))
                elif role == SpeakerRole.INTERVIEWEE:
                    interviewee_turns.extend(getattr(sp, "turns", []))

            for i_turn in interviewer_turns[:max_per // 4]:
                i_start = getattr(i_turn, "start", 0.0)
                i_end = getattr(i_turn, "end", 0.0)
                for e_turn in interviewee_turns:
                    e_start = getattr(e_turn, "start", 0.0)
                    e_end = getattr(e_turn, "end", 0.0)
                    gap = e_start - i_end
                    if 0 <= gap <= 3.0:
                        candidates.append(_clip(
                            video_id, i_start, e_end,
                            GenerationStrategyType.TOPIC_QA_PAIR,
                            f"Q&A pair: question at {i_start:.1f}s, answer at {e_start:.1f}s",
                            confidence=0.55,
                            speaker_ids=[getattr(i_turn, "speaker_id", ""), getattr(e_turn, "speaker_id", "")],
                            evidence={
                                "question_start": i_start,
                                "question_end": i_end,
                                "answer_start": e_start,
                                "answer_end": e_end,
                                "gap_seconds": round(gap, 2),
                            },
                        ))
                        break
                if len([c for c in candidates if GenerationStrategyType.TOPIC_QA_PAIR.value in c.generation_strategies_used]) >= max_per // 4:
                    break

    return candidates[:max_per]


# ═════════════════════════════════════════════════════════════════════
# 4. SPEAKER STRATEGY
# ═════════════════════════════════════════════════════════════════════

def generate_speaker_candidates(
    brain: VideoBrain,
    config: GenerationConfig,
    video_id: str,
) -> list[CandidateClip]:
    """Generate candidates from speaker dynamics."""
    candidates: list[CandidateClip] = []
    speaker = getattr(brain, "speakers", None)
    profiles = getattr(speaker, "speakers", []) if speaker is not None else []
    story = getattr(brain, "story", None)
    segments_layer = getattr(brain, "segments", None)
    segs = getattr(segments_layer, "segments", []) if segments_layer else []

    # Speaker exchange candidates can be derived from story beats even when
    # no separate speaker layer was produced.
    if not profiles and story is None:
        return candidates

    max_per = config.max_candidates_per_strategy

    # ── Guest response candidates ─────────────────────────────────
    for sp in profiles:
        role = getattr(sp, "role", None)
        if role in (SpeakerRole.GUEST, SpeakerRole.INTERVIEWEE):
            for turn in getattr(sp, "turns", [])[:max_per // 5]:
                t_start = getattr(turn, "start", 0.0)
                t_end = getattr(turn, "end", 0.0)
                t_dur = t_end - t_start
                if t_dur >= 5.0:
                    candidates.append(_clip(
                        video_id, t_start, t_end,
                        GenerationStrategyType.SPEAKER_GUEST_RESPONSE,
                        f"Guest response by {getattr(sp, 'speaker_id', 'unknown')} at {t_start:.1f}s",
                        confidence=min(0.4 + min(t_dur / 30.0, 1.0) * 0.3, 0.75),
                        speaker_ids=[getattr(sp, "speaker_id", "")],
                        evidence={
                            "speaker_role": role.value,
                            "turn_duration": round(t_dur, 2),
                            "speaker_id": getattr(sp, "speaker_id", ""),
                        },
                    ))

    # ── Speaker exchange candidates ───────────────────────────────
    if story:
        beats = getattr(story, "beats", [])
        exchange_beats = [
            b for b in beats
            if len(b.speaker_ids) >= 2
            and b.importance >= config.story_importance_threshold * 0.7
        ]
        for beat in exchange_beats[:max_per // 5]:
            candidates.append(_clip(
                video_id, beat.start, beat.end,
                GenerationStrategyType.SPEAKER_EXCHANGE,
                f"Speaker exchange: {len(beat.speaker_ids)} speakers at {beat.start:.1f}s",
                confidence=min(0.3 + beat.importance * 0.4, 0.7),
                segment_ids=beat.segment_ids,
                story_beat_ids=[beat.story_beat_id],
                speaker_ids=beat.speaker_ids,
                evidence={
                    "speaker_count": len(beat.speaker_ids),
                    "importance": beat.importance,
                },
            ))

    # ── Interruption candidates (rapid turn-taking) ───────────────
    all_turns = sorted(
        getattr(speaker, "all_turns", []),
        key=lambda t: getattr(t, "start", 0.0),
    )
    for i in range(1, len(all_turns)):
        prev = all_turns[i - 1]
        curr = all_turns[i]
        gap = getattr(curr, "start", 0.0) - getattr(prev, "end", 0.0)
        if gap < 0.5 and gap >= 0:
            p_start = getattr(prev, "start", 0.0)
            c_end = getattr(curr, "end", 0.0)
            candidates.append(_clip(
                video_id, p_start, c_end,
                GenerationStrategyType.SPEAKER_INTERRUPTION,
                f"Interruption: gap={gap:.2f}s at {getattr(curr, 'start', 0.0):.1f}s",
                confidence=0.5,
                speaker_ids=[
                    getattr(prev, "speaker_id", ""),
                    getattr(curr, "speaker_id", ""),
                ],
                evidence={
                    "gap_seconds": round(gap, 2),
                    "prev_speaker": getattr(prev, "speaker_id", ""),
                    "curr_speaker": getattr(curr, "speaker_id", ""),
                },
            ))
        if len([c for c in candidates if GenerationStrategyType.SPEAKER_INTERRUPTION.value in c.generation_strategies_used]) >= max_per // 5:
            break

    # ── Monologue candidates ──────────────────────────────────────
    if story:
        # Find consecutive beats with the same single speaker
        beats = getattr(story, "beats", [])
        mono_start = None
        mono_speaker = None
        mono_beats: list = []
        for beat in beats:
            if len(beat.speaker_ids) == 1:
                spk = beat.speaker_ids[0]
                if mono_speaker == spk and mono_start is not None:
                    mono_beats.append(beat)
                else:
                    if len(mono_beats) >= config.min_monologue_segments:
                        start_t = mono_beats[0].start
                        end_t = mono_beats[-1].end
                        candidates.append(_clip(
                            video_id, start_t, end_t,
                            GenerationStrategyType.SPEAKER_MONOLOGUE,
                            f"Monologue by {mono_speaker}: {len(mono_beats)} beats from {start_t:.1f}s",
                            confidence=min(0.3 + len(mono_beats) * 0.05, 0.7),
                            speaker_ids=[mono_speaker],
                            story_beat_ids=[b.story_beat_id for b in mono_beats],
                            segment_ids=[sid for b in mono_beats for sid in b.segment_ids],
                            evidence={
                                "speaker_id": mono_speaker,
                                "consecutive_beats": len(mono_beats),
                                "total_duration": round(end_t - start_t, 2),
                            },
                        ))
                    mono_speaker = spk
                    mono_beats = [beat] if mono_start is not None else []
                    mono_start = beat.start if mono_start is None else mono_start
            else:
                if len(mono_beats) >= config.min_monologue_segments:
                    start_t = mono_beats[0].start
                    end_t = mono_beats[-1].end
                    candidates.append(_clip(
                        video_id, start_t, end_t,
                        GenerationStrategyType.SPEAKER_MONOLOGUE,
                        f"Monologue by {mono_speaker}: {len(mono_beats)} beats from {start_t:.1f}s",
                        confidence=min(0.3 + len(mono_beats) * 0.05, 0.7),
                        speaker_ids=[mono_speaker],
                        story_beat_ids=[b.story_beat_id for b in mono_beats],
                        segment_ids=[sid for b in mono_beats for sid in b.segment_ids],
                        evidence={
                            "speaker_id": mono_speaker,
                            "consecutive_beats": len(mono_beats),
                            "total_duration": round(end_t - start_t, 2),
                        },
                    ))
                mono_speaker = None
                mono_beats = []

    # ── Debate candidates ─────────────────────────────────────────
    if story:
        conflict_beats = [
            b for b in story.beats
            if b.narrative_phase == StoryPhase.CONFLICT
            and len(b.speaker_ids) >= 2
        ]
        for beat in conflict_beats[:max_per // 5]:
            candidates.append(_clip(
                video_id, beat.start, beat.end,
                GenerationStrategyType.SPEAKER_DEBATE,
                f"Debate: {len(beat.speaker_ids)} speakers in conflict at {beat.start:.1f}s",
                confidence=min(0.4 + beat.importance * 0.3, 0.75),
                segment_ids=beat.segment_ids,
                story_beat_ids=[beat.story_beat_id],
                speaker_ids=beat.speaker_ids,
                evidence={
                    "narrative_phase": "conflict",
                    "speaker_count": len(beat.speaker_ids),
                    "importance": beat.importance,
                },
            ))

    return candidates[:max_per]


# ═════════════════════════════════════════════════════════════════════
# 5. SCENE STRATEGY
# ═════════════════════════════════════════════════════════════════════

def generate_scene_candidates(
    brain: VideoBrain,
    config: GenerationConfig,
    video_id: str,
) -> list[CandidateClip]:
    """Generate candidates from visual scene information."""
    candidates: list[CandidateClip] = []
    scene = getattr(brain, "scenes", None)
    if scene is None:
        return candidates

    scenes = getattr(scene, "scenes", [])
    if not scenes:
        return candidates

    story = getattr(brain, "story", None)
    max_per = config.max_candidates_per_strategy

    # ── Visual change candidates (scene transitions) ──────────────
    if story:
        transitions = getattr(story, "transitions", [])
        beats = getattr(story, "beats", [])
        scene_shifts = [
            t for t in transitions
            if NarrativeTransitionType.SCENE_SHIFT in t.transition_types
        ]
        for trans in scene_shifts[:max_per // 5]:
            from_beat = beats[trans.from_beat_index] if trans.from_beat_index < len(beats) else None
            to_beat = beats[trans.to_beat_index] if trans.to_beat_index < len(beats) else None
            if from_beat and to_beat:
                candidates.append(_clip(
                    video_id, from_beat.start, to_beat.end,
                    GenerationStrategyType.SCENE_VISUAL_CHANGE,
                    f"Visual change at beat {trans.from_beat_index}→{trans.to_beat_index}",
                    confidence=0.5,
                    story_beat_ids=[from_beat.story_beat_id, to_beat.story_beat_id],
                    scene_ids=list(set(from_beat.scene_ids + to_beat.scene_ids)),
                    segment_ids=list(set(from_beat.segment_ids + to_beat.segment_ids)),
                    evidence={
                        "transition_types": [t.value for t in trans.transition_types],
                    },
                ))

    # ── Product demo candidates ───────────────────────────────────
    for sc in scenes:
        st = getattr(sc, "scene_type", None)
        if st == SceneType.PRODUCT_DEMO:
            s_start = getattr(sc, "start", 0.0)
            s_end = getattr(sc, "end", 0.0)
            candidates.append(_clip(
                video_id, s_start, s_end,
                GenerationStrategyType.SCENE_PRODUCT_DEMO,
                f"Product demo at {s_start:.1f}s",
                confidence=0.6,
                scene_ids=[getattr(sc, "scene_id", "")],
                segment_ids=getattr(sc, "segment_ids", []),
                speaker_ids=getattr(sc, "speaker_ids", []),
                topic_ids=getattr(sc, "topic_ids", []),
                evidence={
                    "scene_type": "product_demo",
                    "scene_id": getattr(sc, "scene_id", ""),
                },
            ))

    # ── Gameplay highlight candidates ─────────────────────────────
    for sc in scenes:
        st = getattr(sc, "scene_type", None)
        if st == SceneType.GAMEPLAY:
            s_start = getattr(sc, "start", 0.0)
            s_end = getattr(sc, "end", 0.0)
            candidates.append(_clip(
                video_id, s_start, s_end,
                GenerationStrategyType.SCENE_GAMEPLAY_HIGHLIGHT,
                f"Gameplay highlight at {s_start:.1f}s",
                confidence=0.5,
                scene_ids=[getattr(sc, "scene_id", "")],
                segment_ids=getattr(sc, "segment_ids", []),
                evidence={
                    "scene_type": "gameplay",
                    "scene_id": getattr(sc, "scene_id", ""),
                },
            ))

    # ── Presentation slide candidates ─────────────────────────────
    for sc in scenes:
        st = getattr(sc, "scene_type", None)
        if st in (SceneType.PRESENTATION, SceneType.SLIDES):
            s_start = getattr(sc, "start", 0.0)
            s_end = getattr(sc, "end", 0.0)
            candidates.append(_clip(
                video_id, s_start, s_end,
                GenerationStrategyType.SCENE_PRESENTATION_SLIDE,
                f"Presentation slide at {s_start:.1f}s",
                confidence=0.45,
                scene_ids=[getattr(sc, "scene_id", "")],
                segment_ids=getattr(sc, "segment_ids", []),
                evidence={
                    "scene_type": st.value,
                    "scene_id": getattr(sc, "scene_id", ""),
                },
            ))

    # ── Code demonstration candidates ─────────────────────────────
    for sc in scenes:
        st = getattr(sc, "scene_type", None)
        if st == SceneType.CODE_EDITOR:
            s_start = getattr(sc, "start", 0.0)
            s_end = getattr(sc, "end", 0.0)
            candidates.append(_clip(
                video_id, s_start, s_end,
                GenerationStrategyType.SCENE_CODE_DEMONSTRATION,
                f"Code demonstration at {s_start:.1f}s",
                confidence=0.5,
                scene_ids=[getattr(sc, "scene_id", "")],
                segment_ids=getattr(sc, "segment_ids", []),
                evidence={
                    "scene_type": "code_editor",
                    "scene_id": getattr(sc, "scene_id", ""),
                },
            ))

    return candidates[:max_per]


# ═════════════════════════════════════════════════════════════════════
# 6. HYBRID STRATEGY
# ═════════════════════════════════════════════════════════════════════

def generate_hybrid_candidates(
    brain: VideoBrain,
    config: GenerationConfig,
    video_id: str,
) -> list[CandidateClip]:
    """Generate candidates by combining evidence from multiple layers.

    Hybrid strategies look for signal COMBINATIONS that individually
    might not trigger, but together indicate a strong candidate.
    """
    candidates: list[CandidateClip] = []
    story = getattr(brain, "story", None)
    if story is None:
        return candidates

    beats = getattr(story, "beats", [])
    if not beats:
        return candidates

    transitions = getattr(story, "transitions", [])
    max_per = config.max_candidates_per_strategy

    # ── Hybrid: Story beat + Emotion peak + Speaker transition ───
    # Look for beats where multiple high-value signals coincide
    for beat in beats:
        if len(beat.speaker_ids) >= 2 and beat.importance >= config.hybrid_importance_threshold:
            emotion_intensity = beat.signals.get("emotion_intensity", 0.0)
            if emotion_intensity >= config.emotion_intensity_threshold:
                candidates.append(_clip(
                    video_id, beat.start, beat.end,
                    GenerationStrategyType.HYBRID_STORY_EMOTION_SPEAKER,
                    f"Hybrid: story+emotion+speaker at beat {beat.beat_index} (imp={beat.importance:.2f}, emo={emotion_intensity:.2f})",
                    confidence=min(0.5 + beat.importance * 0.3 + emotion_intensity * 0.15, 0.9),
                    segment_ids=beat.segment_ids,
                    story_beat_ids=[beat.story_beat_id],
                    speaker_ids=beat.speaker_ids,
                    topic_ids=beat.topic_ids,
                    scene_ids=beat.scene_ids,
                    evidence={
                        "importance": beat.importance,
                        "emotion_intensity": emotion_intensity,
                        "speaker_count": len(beat.speaker_ids),
                        "narrative_phase": beat.narrative_phase.value,
                    },
                ))

    # ── Hybrid: Topic change + Scene change ───────────────────────
    for trans in transitions:
        types = [t for t in trans.transition_types]
        has_topic = NarrativeTransitionType.TOPIC_SHIFT in types
        has_scene = NarrativeTransitionType.SCENE_SHIFT in types
        if has_topic and has_scene:
            from_beat = beats[trans.from_beat_index] if trans.from_beat_index < len(beats) else None
            to_beat = beats[trans.to_beat_index] if trans.to_beat_index < len(beats) else None
            if from_beat and to_beat:
                candidates.append(_clip(
                    video_id, from_beat.start, to_beat.end,
                    GenerationStrategyType.HYBRID_TOPIC_SCENE,
                    f"Hybrid: topic+scene change at beat {trans.from_beat_index}→{trans.to_beat_index}",
                    confidence=0.6,
                    story_beat_ids=[from_beat.story_beat_id, to_beat.story_beat_id],
                    topic_ids=list(set(from_beat.topic_ids + to_beat.topic_ids)),
                    scene_ids=list(set(from_beat.scene_ids + to_beat.scene_ids)),
                    segment_ids=list(set(from_beat.segment_ids + to_beat.segment_ids)),
                    evidence={
                        "transition_types": [t.value for t in trans.transition_types],
                        "transition_strength": trans.transition_strength,
                    },
                ))

    # ── Hybrid: Climax + Multiple speakers + High emotion ─────────
    for beat in beats:
        if (beat.narrative_phase == StoryPhase.CLIMAX
                and len(beat.speaker_ids) >= 2):
            emotion_intensity = beat.signals.get("emotion_intensity", 0.0)
            if emotion_intensity >= config.emotion_intensity_threshold:
                candidates.append(_clip(
                    video_id, beat.start, beat.end,
                    GenerationStrategyType.HYBRID_CLIMAX_MULTI_SPEAKER,
                    f"Hybrid: climax+multi-speaker at beat {beat.beat_index}",
                    confidence=min(0.6 + emotion_intensity * 0.3, 0.95),
                    segment_ids=beat.segment_ids,
                    story_beat_ids=[beat.story_beat_id],
                    speaker_ids=beat.speaker_ids,
                    topic_ids=beat.topic_ids,
                    scene_ids=beat.scene_ids,
                    evidence={
                        "narrative_phase": "climax",
                        "speaker_count": len(beat.speaker_ids),
                        "emotion_intensity": emotion_intensity,
                    },
                ))

    return candidates[:max_per]
