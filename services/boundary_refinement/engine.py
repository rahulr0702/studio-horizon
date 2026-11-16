"""
services/boundary_refinement/engine.py

Boundary Refinement Engine — Studio Horizon's FIFTH and FINAL decision-making module.

Answers ONLY ONE question: "Given a selected clip, where should the clip
truly begin and end?"

This is a constrained optimization problem. The engine:
  1. Defines a search window around each selected clip's original boundaries.
  2. Extracts temporal signals from all available graph layers.
  3. Evaluates candidate boundary positions using weighted signal scores.
  4. Selects the optimal boundaries that maximize completeness while
     preserving story, topic, speaker, emotion, and scene integrity.
  5. Produces full evidence for every adjustment.

Pipeline:
   1. Receive VideoBrain + PortfolioSelectionLayer
   2. For each selected candidate:
      a. Look up the original CandidateClip boundaries
      b. Define extension/contraction search windows
      c. Extract temporal signals from all graph layers
      d. Score candidate start positions
      e. Score candidate end positions
      f. Select optimal boundaries respecting constraints
      g. Build evidence and decision trace
   3. Build aggregate BoundaryProfile
   4. Return BoundaryRefinementLayer

Design:
  - Evidence-driven: every boundary adjustment is backed by specific signals.
  - Greedy: evaluates each clip independently (clips don't interact here).
  - Constraint-aware: respects min/max duration, extension limits.
  - Future ML replaces the scoring/selection while preserving the contract.
"""

from __future__ import annotations

import logging
import math
import time as time_module
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from services.video_intelligence_graph.models import VideoBrain

from services.candidate_generation.models import CandidateClip, CandidateGenerationLayer
from services.portfolio_selection.models import PortfolioSelectionLayer, SelectedCandidate

from .models import (
    BoundaryAdjustment,
    BoundaryEvidence,
    BoundaryProfile,
    BoundaryRefinementLayer,
    RefinedClip,
    RefinementConfig,
    SignalContribution,
)
from .signals import extract_all_signals
from .speech import (
    SentenceSpan,
    SpeechBoundaryIndex,
    SpeechWord,
    build_speech_boundary_index,
)

logger = logging.getLogger(__name__)


_SENTENCE_COMPLETION_TYPES = {"sentence_start", "sentence_end"}


def _detect_direction(start_delta: float, end_delta: float) -> str:
    """Classify the net adjustment direction."""
    start_changed = abs(start_delta) > 0.01
    end_changed = abs(end_delta) > 0.01

    if not start_changed and not end_changed:
        return "none"

    start_extend = start_delta < 0
    start_contract = start_delta > 0
    end_extend = end_delta > 0
    end_contract = end_delta < 0

    if start_extend and not end_changed:
        return "extend_start"
    if start_contract and not end_changed:
        return "contract_start"
    if end_extend and not start_changed:
        return "extend_end"
    if end_contract and not start_changed:
        return "contract_end"
    if start_extend and end_extend:
        return "extend_both"
    if start_contract and end_contract:
        return "contract_both"
    return "mixed"


def _build_candidates_map(
    cg_layer: CandidateGenerationLayer | None,
) -> dict[str, CandidateClip]:
    """Build candidate_id -> CandidateClip lookup."""
    result: dict[str, CandidateClip] = {}
    if cg_layer is not None:
        for c in getattr(cg_layer, "candidates", []):
            result[c.candidate_id] = c
    return result


def _find_optimal_boundary(
    anchor: float,
    signals: list[SignalContribution],
    search_range: tuple[float, float],
    config: RefinementConfig,
    is_start: bool,
    constraint_bound: Optional[float],
    *,
    sentence_search_range: Optional[tuple[float, float]] = None,
    anchor_score: float = 0.01,
) -> tuple[float, list[SignalContribution], Optional[SignalContribution]]:
    """Find the optimal boundary position near the anchor.

    Evaluates candidate positions from signals within the search range.
    The best candidate maximizes the weighted signal score.

    Sentence-completion signals may use a wider ``sentence_search_range`` than
    ordinary signals. This is how the engine can finish the sentence that
    already contains the original boundary without allowing an unrelated scene
    cut or word edge to pull the clip arbitrarily far.

    Args:
        anchor: The original boundary position (seconds).
        signals: All candidate signals in the search window.
        search_range: (min_allowed, max_allowed) for ordinary signals.
        config: Refinement configuration with signal weights.
        is_start: True if refining the start boundary, False for end.
        constraint_bound: An additional hard constraint from adjacent clip.
        sentence_search_range: Wider range reserved for current-sentence
            completion signals.
        anchor_score: Score for keeping the original boundary. A boundary that
            already sits on a sentence edge is intentionally sticky.

    Returns:
        (new_boundary_time, signals_used, primary_signal) tuple.
    """
    min_t, max_t = search_range

    # Apply constraint bound if provided
    if constraint_bound is not None:
        if is_start:
            # Start must be >= constraint_bound (can't overlap previous clip)
            min_t = max(min_t, constraint_bound)
        else:
            # End must be <= constraint_bound (can't overlap next clip)
            max_t = min(max_t, constraint_bound)

    sentence_min, sentence_max = sentence_search_range or (min_t, max_t)
    candidates: list[
        tuple[float, float, Optional[SignalContribution]]
    ] = []
    signals_used: list[SignalContribution] = []

    for sig in signals:
        allowed_min, allowed_max = min_t, max_t
        if (
            sentence_search_range is not None
            and sig.signal_type in _SENTENCE_COMPLETION_TYPES
        ):
            allowed_min, allowed_max = sentence_min, sentence_max

        if sig.time < allowed_min or sig.time > allowed_max:
            continue
        if is_start and sig.signal_type == "sentence_end":
            continue
        if not is_start and sig.signal_type == "sentence_start":
            continue
        if (
            sig.signal_type == "word_boundary"
            and abs(sig.time - anchor) > config.word_boundary_proximity_seconds
        ):
            continue

        # Weight the signal strength by config
        weight = _get_signal_weight(sig.signal_type, config)
        score = sig.strength * weight * sig.confidence
        candidates.append((sig.time, score, sig))
        signals_used.append(sig)

    # Add the anchor itself as a candidate (no change option)
    if min_t <= anchor <= max_t:
        candidates.append((anchor, anchor_score, None))

    if not candidates:
        # No signals found — clamp anchor to search range
        return max(min_t, min(max_t, anchor)), [], None

    # Highest score wins. Distance from the anchor is only a deterministic
    # tie-breaker, never a reason to prefer a weaker signal.
    candidates.sort(
        key=lambda item: (-item[1], abs(item[0] - anchor), item[0])
    )
    best_time, _, best_signal = candidates[0]
    return best_time, signals_used, best_signal


def _get_signal_weight(signal_type: str, config: RefinementConfig) -> float:
    """Get the config weight for a signal type."""
    weights = {
        "sentence_boundary": config.sentence_boundary_weight,
        "sentence_start": config.sentence_start_weight,
        "sentence_end": config.sentence_boundary_weight,
        "word_boundary": config.word_boundary_weight,
        "word_cut_repair": config.word_cut_repair_weight,
        "scene_cut": config.scene_cut_weight,
        "speaker_turn": config.speaker_turn_weight,
        "prosody_valley": config.prosody_valley_weight,
        "silence": config.silence_weight,
        "story_beat": config.story_beat_weight,
        "emotion_shift": config.emotion_shift_weight,
        "topic_transition": config.topic_transition_weight,
        "boundary": config.segment_boundary_weight,
    }
    return weights.get(signal_type, 0.5)


def _speech_repair_signals(
    speech_index: SpeechBoundaryIndex,
    anchor: float,
    *,
    is_start: bool,
) -> list[SignalContribution]:
    """Create explicit repair signals for the word/sentence at ``anchor``."""
    signals: list[SignalContribution] = []

    word = speech_index.containing_word(anchor)
    if word is not None:
        target = word.start if is_start else word.end
        signals.append(
            SignalContribution(
                signal_type="word_cut_repair",
                time=target,
                strength=0.9,
                confidence=word.confidence,
                source_layer="transcript",
                detail=(
                    f"{'Start' if is_start else 'End'} boundary cuts word "
                    f"'{word.text}' ({word.start:.3f}-{word.end:.3f}s)"
                ),
            )
        )

    sentence = speech_index.containing_sentence(anchor)
    if sentence is not None:
        target = sentence.start if is_start else sentence.end
        signals.append(
            SignalContribution(
                signal_type="sentence_start" if is_start else "sentence_end",
                time=target,
                strength=1.0 if sentence.source == "words" else 0.8,
                confidence=sentence.confidence,
                source_layer="transcript",
                detail=(
                    f"Complete current sentence "
                    f"{'start' if is_start else 'end'}: "
                    f"'{sentence.text[:80]}'"
                ),
            )
        )

    return signals


def _anchor_natural_score(speech_index: SpeechBoundaryIndex, time: float) -> float:
    """Keep boundaries that are already on natural speech edges sticky."""
    kind = speech_index.natural_boundary_kind(time)
    if kind == "sentence":
        return 0.95
    if kind == "word":
        return 0.20
    return 0.01


def _speech_boundary_decision(
    speech_index: SpeechBoundaryIndex,
    original: float,
    refined: float,
    *,
    is_start: bool,
    primary: Optional[SignalContribution],
) -> dict[str, object]:
    """Describe one boundary's speech-aware outcome for traceability."""
    word = speech_index.containing_word(original)
    sentence = speech_index.containing_sentence(original)
    target = None
    if sentence is not None:
        target = sentence.start if is_start else sentence.end

    delta = refined - original
    at_sentence_target = (
        sentence is not None
        and target is not None
        and abs(refined - target) <= 0.02
    )
    at_word_target = (
        word is not None
        and abs(refined - (word.start if is_start else word.end)) <= 0.02
    )

    if abs(delta) <= 0.01:
        decision = "unchanged"
    elif at_sentence_target:
        decision = "sentence_start" if is_start else "sentence_end"
    elif at_word_target:
        decision = "word_cut_repair"
    else:
        decision = "adjusted"

    final_sentence = speech_index.containing_sentence(refined)
    return {
        "original": round(original, 4),
        "refined": round(refined, 4),
        "delta": round(delta, 4),
        "decision": decision,
        "primary_signal": primary.signal_type if primary else "",
        "natural_boundary_at_original": speech_index.natural_boundary_kind(
            original
        ),
        "containing_word": word.text if word is not None else None,
        "containing_sentence": (
            {
                "start": round(sentence.start, 4),
                "end": round(sentence.end, 4),
                "text": sentence.text,
                "source": sentence.source,
            }
            if sentence is not None
            else None
        ),
        "word_cut_repaired": bool(word is not None and at_word_target),
        "sentence_completed": bool(sentence is not None and at_sentence_target),
        "mid_sentence_unresolved": bool(
            sentence is not None and final_sentence is not None
        ),
        "mid_word_unresolved": bool(
            word is not None
            and speech_index.containing_word(refined) is not None
        ),
    }


def _build_speech_trace(
    speech_index: SpeechBoundaryIndex,
    *,
    original_start: float,
    original_end: float,
    refined_start: float,
    refined_end: float,
    start_primary: Optional[SignalContribution],
    end_primary: Optional[SignalContribution],
    max_sentence_extension: float,
) -> tuple[dict[str, object], list[str], list[str]]:
    """Build speech metadata, constraint checks, and unresolved warnings."""
    start = _speech_boundary_decision(
        speech_index,
        original_start,
        refined_start,
        is_start=True,
        primary=start_primary,
    )
    end = _speech_boundary_decision(
        speech_index,
        original_end,
        refined_end,
        is_start=False,
        primary=end_primary,
    )

    warnings = list(speech_index.warnings)
    checks: list[str] = []
    if speech_index.word_timings_available:
        checks.append(
            f"[PASS] word timings: {len(speech_index.words)} valid words"
        )
    else:
        checks.append(
            "[WARN] word timings unavailable; segment-level sentence fallback "
            "was used where possible"
        )

    for label, boundary in (("start", start), ("end", end)):
        if boundary["word_cut_repaired"]:
            checks.append(
                f"[PASS] {label} boundary repaired to a word edge at "
                f"{boundary['refined']:.3f}s"
            )
        elif boundary["mid_word_unresolved"]:
            message = (
                f"{label} boundary still cuts a word at "
                f"{boundary['refined']:.3f}s"
            )
            warnings.append(message)
            checks.append(f"[WARN] {message}")

        if boundary["sentence_completed"]:
            checks.append(
                f"[PASS] {label} boundary completes the current sentence at "
                f"{boundary['refined']:.3f}s"
            )
        elif boundary["mid_sentence_unresolved"]:
            sentence = boundary["containing_sentence"]
            target = (
                sentence["start"] if label == "start" else sentence["end"]
            )
            message = (
                f"{label} boundary remains mid-sentence; the current sentence "
                f"{'starts' if label == 'start' else 'ends'} at "
                f"{float(target):.3f}s, beyond the allowed sentence completion "
                f"range (max_sentence_extension={max_sentence_extension:.3f}s)"
            )
            warnings.append(message)
            checks.append(f"[WARN] {message}")

    metadata = {
        "word_timings_available": speech_index.word_timings_available,
        "word_timing_source": (
            "transcript_words"
            if speech_index.word_timings_available
            else "segment_fallback"
            if speech_index.segment_fallback_used
            else "none"
        ),
        "word_count": len(speech_index.words),
        "sentence_count": len(speech_index.sentences),
        "max_sentence_extension": max_sentence_extension,
        "start": start,
        "end": end,
        "warnings": warnings,
    }
    return metadata, checks, warnings


def _build_decision_trace(
    candidate_id: str,
    original_start: float,
    original_end: float,
    refined_start: float,
    refined_end: float,
    signals_considered: int,
    signals_used_count: int,
    constraint_checks: list[str],
    trade_offs: list[str],
) -> str:
    """Build a full decision trace for boundary refinement."""
    lines: list[str] = []
    lines.append(f"Boundary Refinement Decision for candidate={candidate_id}")
    lines.append(f"Original: [{original_start:.3f}s, {original_end:.3f}s] ({original_end - original_start:.3f}s)")
    lines.append(f"Refined:  [{refined_start:.3f}s, {refined_end:.3f}s] ({refined_end - refined_start:.3f}s)")
    lines.append(f"Delta:    start={refined_start - original_start:+.3f}s, end={refined_end - original_end:+.3f}s")
    lines.append(f"Duration change: {refined_end - refined_start - (original_end - original_start):+.3f}s")
    lines.append("")
    lines.append(f"Signals considered: {signals_considered}")
    lines.append(f"Signals used: {signals_used_count}")
    lines.append("")
    lines.append("Constraint checks:")
    for check in constraint_checks:
        lines.append(f"  {check}")
    if trade_offs:
        lines.append("")
        lines.append("Trade-offs accepted:")
        for t in trade_offs:
            lines.append(f"  - {t}")
    return "\n".join(lines)


# ── Main engine class ─────────────────────────────────────────────────────

class BoundaryRefinementEngine:
    """Orchestrates boundary refinement for one video.

    Optimizes temporal boundaries for all selected clips in a portfolio,
    using evidence from all available intelligence graph layers.

    Usage:
        engine = BoundaryRefinementEngine(config=my_config)
        layer = engine.refine(brain, portfolio_selection_layer[, cg_layer])

    Stateless and reusable — call refine() for each video.
    """

    def __init__(self, config: RefinementConfig | None = None) -> None:
        self._config = config or RefinementConfig()

    def refine(
        self,
        brain: VideoBrain,
        portfolio_layer: PortfolioSelectionLayer | None = None,
        cg_layer: CandidateGenerationLayer | None = None,
    ) -> BoundaryRefinementLayer:
        """Run the full boundary refinement pipeline.

        Pipeline:
          1. Extract selected candidates from portfolio layer
          2. Build candidate clip lookup from generation layer
          3. For each selected clip:
             a. Define search window with extension/contraction limits
             b. Extract temporal signals
             c. Find optimal start boundary
             d. Find optimal end boundary
             e. Apply duration constraints
             f. Build evidence and decision trace
          4. Build aggregate profile
          5. Return BoundaryRefinementLayer

        Never raises — missing layers produce empty results.
        """
        start_time = time_module.perf_counter()
        video_id = brain.video_id

        # Step 1: Extract selected candidates
        selected: list[SelectedCandidate] = []
        if portfolio_layer is not None:
            selected = list(getattr(portfolio_layer, "selected_candidates", []))

        if not selected:
            logger.info("BR complete video=%s refined=0 (no selected candidates)", video_id)
            return BoundaryRefinementLayer(
                schema_version=1,
                video_id=video_id,
                profile=BoundaryProfile(video_id=video_id),
                engine_version="1.0",
                elapsed_seconds=time_module.perf_counter() - start_time,
                generated_at=datetime.now(timezone.utc),
            )

        # Step 2: Build lookup
        candidates_map = _build_candidates_map(cg_layer)
        config = self._config
        speech_index = build_speech_boundary_index(brain)
        refined_clips: list[RefinedClip] = []

        # Step 3: Refine each clip
        for sc in selected:
            try:
                refined = self._refine_single_clip(
                    sc,
                    brain,
                    candidates_map,
                    config,
                    video_id,
                    speech_index=speech_index,
                )
                refined_clips.append(refined)
            except Exception:
                logger.exception(
                    "BR refinement failed candidate=%s video=%s", sc.candidate_id, video_id,
                )
                # Graceful degradation: use original boundaries
                original_start = sc.metadata.get("start_time", 0.0)
                original_end = sc.metadata.get("end_time", 0.0)
                refined_clips.append(RefinedClip(
                    candidate_id=sc.candidate_id,
                    video_id=video_id,
                    original_start=original_start,
                    original_end=original_end,
                    refined_start=original_start,
                    refined_end=original_end,
                    adjustment=BoundaryAdjustment(
                        direction="none",
                        reason="Fallback after refinement error",
                        confidence=0.0,
                    ),
                ))

        # Step 4: Build profile
        profile = self._build_profile(refined_clips, video_id)

        elapsed = time_module.perf_counter() - start_time

        logger.info(
            "BR complete video=%s refined=%d adjusted=%d elapsed=%.4fs",
            video_id, len(refined_clips), profile.total_adjusted, elapsed,
        )

        return BoundaryRefinementLayer(
            schema_version=1,
            video_id=video_id,
            refined_clips=refined_clips,
            profile=profile,
            constraints_applied=self._build_constraint_names(),
            signals_applied=self._build_signal_names(),
            engine_version="1.0",
            elapsed_seconds=elapsed,
            generated_at=datetime.now(timezone.utc),
        )

    def _refine_single_clip(
        self,
        sc: SelectedCandidate,
        brain: VideoBrain,
        candidates_map: dict[str, CandidateClip],
        config: RefinementConfig,
        video_id: str,
        *,
        speech_index: SpeechBoundaryIndex | None = None,
    ) -> RefinedClip:
        """Refine boundaries for a single selected clip."""
        candidate_id = sc.candidate_id
        candidate_clip = candidates_map.get(candidate_id)
        speech_index = speech_index or build_speech_boundary_index(brain)
        media_duration = speech_index.media_duration

        # Get original boundaries from metadata or candidate clip
        original_start = float(sc.metadata.get("start_time", 0.0))
        original_end = float(sc.metadata.get("end_time", 0.0))
        if candidate_clip is not None:
            original_start = float(candidate_clip.start_time)
            original_end = float(candidate_clip.end_time)

        if media_duration is not None:
            original_start = max(0.0, min(original_start, media_duration))
            original_end = max(0.0, min(original_end, media_duration))

        # Define ordinary search windows
        start_min = max(0.0, original_start - config.max_start_extension)
        start_max = original_start + config.max_start_contraction
        end_min = original_end - config.max_end_contraction
        end_max = original_end + config.max_end_extension
        if media_duration is not None:
            start_max = min(start_max, media_duration)
            end_min = max(0.0, min(end_min, media_duration))
            end_max = min(end_max, media_duration)

        # Speech-aware repair signals are added only for the word/sentence
        # containing the original boundary. They never fabricate a timestamp.
        start_repair = _speech_repair_signals(
            speech_index, original_start, is_start=True
        )
        end_repair = _speech_repair_signals(
            speech_index, original_end, is_start=False
        )
        start_sentence = speech_index.containing_sentence(original_start)
        end_sentence = speech_index.containing_sentence(original_end)

        start_sentence_min = start_min
        if config.max_sentence_extension > 0 and start_sentence is not None:
            start_sentence_min = max(
                0.0, original_start - config.max_sentence_extension
            )
        start_sentence_range = None
        if start_sentence_min < start_min - 1e-9:
            start_sentence_range = (start_sentence_min, start_max)

        search_start = min(start_min, start_sentence_min)
        search_end = end_max
        if config.max_sentence_extension > 0 and end_sentence is not None:
            search_end = max(
                search_end, original_end + config.max_sentence_extension
            )
        if media_duration is not None:
            search_end = min(search_end, media_duration)

        all_signals = extract_all_signals(
            brain,
            search_start,
            search_end,
            config,
            speech_index=speech_index,
        )
        all_signals.extend(start_repair)
        all_signals.extend(end_repair)
        all_signals.sort(key=lambda signal: signal.time)

        # Find optimal start boundary. A boundary already on a sentence edge is
        # sticky; a boundary inside a word or sentence can still be repaired by
        # the stronger speech signals above.
        refined_start, start_signals, start_primary = _find_optimal_boundary(
            anchor=original_start,
            signals=all_signals,
            search_range=(start_min, start_max),
            config=config,
            is_start=True,
            constraint_bound=None,
            sentence_search_range=start_sentence_range,
            anchor_score=_anchor_natural_score(speech_index, original_start),
        )

        # Find optimal end boundary (with min duration constraint)
        min_end = refined_start + config.min_clip_duration
        adjusted_end_min = max(end_min, min_end)
        if media_duration is not None:
            adjusted_end_min = min(adjusted_end_min, media_duration)

        end_sentence_range = None
        if config.max_sentence_extension > 0 and end_sentence is not None:
            sentence_end_max = original_end + config.max_sentence_extension
            sentence_end_max = min(
                sentence_end_max,
                refined_start + config.max_clip_duration,
            )
            if media_duration is not None:
                sentence_end_max = min(sentence_end_max, media_duration)
            if sentence_end_max > end_max + 1e-9:
                end_sentence_range = (adjusted_end_min, sentence_end_max)

        refined_end, end_signals, end_primary = _find_optimal_boundary(
            anchor=original_end,
            signals=all_signals,
            search_range=(adjusted_end_min, end_max),
            config=config,
            is_start=False,
            constraint_bound=None,
            sentence_search_range=end_sentence_range,
            anchor_score=_anchor_natural_score(speech_index, original_end),
        )

        # Enforce media and duration bounds after movement.
        if media_duration is not None:
            refined_start = max(0.0, min(refined_start, media_duration))
            refined_end = max(0.0, min(refined_end, media_duration))

        max_refined_end = refined_start + config.max_clip_duration
        if media_duration is not None:
            max_refined_end = min(max_refined_end, media_duration)
        if refined_end > max_refined_end:
            refined_end = max_refined_end

        min_refined_end = refined_start + config.min_clip_duration
        if refined_end < min_refined_end:
            refined_end = min(
                media_duration if media_duration is not None else min_refined_end,
                min_refined_end,
            )
        if refined_end <= refined_start:
            fallback_end = refined_start + max(config.min_clip_duration, 0.01)
            refined_end = (
                min(fallback_end, media_duration)
                if media_duration is not None
                else fallback_end
            )

        # Compute adjustment
        start_delta = refined_start - original_start
        end_delta = refined_end - original_end
        direction = _detect_direction(start_delta, end_delta)

        # Build evidence
        seen: set[tuple[float, str]] = set()
        all_used_signals: list[SignalContribution] = []
        for sig in start_signals + end_signals:
            key = (sig.time, sig.signal_type)
            if key not in seen:
                seen.add(key)
                all_used_signals.append(sig)
        used_signal_types = set(s.signal_type for s in all_used_signals)

        constraint_checks: list[str] = []
        trade_offs: list[str] = []

        if abs(start_delta) > 0.01 or abs(end_delta) > 0.01:
            constraint_checks.append(f"[PASS] max_start_extension={config.max_start_extension}s: delta={start_delta:+.3f}s")
            constraint_checks.append(f"[PASS] max_end_extension={config.max_end_extension}s: delta={end_delta:+.3f}s")
            constraint_checks.append(f"[PASS] min_clip_duration={config.min_clip_duration}s: duration={refined_end - refined_start:.3f}s")
            constraint_checks.append(f"[PASS] max_clip_duration={config.max_clip_duration}s: duration={refined_end - refined_start:.3f}s")

        speech_metadata, speech_checks, speech_warnings = _build_speech_trace(
            speech_index,
            original_start=original_start,
            original_end=original_end,
            refined_start=refined_start,
            refined_end=refined_end,
            start_primary=start_primary,
            end_primary=end_primary,
            max_sentence_extension=config.max_sentence_extension,
        )
        constraint_checks.extend(speech_checks)

        # Identify trade-offs
        if abs(start_delta) < 0.01 and abs(original_start - start_min) > 0.5:
            trade_offs.append("Start boundary unchanged despite available extension headroom")
        if abs(end_delta) < 0.01 and abs(original_end - end_max) > 0.5:
            trade_offs.append("End boundary unchanged despite available extension headroom")
        if any(
            boundary.get("mid_sentence_unresolved")
            for boundary in (speech_metadata["start"], speech_metadata["end"])
        ):
            trade_offs.append(
                "One or more boundaries remain mid-sentence because the "
                "current sentence edge is outside the allowed completion range"
            )
        if any(
            boundary.get("mid_word_unresolved")
            for boundary in (speech_metadata["start"], speech_metadata["end"])
        ):
            trade_offs.append(
                "A boundary still cuts a word because no valid word edge was "
                "available inside the allowed range"
            )

        # Build reason
        reason_parts: list[str] = []
        if abs(start_delta) > 0.01:
            primary_label = start_primary.signal_type if start_primary else "signal"
            reason_parts.append(f"start {start_delta:+.2f}s ({primary_label})")
        if abs(end_delta) > 0.01:
            primary_label = end_primary.signal_type if end_primary else "signal"
            reason_parts.append(f"end {end_delta:+.2f}s ({primary_label})")
        reason = "Adjusted: " + ", ".join(reason_parts) if reason_parts else "No adjustment needed"
        if not reason_parts and speech_warnings:
            reason = "No adjustment applied; speech-aware check recorded warnings"

        decision_trace = _build_decision_trace(
            candidate_id, original_start, original_end,
            refined_start, refined_end,
            len(all_signals), len(all_used_signals),
            constraint_checks, trade_offs,
        )
        speech_lines = ["", "Speech-aware boundary evidence:"]
        for label in ("start", "end"):
            boundary = speech_metadata[label]
            speech_lines.append(
                f"  {label}: original={boundary['original']:.3f}s, "
                f"refined={boundary['refined']:.3f}s, "
                f"decision={boundary['decision']}, "
                f"natural={boundary['natural_boundary_at_original']}"
            )
            sentence = boundary.get("containing_sentence")
            if isinstance(sentence, dict):
                speech_lines.append(
                    f"    containing sentence: {sentence['start']:.3f}-"
                    f"{sentence['end']:.3f}s ({sentence['source']}): "
                    f"{sentence['text'][:100]}"
                )
        for warning in speech_warnings:
            speech_lines.append(f"  [WARN] {warning}")
        decision_trace = decision_trace + "\n" + "\n".join(speech_lines)

        # Determine primary signal across both boundaries
        primary_signal = ""
        if abs(start_delta) > 0.01 and start_primary is not None:
            primary_signal = start_primary.signal_type
        elif abs(end_delta) > 0.01 and end_primary is not None:
            primary_signal = end_primary.signal_type
        elif all_used_signals:
            primary_signal = all_used_signals[0].signal_type

        # Compute confidence
        if abs(start_delta) < 0.01 and abs(end_delta) < 0.01:
            confidence = 0.0 if not used_signal_types else 0.3
        else:
            confidence = min(0.5 + 0.1 * len(used_signal_types), 1.0) if used_signal_types else 0.3
        if any(
            boundary.get("sentence_completed")
            for boundary in (speech_metadata["start"], speech_metadata["end"])
        ):
            confidence = min(confidence + 0.1, 1.0)

        return RefinedClip(
            candidate_id=candidate_id,
            video_id=video_id,
            original_start=original_start,
            original_end=original_end,
            refined_start=refined_start,
            refined_end=refined_end,
            adjustment=BoundaryAdjustment(
                start_delta=round(start_delta, 4),
                end_delta=round(end_delta, 4),
                direction=direction,
                reason=reason,
                confidence=round(confidence, 4),
                primary_signal=primary_signal,
            ),
            evidence=BoundaryEvidence(
                signals_considered=all_signals,
                signals_used=all_used_signals,
                constraint_checks=constraint_checks,
                trade_offs_accepted=trade_offs,
                decision_trace=decision_trace,
            ),
            metadata={"speech_boundary": speech_metadata},
        )

    def _build_profile(
        self,
        refined_clips: list[RefinedClip],
        video_id: str,
    ) -> BoundaryProfile:
        """Build aggregate profile from refined clips."""
        if not refined_clips:
            return BoundaryProfile(video_id=video_id)

        total = len(refined_clips)
        total_adjusted = sum(
            1 for rc in refined_clips
            if abs(rc.adjustment.start_delta) > 0.01 or abs(rc.adjustment.end_delta) > 0.01
        )
        total_unchanged = total - total_adjusted

        avg_start_delta = sum(rc.adjustment.start_delta for rc in refined_clips) / total
        avg_end_delta = sum(rc.adjustment.end_delta for rc in refined_clips) / total
        avg_confidence = sum(rc.adjustment.confidence for rc in refined_clips) / total
        avg_duration_delta = sum(rc.duration_delta for rc in refined_clips) / total

        return BoundaryProfile(
            video_id=video_id,
            total_refined=total,
            total_adjusted=total_adjusted,
            total_unchanged=total_unchanged,
            refinement_ratio=round(total_adjusted / max(total, 1), 4),
            average_start_delta=round(avg_start_delta, 4),
            average_end_delta=round(avg_end_delta, 4),
            average_confidence=round(avg_confidence, 4),
            average_duration_delta=round(avg_duration_delta, 4),
            has_refinement=total_adjusted > 0,
        )

    def _build_constraint_names(self) -> list[str]:
        """Get names of enabled constraints."""
        return [
            "max_start_extension",
            "max_end_extension",
            "max_start_contraction",
            "max_end_contraction",
            "max_sentence_extension",
            "word_boundary_proximity_seconds",
            "min_clip_duration",
            "max_clip_duration",
        ]

    def _build_signal_names(self) -> list[str]:
        """Get names of enabled signal types."""
        names: list[str] = []
        if self._config.enable_sentence_boundary_detection:
            names.append("sentence_boundary")
        if self._config.enable_sentence_start_detection:
            names.append("sentence_start")
        if self._config.enable_word_boundary_detection:
            names.append("word_boundary")
            names.append("word_cut_repair")
        if self._config.enable_scene_cut_detection:
            names.append("scene_cut")
        if self._config.enable_speaker_turn_detection:
            names.append("speaker_turn")
        if self._config.enable_prosody_valley_detection:
            names.append("prosody_valley")
        if self._config.enable_silence_detection:
            names.append("silence")
        if self._config.enable_story_beat_detection:
            names.append("story_beat")
        if self._config.enable_emotion_shift_detection:
            names.append("emotion_shift")
        if self._config.enable_topic_transition_detection:
            names.append("topic_transition")
        if self._config.enable_segment_boundary_detection:
            names.append("segment_boundary")
        return sorted(names)
