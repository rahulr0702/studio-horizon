"""
services/portfolio_selection/constraints.py

Constraint definitions for Portfolio Selection.

Each constraint is a function that checks whether adding a candidate
to the current portfolio would violate a hard limit. Constraints are
checked BEFORE a candidate is selected.

Design:
  - Each constraint receives the candidate, the current portfolio, and
    relevant context (generation layer, brain, config).
  - Returns a ConstraintResult with pass/fail + explanation.
  - New constraints can be added as standalone functions and registered
    in the CONSTRAINT_REGISTRY — no engine changes needed.
  - Future ML constraints produce the same ConstraintResult contract.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Optional

if TYPE_CHECKING:
    from services.video_intelligence_graph.models import VideoBrain

from services.candidate_generation.models import CandidateClip, CandidateGenerationLayer

from .models import PortfolioConfig, SelectedCandidate

logger = logging.getLogger(__name__)


@dataclass
class ConstraintResult:
    """Result of checking a single constraint."""
    name: str
    passed: bool
    detail: str = ""
    current_value: float = 0.0
    max_value: Optional[float] = None
    min_value: Optional[float] = None


# ── Individual constraint checks ─────────────────────────────────────────

def check_max_clips(
    candidate: CandidateClip,
    selected: list[SelectedCandidate],
    config: PortfolioConfig,
    brain: VideoBrain,
    cg_layer: CandidateGenerationLayer,
) -> ConstraintResult:
    """Maximum number of selected clips."""
    current = len(selected)
    passed = current < config.max_clips
    remaining = config.max_clips - current
    return ConstraintResult(
        name="max_clips",
        passed=passed,
        detail=f"Selected {current}/{config.max_clips} clips ({remaining} remaining)",
        current_value=float(current),
        max_value=float(config.max_clips),
    )


def check_min_clips_remaining(
    candidate: CandidateClip,
    selected: list[SelectedCandidate],
    config: PortfolioConfig,
    brain: VideoBrain,
    cg_layer: CandidateGenerationLayer,
) -> ConstraintResult:
    """Ensure minimum clip count is achievable (informational — not a blocker)."""
    available = len(getattr(cg_layer, "candidates", [])) if cg_layer else 0
    already_selected = len(selected)
    remaining_available = available - already_selected
    needed = config.min_clips - already_selected
    passed = True  # min_clips is a target, not a selection gate
    return ConstraintResult(
        name="min_clips_remaining",
        passed=passed,
        detail=f"Need {max(0, needed)} more to reach min={config.min_clips} "
               f"({remaining_available} remaining candidates)",
        current_value=float(already_selected),
        min_value=float(config.min_clips),
    )


def check_overlap(
    candidate: CandidateClip,
    selected: list[SelectedCandidate],
    config: PortfolioConfig,
    brain: VideoBrain,
    cg_layer: CandidateGenerationLayer,
) -> ConstraintResult:
    """Maximum temporal overlap with any existing selected clip."""
    if not selected:
        return ConstraintResult(name="overlap", passed=True, detail="No existing clips to overlap with")

    candidates_map = _build_candidates_map(cg_layer)
    cand_start, cand_end = candidate.start_time, candidate.end_time
    cand_duration = cand_end - cand_start
    max_overlap = 0.0
    worst_clip = ""

    for existing in selected:
        existing_candidate = candidates_map.get(existing.candidate_id)
        if existing_candidate is None:
            continue
        ext_start, ext_end = existing_candidate.start_time, existing_candidate.end_time
        overlap_start = max(cand_start, ext_start)
        overlap_end = min(cand_end, ext_end)
        if overlap_end > overlap_start:
            overlap_duration = overlap_end - overlap_start
            overlap_ratio = overlap_duration / max(cand_duration, 1e-6)
            if overlap_ratio > max_overlap:
                max_overlap = overlap_ratio
                worst_clip = existing.candidate_id

    passed = max_overlap <= config.max_overlap_ratio
    detail = (
        f"Max overlap ratio={max_overlap:.3f} with clip={worst_clip} "
        f"(limit={config.max_overlap_ratio})"
    ) if worst_clip else f"No overlap detected (limit={config.max_overlap_ratio})"

    return ConstraintResult(
        name="overlap",
        passed=passed,
        detail=detail,
        current_value=max_overlap,
        max_value=config.max_overlap_ratio,
    )


def check_topic_duplicate(
    candidate: CandidateClip,
    selected: list[SelectedCandidate],
    config: PortfolioConfig,
    brain: VideoBrain,
    cg_layer: CandidateGenerationLayer,
) -> ConstraintResult:
    """Maximum clips from the same topic."""
    candidate_topics = set(candidate.referenced_topic_ids)
    if not candidate_topics:
        return ConstraintResult(name="topic_duplicate", passed=True, detail="Candidate has no topic references")

    candidates_map = _build_candidates_map(cg_layer)
    duplicate_count = 0
    duplicate_topics: set[str] = set()

    for existing in selected:
        existing_candidate = candidates_map.get(existing.candidate_id)
        if existing_candidate is None:
            continue
        existing_topics = set(existing_candidate.referenced_topic_ids)
        overlap = candidate_topics & existing_topics
        if overlap:
            duplicate_count += 1
            duplicate_topics.update(overlap)

    passed = duplicate_count < config.max_duplicate_topic
    detail = (
        f"{duplicate_count} existing selected clips share topics={duplicate_topics} "
        f"(limit={config.max_duplicate_topic})"
    ) if duplicate_topics else "No topic overlap with existing clips"

    return ConstraintResult(
        name="topic_duplicate",
        passed=passed,
        detail=detail,
        current_value=float(duplicate_count),
        max_value=float(config.max_duplicate_topic),
    )


def check_speaker_duplicate(
    candidate: CandidateClip,
    selected: list[SelectedCandidate],
    config: PortfolioConfig,
    brain: VideoBrain,
    cg_layer: CandidateGenerationLayer,
) -> ConstraintResult:
    """Maximum clips from the same speaker."""
    candidate_speakers = set(candidate.referenced_speaker_ids)
    if not candidate_speakers:
        return ConstraintResult(name="speaker_duplicate", passed=True, detail="Candidate has no speaker references")

    candidates_map = _build_candidates_map(cg_layer)
    duplicate_count = 0
    duplicate_speakers: set[str] = set()

    for existing in selected:
        existing_candidate = candidates_map.get(existing.candidate_id)
        if existing_candidate is None:
            continue
        existing_speakers = set(existing_candidate.referenced_speaker_ids)
        overlap = candidate_speakers & existing_speakers
        if overlap:
            duplicate_count += 1
            duplicate_speakers.update(overlap)

    passed = duplicate_count < config.max_duplicate_speaker
    detail = (
        f"{duplicate_count} existing selected clips share speakers={duplicate_speakers} "
        f"(limit={config.max_duplicate_speaker})"
    ) if duplicate_speakers else "No speaker overlap with existing clips"

    return ConstraintResult(
        name="speaker_duplicate",
        passed=passed,
        detail=detail,
        current_value=float(duplicate_count),
        max_value=float(config.max_duplicate_speaker),
    )


def _candidate_story_phases(
    candidate: CandidateClip,
    brain: VideoBrain,
) -> set[str]:
    """Resolve referenced story beats to narrative phases.

    ``unknown`` is not a usable diversity signal, so it is excluded. Missing
    story data is a pass-through, not a fabricated phase.
    """
    story = getattr(brain, "story", None)
    if story is None:
        return set()

    phase_by_beat: dict[str, str] = {}
    for beat in getattr(story, "beats", []):
        beat_id = getattr(beat, "story_beat_id", "")
        phase = getattr(beat, "narrative_phase", None)
        phase_value = getattr(phase, "value", str(phase) if phase else "")
        if beat_id and phase_value and phase_value != "unknown":
            phase_by_beat[beat_id] = phase_value

    return {
        phase_by_beat[beat_id]
        for beat_id in candidate.referenced_story_beat_ids
        if beat_id in phase_by_beat
    }


def check_story_phase_duplicate(
    candidate: CandidateClip,
    selected: list[SelectedCandidate],
    config: PortfolioConfig,
    brain: VideoBrain,
    cg_layer: CandidateGenerationLayer,
) -> ConstraintResult:
    """Maximum selected clips from the same narrative phase."""
    candidate_phases = _candidate_story_phases(candidate, brain)
    if not candidate_phases:
        return ConstraintResult(
            name="story_phase_duplicate",
            passed=True,
            detail="Candidate has no usable story-phase references",
        )

    candidates_map = _build_candidates_map(cg_layer)
    duplicate_count = 0
    duplicate_phases: set[str] = set()
    for existing in selected:
        existing_candidate = candidates_map.get(existing.candidate_id)
        if existing_candidate is None:
            continue
        shared = candidate_phases & _candidate_story_phases(
            existing_candidate, brain
        )
        if shared:
            duplicate_count += 1
            duplicate_phases.update(shared)

    passed = duplicate_count < config.max_duplicate_story_phase
    detail = (
        f"{duplicate_count} existing selected clips share story phases="
        f"{sorted(duplicate_phases)} (limit={config.max_duplicate_story_phase})"
        if duplicate_phases
        else "No story-phase overlap with existing clips"
    )
    return ConstraintResult(
        name="story_phase_duplicate",
        passed=passed,
        detail=detail,
        current_value=float(duplicate_count),
        max_value=float(config.max_duplicate_story_phase),
    )


def check_gap(
    candidate: CandidateClip,
    selected: list[SelectedCandidate],
    config: PortfolioConfig,
    brain: VideoBrain,
    cg_layer: CandidateGenerationLayer,
) -> ConstraintResult:
    """Minimum gap between clip boundaries."""
    if not selected or config.min_gap_seconds <= 0:
        return ConstraintResult(name="gap", passed=True, detail="Min gap not configured or no existing clips")

    candidates_map = _build_candidates_map(cg_layer)
    cand_start, cand_end = candidate.start_time, candidate.end_time
    min_gap = float("inf")
    worst_clip = ""

    for existing in selected:
        existing_candidate = candidates_map.get(existing.candidate_id)
        if existing_candidate is None:
            continue
        ext_start, ext_end = existing_candidate.start_time, existing_candidate.end_time
        gap = min(abs(cand_end - ext_start), abs(cand_start - ext_end))
        if gap < min_gap:
            min_gap = gap
            worst_clip = existing.candidate_id

    passed = min_gap >= config.min_gap_seconds
    detail = (
        f"Min gap={min_gap:.2f}s with clip={worst_clip} (limit={config.min_gap_seconds}s)"
    ) if worst_clip else "No gap concerns"

    return ConstraintResult(
        name="gap",
        passed=passed,
        detail=detail,
        current_value=min_gap if min_gap != float("inf") else config.min_gap_seconds,
        min_value=config.min_gap_seconds,
    )


# ── Registry ─────────────────────────────────────────────────────────────

def _build_constraint_registry() -> dict[str, Callable]:
    """Build the constraint registry."""
    return {
        "max_clips": check_max_clips,
        "min_clips_remaining": check_min_clips_remaining,
        "overlap": check_overlap,
        "topic_duplicate": check_topic_duplicate,
        "speaker_duplicate": check_speaker_duplicate,
        "story_phase_duplicate": check_story_phase_duplicate,
        "gap": check_gap,
    }


CONSTRAINT_REGISTRY = _build_constraint_registry()


def check_all_constraints(
    candidate: CandidateClip,
    selected: list[SelectedCandidate],
    config: PortfolioConfig,
    brain: VideoBrain,
    cg_layer: CandidateGenerationLayer,
) -> list[ConstraintResult]:
    """Run all registered constraint checks for a candidate."""
    results: list[ConstraintResult] = []
    for name, check_fn in CONSTRAINT_REGISTRY.items():
        try:
            result = check_fn(candidate, selected, config, brain, cg_layer)
            results.append(result)
        except Exception:
            logger.exception("Constraint check failed name=%s candidate=%s", name, candidate.candidate_id)
            results.append(ConstraintResult(
                name=name, passed=False,
                detail=f"Constraint check raised exception",
            ))
    return results


def get_violations(
    results: list[ConstraintResult],
) -> list[ConstraintResult]:
    """Return only the hard violations."""
    return [r for r in results if not r.passed]


def get_first_violation(
    results: list[ConstraintResult],
) -> Optional[ConstraintResult]:
    """Return the first violation, if any."""
    for r in results:
        if not r.passed:
            return r
    return None


# ── Helpers ──────────────────────────────────────────────────────────────

def _build_candidates_map(
    cg_layer: CandidateGenerationLayer | None,
) -> dict[str, CandidateClip]:
    """Build a candidate_id -> CandidateClip lookup."""
    result: dict[str, CandidateClip] = {}
    if cg_layer is not None:
        for c in getattr(cg_layer, "candidates", []):
            result[c.candidate_id] = c
    return result
