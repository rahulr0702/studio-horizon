"""
config.py — Runtime configuration for clip_detection_engine.

All values are read from environment variables with production-safe defaults.
Every threshold is configurable — no hardcoded magic numbers.
"""

from __future__ import annotations

import os
from typing import List, Tuple


def _env_int(key: str, default: int) -> int:
    try:
        return int(os.getenv(key, str(default)))
    except ValueError:
        return default

def _env_float(key: str, default: float) -> float:
    try:
        return float(os.getenv(key, str(default)))
    except ValueError:
        return default

def _env_bool(key: str, default: bool) -> bool:
    v = os.getenv(key, "").lower()
    if v in ("1", "true", "yes"):
        return True
    if v in ("0", "false", "no"):
        return False
    return default


class ClipDetectionConfig:
    # ── Scoring weights ─────────────────────────────────────────────────────
    DENSITY_WEIGHT: float = _env_float("HORIZON_CLIP_DENSITY_WEIGHT", 0.20)
    PACING_WEIGHT: float = _env_float("HORIZON_CLIP_PACING_WEIGHT", 0.10)
    KEYWORD_WEIGHT: float = _env_float("HORIZON_CLIP_KEYWORD_WEIGHT", 0.20)
    SURPRISE_WEIGHT: float = _env_float("HORIZON_CLIP_SURPRISE_WEIGHT", 0.15)
    RHETORICAL_WEIGHT: float = _env_float("HORIZON_CLIP_RHETORICAL_WEIGHT", 0.15)
    ENERGY_WEIGHT: float = _env_float("HORIZON_CLIP_ENERGY_WEIGHT", 0.10)
    VIRAL_WEIGHT: float = _env_float("HORIZON_CLIP_VIRAL_WEIGHT", 0.10)

    # ── Score amplification ─────────────────────────────────────────────────
    # Multiply deviation from mean to spread score distribution
    SCORE_AMPLIFICATION: float = _env_float("HORIZON_SCORE_AMPLIFICATION", 1.8)
    # Floor all engagement scores above zero to this minimum
    SCORE_FLOOR: float = _env_float("HORIZON_SCORE_FLOOR", 0.02)

    # ── Silence detection ───────────────────────────────────────────────────
    SILENCE_THRESHOLD_SECONDS: float = _env_float("HORIZON_SILENCE_THRESHOLD", 1.5)
    SILENCE_HEAVY_THRESHOLD_SECONDS: float = _env_float("HORIZON_SILENCE_HEAVY_THRESHOLD", 4.0)
    SILENCE_SMOOTHING_WINDOW: int = _env_int("HORIZON_SILENCE_SMOOTHING_WINDOW", 3)

    # ── Speech density ──────────────────────────────────────────────────────
    DENSITY_MIN_WPS: float = _env_float("HORIZON_DENSITY_MIN_WPS", 1.0)
    DENSITY_MAX_WPS: float = _env_float("HORIZON_DENSITY_MAX_WPS", 5.0)
    DENSITY_IDEAL_WPS: float = _env_float("HORIZON_DENSITY_IDEAL_WPS", 2.5)
    DENSITY_TOLERANCE: float = _env_float("HORIZON_DENSITY_TOLERANCE", 1.5)

    # ── Keyword scoring ────────────────────────────────────────────────────
    HOOK_PHRASES: Tuple[str, ...] = (
        "did you know",
        "this is why",
        "nobody talks about",
        "imagine if",
        "the truth about",
        "what if i told you",
        "here's the thing",
        "the real reason",
        "you won't believe",
        "this one thing",
        "hold on",
        "wait until you",
        "check this out",
        "this changes everything",
        "here's why",
        "the secret to",
        "most people don't know",
        "try this",
        "have you ever",
        "this is insane",
    )
    KEYWORD_BONUS_PER_MATCH: float = _env_float("HORIZON_KEYWORD_BONUS", 0.12)
    KEYWORD_SCORE_CAP: float = _env_float("HORIZON_KEYWORD_SCORE_CAP", 0.8)
    KEYWORD_CONTEXT_WINDOW: int = _env_int("HORIZON_KEYWORD_CONTEXT_WINDOW", 2)

    # ── Pacing analysis ────────────────────────────────────────────────────
    PACING_VARIANCE_MULTIPLIER: float = _env_float("HORIZON_PACING_VARIANCE_MULT", 2.0)
    PACING_WINDOW: int = _env_int("HORIZON_PACING_WINDOW", 5)

    # ── Energy scoring ─────────────────────────────────────────────────────
    ENERGY_BOOST_HIGH_DENSITY: float = _env_float("HORIZON_ENERGY_BOOST_HIGH", 0.3)
    ENERGY_BOOST_KEYWORD: float = _env_float("HORIZON_ENERGY_BOOST_KEYWORD", 0.4)

    # ── Surprise detection ─────────────────────────────────────────────────
    # Minimum wps deviation from moving average to count as a surprise/spike
    SURPRISE_WPS_DEVIATION_THRESHOLD: float = _env_float("HORIZON_SURPRISE_WPS_DEV", 1.2)
    # Bonus for surprise segments
    SURPRISE_BONUS: float = _env_float("HORIZON_SURPRISE_BONUS", 0.25)

    # ── Rhetorical analysis ────────────────────────────────────────────────
    RHETORICAL_BONUS: float = _env_float("HORIZON_RHETORICAL_BONUS", 0.20)
    # Minimum consecutive segments with increasing density for escalation pattern
    ESCALATION_MIN_RUN: int = _env_int("HORIZON_ESCALATION_MIN_RUN", 3)
    ESCALATION_BONUS: float = _env_float("HORIZON_ESCALATION_BONUS", 0.15)

    # ── Viral scoring ──────────────────────────────────────────────────────
    VIRAL_HOOK_BONUS: float = _env_float("HORIZON_VIRAL_HOOK_BONUS", 0.2)
    VIRAL_PACING_VARIANCE_BONUS: float = _env_float("HORIZON_VIRAL_PACING_BONUS", 0.15)
    VIRAL_MULTIPLE_PEAKS_BONUS: float = _env_float("HORIZON_VIRAL_PEAKS_BONUS", 0.1)

    # ── Clip generation ────────────────────────────────────────────────────
    MIN_CLIP_DURATION: float = _env_float("HORIZON_MIN_CLIP_DURATION", 5.0)
    MAX_CLIP_DURATION: float = _env_float("HORIZON_MAX_CLIP_DURATION", 45.0)
    TARGET_CLIP_DURATION: float = _env_float("HORIZON_TARGET_CLIP_DURATION", 30.0)
    # Target durations for multi-duration generation (seconds). Comma-separated env var.
    CLIP_DURATIONS: Tuple[float, ...] = (15.0, 20.0, 30.0, 45.0)
    # Sliding window overlap fraction [0-1] — 0.3 = 30% overlap between consecutive windows
    SLIDING_WINDOW_OVERLAP: float = _env_float("HORIZON_SLIDING_WINDOW_OVERLAP", 0.3)
    # Maximum segments per cluster before forced splitting
    MAX_SEGMENTS_PER_CLUSTER: int = _env_int("HORIZON_MAX_SEGMENTS_PER_CLUSTER", 6)
    # Score threshold [0-1] to consider a segment worth including in a clip
    INCLUDABLE_SCORE_THRESHOLD: float = _env_float("HORIZON_INCLUDABLE_THRESHOLD", 0.12)
    # Score threshold [0-1] for merging adjacent segments
    MERGE_SCORE_THRESHOLD: float = _env_float("HORIZON_MERGE_THRESHOLD", 0.10)
    # Maximum gap (seconds) allowed between merged segments
    MAX_MERGE_GAP_SECONDS: float = _env_float("HORIZON_MAX_MERGE_GAP", 1.5)
    # Pad clip start/end by this many seconds
    CLIP_PADDING_SECONDS: float = _env_float("HORIZON_CLIP_PADDING", 0.5)

    # ── Overlap resolution ─────────────────────────────────────────────────
    # Overlap ratio threshold for soft penalty (not elimination)
    OVERLAP_RATIO_THRESHOLD: float = _env_float("HORIZON_OVERLAP_RATIO", 0.6)
    # Score multiplier applied to a clip that overlaps with a higher-scoring one
    OVERLAP_PENALTY_FACTOR: float = _env_float("HORIZON_OVERLAP_PENALTY", 0.75)
    # Maximum number of overlapping clips to keep per region
    MAX_OVERLAPPING_PER_REGION: int = _env_int("HORIZON_MAX_OVERLAP_REGION", 3)
    # ── Semantic diversity suppression ─────────────────────────────────────
    # Combined similarity threshold above which clips are considered near-duplicates
    SEMANTIC_SIMILARITY_THRESHOLD: float = _env_float("HORIZON_SEMANTIC_SIMILARITY", 0.82)
    # Heavy score penalty applied to near-duplicate clips (lower = more suppression)
    SEMANTIC_PENALTY_FACTOR: float = _env_float("HORIZON_SEMANTIC_PENALTY", 0.25)

    # ── Ranking ────────────────────────────────────────────────────────────
    MAX_CLIPS_TO_KEEP: int = _env_int("HORIZON_MAX_CLIPS", 25)
    MIN_ENGAGEMENT_SCORE: float = _env_float("HORIZON_MIN_ENGAGEMENT", 0.04)
    # Diversity bonus applied to clips that cover unique time ranges
    DIVERSITY_BONUS: float = _env_float("HORIZON_DIVERSITY_BONUS", 0.05)
    # Coverage novelty threshold — clips covering < NOVELTY_THRESHOLD new time get penalty
    NOVELTY_THRESHOLD: float = _env_float("HORIZON_NOVELTY_THRESHOLD", 0.3)

    # ── Exploration mode ───────────────────────────────────────────────────
    # When enabled, generates more candidates with looser thresholds
    EXPLORE_MODE: bool = _env_bool("HORIZON_EXPLORE_MODE", True)

    # ── Storage ────────────────────────────────────────────────────────────
    STORAGE_BASE: str = os.getenv("HORIZON_STORAGE_BASE", "")
    CLIPS_DIR: str = ""

    def __post_init__(self) -> None:
        if self.STORAGE_BASE:
            from pathlib import Path
            self.CLIPS_DIR = str(Path(self.STORAGE_BASE) / "clip_candidates")
        # Parse CLIP_DURATIONS from env var if provided
        raw = os.getenv("HORIZON_CLIP_DURATIONS")
        if raw:
            try:
                self.CLIP_DURATIONS = tuple(
                    float(d.strip()) for d in raw.split(",") if d.strip()
                )
            except ValueError:
                pass

    def validate(self) -> None:
        total_weight = (
            self.DENSITY_WEIGHT
            + self.PACING_WEIGHT
            + self.KEYWORD_WEIGHT
            + self.SURPRISE_WEIGHT
            + self.RHETORICAL_WEIGHT
            + self.ENERGY_WEIGHT
            + self.VIRAL_WEIGHT
        )
        if abs(total_weight - 1.0) > 0.01:
            raise ValueError(
                f"Scoring weights must sum to ~1.0, got {total_weight:.3f}"
            )
        if self.MIN_CLIP_DURATION > self.MAX_CLIP_DURATION:
            raise ValueError(
                f"MIN_CLIP_DURATION ({self.MIN_CLIP_DURATION}) > "
                f"MAX_CLIP_DURATION ({self.MAX_CLIP_DURATION})"
            )

    def load_hook_phrases_from_env(self) -> None:
        raw = os.getenv("HORIZON_HOOK_PHRASES")
        if raw:
            self.HOOK_PHRASES = tuple(
                p.strip().lower() for p in raw.split(",") if p.strip()
            )

    def load_rhetorical_patterns_from_env(self) -> None:
        raw = os.getenv("HORIZON_RHETORICAL_PATTERNS")
        if raw:
            # Comma-separated pattern types to enable
            pass  # Reserved for future granular control


default_config = ClipDetectionConfig()

# Tests must never reach real data (see infrastructure/test_guard.py).
if default_config.STORAGE_BASE:
    from infrastructure.test_guard import check_storage_path as _check_storage  # noqa: E402

    _check_storage(default_config.STORAGE_BASE, source="HORIZON_STORAGE_BASE")
