"""
Retention analysis — text-based engagement and hook detection.

Detects storytelling signals from transcript text:
  - Curiosity hooks
  - Emotional language
  - Pacing shifts
  - Payoff moments
  - Controversy/surprise signals
"""

from services.clip_detection_engine.retention.retention_scorer import (
    RetentionScorer,
    RetentionSignals,
)

__all__ = ["RetentionScorer", "RetentionSignals"]
