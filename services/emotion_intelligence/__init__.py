"""
services/emotion_intelligence — Emotion Intelligence Engine.

Answers the question "how emotionally intense is each semantic segment?"
by computing emotional energy from prosody, audio events, speaker
dynamics, scene types, and content type baselines.

V1 is purely heuristic — no ML models required. Designed for future
ML replacement (speech emotion recognition, multimodal transformers)
via the same EmotionLayer output contract.

Consumers: Story Intelligence, clip generation (energy-aware selection),
rendering engine (emotional pacing), analytics.
"""

from __future__ import annotations

from .models import (
    EmotionConfig,
    EmotionLayer,
    EmotionProfile,
    EmotionSegment,
    EnergyState,
)

__all__ = [
    "EmotionConfig",
    "EmotionLayer",
    "EmotionProfile",
    "EmotionSegment",
    "EnergyState",
]
