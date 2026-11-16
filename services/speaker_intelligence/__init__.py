"""
services/speaker_intelligence — Speaker Intelligence Engine.

Normalises raw diarization speaker IDs into stable canonical profiles,
groups transcript segments into speaking turns, and classifies speaker
roles using deterministic heuristics from the ContentProcessingProfile.

V1 is purely heuristic — no ML models required. Designed for future ML
replacement via the same SpeakerLayer output contract.

Consumers: rendering engine (smart crop, subtitle styling), analytics,
future personality/emotion modules.
"""

from __future__ import annotations

from .models import (
    SpeakerConfig,
    SpeakerLayer,
    SpeakerProfile,
    SpeakerRole,
    SpeakerTurn,
)

__all__ = [
    "SpeakerConfig",
    "SpeakerLayer",
    "SpeakerProfile",
    "SpeakerRole",
    "SpeakerTurn",
]
