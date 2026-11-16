"""
Speaker diarization — identifies who speaks when.

Provides multiple backends with graceful degradation:
  1. PyAnnote Audio 3.x (best quality, requires HF token)
  2. VAD + speaker embedding + clustering (good, no auth)
  3. Energy-based VAD + MFCC clustering (basic, zero extra deps)
"""

from services.transcription_engine.diarization.speaker_diarizer import (
    SpeakerDiarizer,
    SpeakerSegment,
    SpeakerLabel,
)

__all__ = [
    "SpeakerDiarizer",
    "SpeakerSegment",
    "SpeakerLabel",
]
