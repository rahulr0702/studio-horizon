"""
exceptions/transcription_errors.py

Typed exception hierarchy for transcription_engine.
Zero internal imports — safe to import from anywhere in the codebase.
"""
from __future__ import annotations


class TranscriptionError(Exception):
    """Base exception for all transcription_engine failures."""
    def __init__(self, message: str, recoverable: bool = False) -> None:
        super().__init__(message)
        self.recoverable = recoverable


# ── Input / Validation ─────────────────────────────────────────────────────────
class InvalidMediaObjectError(TranscriptionError):
    """MediaObject is in FAILED state or missing required fields."""

class AudioFileNotFoundError(TranscriptionError):
    """Audio/video file referenced by MediaObject does not exist on disk."""

class UnsupportedAudioFormatError(TranscriptionError):
    """Audio format cannot be processed by the transcription backend."""

class EmptyAudioError(TranscriptionError):
    """Audio is silent or too short to transcribe. Recoverable — caller may emit empty transcript."""
    def __init__(self, message: str) -> None:
        super().__init__(message, recoverable=True)

# ── Model ──────────────────────────────────────────────────────────────────────
class ModelLoadError(TranscriptionError):
    """Whisper model could not be loaded (missing files, OOM, corrupt weights)."""

class ModelNotReadyError(TranscriptionError):
    """Model instance exists but is not in a usable state."""

class UnsupportedModelError(TranscriptionError):
    """Requested model name is not in the supported set."""

# ── Transcription runtime ──────────────────────────────────────────────────────
class TranscriptionRuntimeError(TranscriptionError):
    """faster-whisper raised an unexpected error during transcription."""

class TranscriptionTimeoutError(TranscriptionError):
    """Transcription exceeded the configured time limit."""
    def __init__(self, message: str) -> None:
        super().__init__(message, recoverable=True)

class InterruptedTranscriptionError(TranscriptionError):
    """Transcription was interrupted externally. Recoverable."""
    def __init__(self, message: str) -> None:
        super().__init__(message, recoverable=True)

class SegmentProcessingError(TranscriptionError):
    """A specific segment failed processing. Non-fatal if isolated."""
    def __init__(self, message: str) -> None:
        super().__init__(message, recoverable=True)

# ── Output / Formatting ────────────────────────────────────────────────────────
class TranscriptFormattingError(TranscriptionError):
    """Failed to serialise or format transcript output."""

class SRTGenerationError(TranscriptFormattingError):
    """SRT subtitle generation failed."""

class VTTGenerationError(TranscriptFormattingError):
    """WebVTT generation failed."""

class TranscriptStorageError(TranscriptionError):
    """Could not write transcript output to disk."""
