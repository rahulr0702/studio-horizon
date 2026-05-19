"""
clip_detection_errors.py

Typed exception hierarchy for clip_detection_engine.
Zero internal imports — safe to import from anywhere.
"""

from __future__ import annotations


class ClipDetectionError(Exception):
    """Base exception for all clip_detection_engine failures."""
    def __init__(self, message: str, recoverable: bool = False) -> None:
        super().__init__(message)
        self.recoverable = recoverable


class InvalidMediaObjectError(ClipDetectionError):
    """MediaObject is in FAILED state or missing required fields."""

class InvalidTranscriptError(ClipDetectionError):
    """TranscriptResult is empty or missing required fields."""

class EmptyTranscriptError(ClipDetectionError):
    """Transcript has no segments — cannot detect clips."""
    def __init__(self, message: str) -> None:
        super().__init__(message, recoverable=True)

class NoClipsFoundError(ClipDetectionError):
    """No viable clips could be extracted from the transcript."""
    def __init__(self, message: str) -> None:
        super().__init__(message, recoverable=True)

class ScoringError(ClipDetectionError):
    """Failure during scoring pipeline."""

class SegmentationError(ClipDetectionError):
    """Failure during clip segmentation."""

class RankingError(ClipDetectionError):
    """Failure during clip ranking."""
