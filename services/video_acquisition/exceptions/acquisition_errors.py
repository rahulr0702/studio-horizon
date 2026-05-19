"""
exceptions/acquisition_errors.py

Isolated exception hierarchy for video_acquisition.
Every raised exception in this module should be a subclass of
AcquisitionError so callers can catch at the right granularity.

Downstream services should NEVER import internal exception classes —
they receive a MediaObject with status=FAILED and error_message set.
"""


class AcquisitionError(Exception):
    """Base exception for all video_acquisition failures."""

    def __init__(self, message: str, recoverable: bool = False) -> None:
        super().__init__(message)
        self.recoverable = recoverable


# ── Validation ────────────────────────────────────────────────────────────────

class ValidationError(AcquisitionError):
    """Input did not pass pre-flight checks."""


class InvalidURLError(ValidationError):
    """URL is malformed or not a supported platform."""


class UnsupportedPlatformError(ValidationError):
    """URL is valid but the platform is not yet supported."""


class PrivateVideoError(ValidationError):
    """Video exists but requires authentication."""


class UnavailableVideoError(ValidationError):
    """Video has been removed or is geo-restricted."""


class UnsupportedFormatError(ValidationError):
    """Media container or codec is not supported by the pipeline."""


# ── Download ──────────────────────────────────────────────────────────────────

class DownloadError(AcquisitionError):
    """Generic download failure."""


class NetworkError(DownloadError):
    """Network connectivity issue during download."""

    def __init__(self, message: str) -> None:
        super().__init__(message, recoverable=True)


class DownloadTimeoutError(DownloadError):
    """Download stalled and exceeded the timeout threshold."""

    def __init__(self, message: str) -> None:
        super().__init__(message, recoverable=True)


class PartialDownloadError(DownloadError):
    """
    Download completed but the file is truncated.
    Marked recoverable — a retry may succeed.
    """

    def __init__(self, message: str) -> None:
        super().__init__(message, recoverable=True)


class DiskSpaceError(DownloadError):
    """Insufficient disk space to complete the download."""


# ── Media Integrity ───────────────────────────────────────────────────────────

class MediaIntegrityError(AcquisitionError):
    """Downloaded file failed integrity or probe checks."""


class CorruptedMediaError(MediaIntegrityError):
    """FFprobe could not read the file or reported corruption."""


class MissingAudioTrackError(MediaIntegrityError):
    """Video has no audio track (may be acceptable in some workflows)."""


# ── FFmpeg / Processing ───────────────────────────────────────────────────────

class FFmpegError(AcquisitionError):
    """FFmpeg subprocess returned a non-zero exit code."""

    def __init__(self, message: str, returncode: int = -1, stderr: str = "") -> None:
        super().__init__(message)
        self.returncode = returncode
        self.stderr = stderr


class NormalizationError(AcquisitionError):
    """Media normalization step failed."""


# ── Metadata ──────────────────────────────────────────────────────────────────

class MetadataExtractionError(AcquisitionError):
    """ffprobe or yt-dlp metadata extraction failed."""


# ── Storage ───────────────────────────────────────────────────────────────────

class StorageError(AcquisitionError):
    """File-system operation failed."""


class TempDirectoryError(StorageError):
    """Could not create or access the temporary working directory."""
