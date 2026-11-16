"""
entrypoint.py

Public API for the video_acquisition module.

This is the ONLY file that downstream services should import from.
All internal submodules are implementation details.

Usage:
    from services.video_acquisition.entrypoint import acquire_from_youtube, acquire_from_local

Both functions return a MediaObject (from contracts/media_contracts.py).
On failure, status=FAILED and error_message is populated — they never raise.

For pipeline integration, check:
    result.status == MediaStatus.READY
before passing to downstream modules.
"""

from __future__ import annotations

import shutil
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .config import AcquisitionConfig, default_config
from .contracts.media_contracts import (
    AudioInfo,
    MediaObject,
    MediaStatus,
    Resolution,
    SourceType,
    VideoInfo,
)
from .downloader.youtube_downloader import download_youtube_video
from .exceptions.acquisition_errors import (
    AcquisitionError,
    MetadataExtractionError,
)
from .logging_config import configure_logging, get_logger
from .metadata.extractor import (
    extract_audio_info,
    extract_duration,
    extract_title_from_probe,
    extract_video_info,
    probe_media,
)
from .metadata.thumbnail_handler import extract_thumbnail
from .normalizers.media_normalizer import (
    extract_audio_track,
    normalise_media,
)
from .temp_manager.file_tracker import TempFileTracker, default_tracker, purge_stale_temp_dirs
from .validators.media_validator import validate_media_file
from .validators.url_validator import classify_url

logger = get_logger("entrypoint")

# Ensure logging is configured when the module is imported
configure_logging()


def acquire_from_youtube(
    url: str,
    config: AcquisitionConfig = default_config,
    tracker: TempFileTracker = default_tracker,
    extract_audio: bool = True,
    video_id: Optional[str] = None,
) -> MediaObject:
    """
    Full acquisition pipeline for a YouTube URL.

    Stages:
      1. URL validation
      2. Disk space check (inside downloader)
      3. Download with retries
      4. Media integrity validation
      5. Metadata extraction (ffprobe)
      6. Media normalisation
      7. Audio track extraction
      8. Thumbnail generation
      9. MediaObject assembly

    Args:
        url: Raw user-provided YouTube URL.
        config: AcquisitionConfig (uses defaults if not provided).
        tracker: TempFileTracker for cleanup management.
        extract_audio: If True, also extract a WAV audio track (for transcription).

    Returns:
        MediaObject with status=READY on success, status=FAILED on error.
        Never raises.
    """
    video_id = video_id or str(uuid.uuid4())
    start_time = time.monotonic()
    stage_times: dict[str, float] = {}

    logger.info(
        f"Starting acquisition",
        extra={"video_id": video_id, "source_url": url, "stage": "init"},
    )

    config.ensure_directories()
    purge_stale_temp_dirs(config.TEMP_DIR, max_age_hours=24)

    # ── Stage 1: URL Validation ────────────────────────────────────────────────
    url_result = classify_url(url)
    if not url_result.is_valid:
        logger.error(
            f"URL validation failed: {url_result.error}",
            extra={"video_id": video_id, "stage": "url_validation"},
        )
        return _failed_media_object(
            video_id=video_id,
            source_url=url,
            source_type=SourceType.YOUTUBE,
            error=url_result.error or "Invalid URL",
            error_code="invalid_url",
        )

    normalised_url = url_result.normalised_url or url

    # ── Stage 2: Download ──────────────────────────────────────────────────────
    logger.info(
        f"Downloading: {normalised_url}",
        extra={"video_id": video_id, "stage": "download"},
    )

    t0 = time.monotonic()
    download_result = download_youtube_video(
        url=normalised_url,
        output_dir=config.MEDIA_DIR,
        config=config,
        video_id=video_id,
    )
    stage_times["download_ms"] = (time.monotonic() - t0) * 1000

    if not download_result.success or not download_result.video_path:
        logger.error(
            f"Download failed: {download_result.error}",
            extra={"video_id": video_id, "stage": "download"},
        )
        return _failed_media_object(
            video_id=video_id,
            source_url=normalised_url,
            source_type=SourceType.YOUTUBE,
            error=download_result.error or "Download failed",
            error_code=download_result.error_code or "download_failed",
            error_recoverable=download_result.retryable,
        )

    raw_video_path = download_result.video_path
    tracker.register(video_id, raw_video_path)

    # ── Stage 3: Media Integrity Validation ────────────────────────────────────
    t0 = time.monotonic()
    validation = validate_media_file(raw_video_path, config.FFPROBE_BINARY)
    stage_times["validation_ms"] = (time.monotonic() - t0) * 1000
    if not validation.is_valid:
        logger.error(
            f"Media validation failed: {validation.error}",
            extra={"video_id": video_id, "stage": "validation"},
        )
        return _failed_media_object(
            video_id=video_id,
            source_url=normalised_url,
            source_type=SourceType.YOUTUBE,
            error=validation.error or "Media integrity check failed",
            error_code="media_integrity_failed",
        )

    # ── Stage 4: Metadata Extraction ───────────────────────────────────────────
    t0 = time.monotonic()
    try:
        probe = probe_media(raw_video_path, config.FFPROBE_BINARY)
        video_info = extract_video_info(probe)
        audio_info = extract_audio_info(probe)
        duration = extract_duration(probe)
        probe_title = extract_title_from_probe(probe)
    except MetadataExtractionError as exc:
        logger.error(
            f"Metadata extraction failed: {exc}",
            extra={"video_id": video_id, "stage": "metadata"},
        )
        return _failed_media_object(
            video_id=video_id,
            source_url=normalised_url,
            source_type=SourceType.YOUTUBE,
            error=str(exc),
            error_code="metadata_extraction_failed",
        )
    else:
        stage_times["metadata_ms"] = (time.monotonic() - t0) * 1000

    title = download_result.title or probe_title or "untitled"
    original_resolution = video_info.resolution

    # ── Stage 5: Media Normalisation ───────────────────────────────────────────
    normalised_path = config.MEDIA_DIR / f"{video_id}_normalised.mp4"
    t0 = time.monotonic()

    try:
        norm_result = normalise_media(
            input_path=raw_video_path,
            output_path=normalised_path,
            config=config,
        )
    except (AcquisitionError, Exception) as exc:
        logger.error(
            f"Normalisation failed: {exc}",
            extra={"video_id": video_id, "stage": "normalise"},
        )
        return _failed_media_object(
            video_id=video_id,
            source_url=normalised_url,
            source_type=SourceType.YOUTUBE,
            error=str(exc),
            error_code="normalization_failed",
        )
    else:
        stage_times["normalise_ms"] = (time.monotonic() - t0) * 1000

    # Re-probe after normalisation to get accurate final metadata
    try:
        final_probe = probe_media(norm_result.output_path, config.FFPROBE_BINARY)
        final_video_info = extract_video_info(final_probe)
        final_audio_info = extract_audio_info(final_probe)
    except Exception as exc:
        logger.warning(
            f"Post-normalisation probe failed, using pre-norm metadata: {exc}",
            extra={"video_id": video_id, "stage": "normalise"},
        )
        final_video_info = video_info
        final_audio_info = audio_info

    # Clean up raw download if a separate normalised file was created
    if norm_result.was_required and raw_video_path != norm_result.output_path:
        _safe_unlink(raw_video_path)

    # ── Stage 6: Audio Track Extraction ───────────────────────────────────────
    audio_path: Optional[Path] = None
    if extract_audio and validation.has_audio:
        audio_path = config.AUDIO_DIR / f"{video_id}.wav"
        t0 = time.monotonic()
        try:
            extract_audio_track(norm_result.output_path, audio_path, config)
        except AcquisitionError as exc:
            logger.warning(
                f"Audio extraction failed (non-fatal): {exc}",
                extra={"video_id": video_id, "stage": "audio_extract"},
            )
            audio_path = None  # Non-fatal — transcription can fall back to video
        else:
            stage_times["audio_extract_ms"] = (time.monotonic() - t0) * 1000

    # ── Stage 7: Thumbnail Generation ─────────────────────────────────────────
    thumbnail_path: Optional[Path] = None
    thumb_output = config.THUMBNAIL_DIR / f"{video_id}.jpg"
    t0 = time.monotonic()

    try:
        extract_thumbnail(
            video_path=norm_result.output_path,
            output_path=thumb_output,
            timestamp_offset=min(config.THUMBNAIL_TIMESTAMP_OFFSET, duration * 0.1),
            width=config.THUMBNAIL_WIDTH,
            ffmpeg_bin=config.FFMPEG_BINARY,
            ffmpeg_log_level=config.FFMPEG_LOG_LEVEL,
        )
        thumbnail_path = thumb_output
    except AcquisitionError as exc:
        logger.warning(
            f"Thumbnail extraction failed (non-fatal): {exc}",
            extra={"video_id": video_id, "stage": "thumbnail"},
        )
    else:
        stage_times["thumbnail_ms"] = (time.monotonic() - t0) * 1000

    # ── Stage 8: Assemble MediaObject ──────────────────────────────────────────
    elapsed = time.monotonic() - start_time

    media_obj = MediaObject(
        video_id=video_id,
        source_type=SourceType.YOUTUBE,
        source_url=normalised_url,
        title=title,
        duration_seconds=duration,
        video=final_video_info,
        audio=final_audio_info,
        local_video_path=str(norm_result.output_path.resolve()),
        local_audio_path=str(audio_path.resolve()) if audio_path else None,
        thumbnail_path=str(thumbnail_path.resolve()) if thumbnail_path else None,
        status=MediaStatus.READY,
        original_resolution=original_resolution,
        was_normalized=norm_result.was_required,
        download_duration_seconds=elapsed,
    )

    stage_times["total_ms"] = round((time.monotonic() - start_time) * 1000, 1)

    logger.info(
        f"Acquisition complete: {title!r} "
        f"[{final_video_info.resolution}] "
        f"{duration:.0f}s "
        f"(pipeline took {elapsed:.1f}s)",
        extra={
            "video_id": video_id,
            "stage": "complete",
            "pipeline_duration_ms": stage_times["total_ms"],
            "stage_timing_ms": stage_times,
            "was_normalized": norm_result.was_required,
            "output_size_mb": round(
                norm_result.output_path.stat().st_size / (1024 * 1024), 1
            ),
        },
    )

    return media_obj


def acquire_from_local(
    file_path: Path,
    title: Optional[str] = None,
    config: AcquisitionConfig = default_config,
    extract_audio: bool = True,
    video_id: Optional[str] = None,
) -> MediaObject:
    """
    Acquisition pipeline for a locally-uploaded file.

    Skips download stage. Runs validation, normalisation, and metadata extraction.

    Args:
        file_path: Absolute path to the local video file.
        title: Optional display name (defaults to filename stem).
        config: AcquisitionConfig instance.
        extract_audio: If True, extract WAV audio track.

    Returns:
        MediaObject with status=READY on success, status=FAILED on error.
        Never raises.
    """
    video_id = video_id or str(uuid.uuid4())
    start_time = time.monotonic()
    stage_times: dict[str, float] = {}

    logger.info(
        f"Starting local acquisition: {file_path.name}",
        extra={"video_id": video_id, "stage": "init"},
    )

    config.ensure_directories()

    if not file_path.exists():
        return _failed_media_object(
            video_id=video_id,
            source_type=SourceType.LOCAL,
            error=f"File not found: {file_path}",
            error_code="source_not_found",
        )

    if not file_path.is_absolute():
        file_path = file_path.resolve()

    display_title = title or file_path.stem

    # Validate
    t0 = time.monotonic()
    validation = validate_media_file(file_path, config.FFPROBE_BINARY)
    stage_times["validation_ms"] = (time.monotonic() - t0) * 1000
    if not validation.is_valid:
        return _failed_media_object(
            video_id=video_id,
            source_type=SourceType.LOCAL,
            error=validation.error or "Media validation failed",
            error_code="media_integrity_failed",
        )

    # Metadata
    t0 = time.monotonic()
    try:
        probe = probe_media(file_path, config.FFPROBE_BINARY)
        video_info = extract_video_info(probe)
        audio_info = extract_audio_info(probe)
        duration = extract_duration(probe)
    except MetadataExtractionError as exc:
        return _failed_media_object(
            video_id=video_id,
            source_type=SourceType.LOCAL,
            error=str(exc),
            error_code="metadata_extraction_failed",
        )
    else:
        stage_times["metadata_ms"] = (time.monotonic() - t0) * 1000

    original_resolution = video_info.resolution

    # Normalise
    normalised_path = config.MEDIA_DIR / f"{video_id}_normalised.mp4"
    t0 = time.monotonic()
    try:
        norm_result = normalise_media(file_path, normalised_path, config)
    except AcquisitionError as exc:
        return _failed_media_object(
            video_id=video_id,
            source_type=SourceType.LOCAL,
            error=str(exc),
            error_code="normalization_failed",
        )
    else:
        stage_times["normalise_ms"] = (time.monotonic() - t0) * 1000

    # Re-probe
    try:
        final_probe = probe_media(norm_result.output_path, config.FFPROBE_BINARY)
        final_video_info = extract_video_info(final_probe)
        final_audio_info = extract_audio_info(final_probe)
    except Exception:
        final_video_info = video_info
        final_audio_info = audio_info

    # Audio
    audio_path: Optional[Path] = None
    if extract_audio and validation.has_audio:
        audio_path = config.AUDIO_DIR / f"{video_id}.wav"
        t0 = time.monotonic()
        try:
            extract_audio_track(norm_result.output_path, audio_path, config)
        except AcquisitionError:
            audio_path = None
        else:
            stage_times["audio_extract_ms"] = (time.monotonic() - t0) * 1000

    # Thumbnail
    thumbnail_path: Optional[Path] = None
    thumb_output = config.THUMBNAIL_DIR / f"{video_id}.jpg"
    t0 = time.monotonic()
    try:
        extract_thumbnail(
            video_path=norm_result.output_path,
            output_path=thumb_output,
            timestamp_offset=min(config.THUMBNAIL_TIMESTAMP_OFFSET, duration * 0.1),
            width=config.THUMBNAIL_WIDTH,
            ffmpeg_bin=config.FFMPEG_BINARY,
            ffmpeg_log_level=config.FFMPEG_LOG_LEVEL,
        )
        thumbnail_path = thumb_output
    except AcquisitionError:
        pass
    else:
        stage_times["thumbnail_ms"] = (time.monotonic() - t0) * 1000

    elapsed = time.monotonic() - start_time
    stage_times["total_ms"] = round(elapsed * 1000, 1)

    logger.info(
        f"Local acquisition complete: {display_title!r} "
        f"[{final_video_info.resolution}] "
        f"{duration:.0f}s "
        f"(pipeline took {elapsed:.1f}s)",
        extra={
            "video_id": video_id,
            "stage": "complete",
            "pipeline_duration_ms": stage_times.get("total_ms", 0),
            "stage_timing_ms": stage_times,
            "was_normalized": norm_result.was_required,
            "output_size_mb": round(
                norm_result.output_path.stat().st_size / (1024 * 1024), 1
            ),
        },
    )

    return MediaObject(
        video_id=video_id,
        source_type=SourceType.LOCAL,
        source_url=None,
        title=display_title,
        duration_seconds=duration,
        video=final_video_info,
        audio=final_audio_info,
        local_video_path=str(norm_result.output_path.resolve()),
        local_audio_path=str(audio_path.resolve()) if audio_path else None,
        thumbnail_path=str(thumbnail_path.resolve()) if thumbnail_path else None,
        status=MediaStatus.READY,
        original_resolution=original_resolution,
        was_normalized=norm_result.was_required,
        download_duration_seconds=elapsed,
    )


# ── Internal helpers ───────────────────────────────────────────────────────────

def _failed_media_object(
    video_id: str,
    source_type: SourceType,
    error: str,
    source_url: Optional[str] = None,
    error_code: Optional[str] = None,
    error_recoverable: bool = False,
) -> MediaObject:
    """Construct a minimal FAILED MediaObject for error propagation."""
    return MediaObject(
        video_id=video_id,
        source_type=source_type,
        source_url=source_url,
        title="unknown",
        duration_seconds=1,          # Pydantic requires > 0; placeholder
        video=VideoInfo(
            codec="unknown",
            fps=1.0,
            resolution=Resolution(width=1, height=1),
        ),
        local_video_path=str(Path("failed_media.mp4").resolve()),  # placeholder; status=FAILED means don't use
        status=MediaStatus.FAILED,
        error_message=error,
        error_code=error_code,
        error_recoverable=error_recoverable,
    )


def _safe_unlink(path: Path) -> None:
    try:
        if path.exists():
            path.unlink()
    except Exception:
        pass
