"""
downloader/youtube_downloader.py

YouTube media acquisition using yt-dlp.

Design principles:
- Downloads are atomic: partial files are staged in temp then moved on success.
- Retries use exponential backoff.
- No yt-dlp objects are stored — each call creates a fresh context.
- Progress hooks emit structured log events, not print statements.
- Audio and video are always merged into a single MP4 for pipeline compatibility.
"""

from __future__ import annotations

import shutil
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from ..config import AcquisitionConfig, default_config
from ..exceptions.acquisition_errors import (
    DownloadError,
    DownloadTimeoutError,
    DiskSpaceError,
    NetworkError,
    PartialDownloadError,
    PrivateVideoError,
    UnavailableVideoError,
)
from ..logging_config import get_logger

logger = get_logger("downloader.youtube")


@dataclass
class DownloadResult:
    success: bool
    video_path: Optional[Path] = None
    title: Optional[str] = None
    duration_seconds: Optional[float] = None
    thumbnail_url: Optional[str] = None
    error: Optional[str] = None
    attempt_count: int = 0
    elapsed_seconds: float = 0.0


def _check_disk_space(directory: Path, min_bytes: int) -> None:
    """Raise DiskSpaceError if free space is below threshold."""
    try:
        usage = shutil.disk_usage(directory)
        if usage.free < min_bytes:
            raise DiskSpaceError(
                f"Insufficient disk space: {usage.free // (1024**2)} MB free, "
                f"need at least {min_bytes // (1024**2)} MB"
            )
    except FileNotFoundError:
        pass  # directory doesn't exist yet; will be created before download


def _make_progress_hook(video_id: str):
    """Returns a yt-dlp progress hook that emits structured log events."""

    def hook(d: dict) -> None:
        status = d.get("status")
        if status == "downloading":
            downloaded = d.get("downloaded_bytes", 0)
            total = d.get("total_bytes") or d.get("total_bytes_estimate", 0)
            speed = d.get("speed", 0) or 0
            eta = d.get("eta", 0) or 0

            if total:
                pct = (downloaded / total) * 100
                logger.debug(
                    f"Download progress: {pct:.1f}% "
                    f"({downloaded // 1024} KB / {total // 1024} KB) "
                    f"speed={speed // 1024} KB/s eta={eta}s",
                    extra={"video_id": video_id, "stage": "download"},
                )
        elif status == "finished":
            filename = d.get("filename", "")
            logger.info(
                f"Download stream finished: {Path(filename).name}",
                extra={"video_id": video_id, "stage": "download"},
            )
        elif status == "error":
            logger.error(
                "yt-dlp reported error during download",
                extra={"video_id": video_id, "stage": "download"},
            )

    return hook


def _classify_ytdlp_error(error_str: str) -> type:
    """Map yt-dlp error messages to typed exceptions."""
    low = error_str.lower()
    if any(k in low for k in ("private video", "sign in", "age-restricted", "login")):
        return PrivateVideoError
    if any(k in low for k in ("not available", "has been removed", "terminated", "blocked")):
        return UnavailableVideoError
    if any(k in low for k in ("timeout", "timed out", "read timed")):
        return DownloadTimeoutError
    if any(k in low for k in ("network", "connection", "resolve", "unreachable", "reset")):
        return NetworkError
    return DownloadError


def download_youtube_video(
    url: str,
    output_dir: Path,
    config: AcquisitionConfig = default_config,
    video_id: Optional[str] = None,
) -> DownloadResult:
    """
    Download a YouTube video to output_dir.

    Args:
        url: Normalised YouTube URL.
        output_dir: Directory to place the downloaded MP4.
        config: AcquisitionConfig instance.
        video_id: Optional pre-generated UUID for tracking.

    Returns:
        DownloadResult — never raises; errors are captured in the result.
    """
    try:
        import yt_dlp  # noqa: import inside function to allow mocking in tests
    except ImportError as exc:
        return DownloadResult(
            success=False,
            error="yt-dlp is not installed. Run: pip install yt-dlp",
        )

    if video_id is None:
        video_id = str(uuid.uuid4())

    output_dir.mkdir(parents=True, exist_ok=True)
    _check_disk_space(output_dir, config.MIN_FREE_DISK_BYTES)

    # Stage downloads in a temp subdirectory to keep output_dir clean
    stage_dir = output_dir / f".stage_{video_id}"
    stage_dir.mkdir(parents=True, exist_ok=True)

    # yt-dlp output template — video_id prefix makes filenames deterministic
    outtmpl = str(stage_dir / f"{video_id}.%(ext)s")

    ydl_opts = {
        "format": config.YTDLP_FORMAT,
        "outtmpl": outtmpl,
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": False,
        "progress_hooks": [_make_progress_hook(video_id)],
        "socket_timeout": config.DOWNLOAD_TIMEOUT_SECONDS,
        "retries": 0,               # We handle retries ourselves for better control
        "fragment_retries": 3,      # yt-dlp internal fragment retries are fine
        "continuedl": True,         # Resume partial downloads
        "noprogress": True,
        "postprocessors": [
            {
                "key": "FFmpegVideoConvertor",
                "preferedformat": "mp4",
            }
        ],
        "ffmpeg_location": config.FFMPEG_BINARY,
    }

    last_error: Optional[str] = None
    start_time = time.monotonic()

    for attempt in range(1, config.DOWNLOAD_MAX_RETRIES + 1):
        logger.info(
            f"Download attempt {attempt}/{config.DOWNLOAD_MAX_RETRIES}",
            extra={"video_id": video_id, "source_url": url, "stage": "download"},
        )

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=True)

            if info is None:
                raise DownloadError("yt-dlp returned no info dict — possibly a playlist URL")

            title = info.get("title", "untitled")
            duration = float(info.get("duration", 0))
            thumbnail_url = info.get("thumbnail")

            # Find the downloaded file
            downloaded_path = _find_downloaded_file(stage_dir, video_id)
            if not downloaded_path:
                raise PartialDownloadError(
                    f"Download reported success but no file found in {stage_dir}"
                )

            if downloaded_path.stat().st_size == 0:
                raise PartialDownloadError(
                    f"Downloaded file is empty: {downloaded_path}"
                )

            # Move from stage to final destination
            final_path = output_dir / downloaded_path.name
            shutil.move(str(downloaded_path), str(final_path))

            # Clean up stage directory
            _safe_rmtree(stage_dir)

            elapsed = time.monotonic() - start_time
            logger.info(
                f"Download complete: {title!r} ({elapsed:.1f}s)",
                extra={"video_id": video_id, "stage": "download"},
            )

            return DownloadResult(
                success=True,
                video_path=final_path,
                title=title,
                duration_seconds=duration,
                thumbnail_url=thumbnail_url,
                attempt_count=attempt,
                elapsed_seconds=elapsed,
            )

        except yt_dlp.utils.DownloadError as exc:
            last_error = str(exc)
            error_class = _classify_ytdlp_error(last_error)

            # Non-recoverable errors — don't retry
            if error_class in (PrivateVideoError, UnavailableVideoError):
                _safe_rmtree(stage_dir)
                return DownloadResult(
                    success=False,
                    error=last_error,
                    attempt_count=attempt,
                    elapsed_seconds=time.monotonic() - start_time,
                )

            logger.warning(
                f"Attempt {attempt} failed: {last_error[:200]}",
                extra={"video_id": video_id, "stage": "download"},
            )

        except Exception as exc:
            last_error = str(exc)
            logger.warning(
                f"Attempt {attempt} unexpected error: {last_error[:200]}",
                extra={"video_id": video_id, "stage": "download"},
            )

        if attempt < config.DOWNLOAD_MAX_RETRIES:
            delay = config.DOWNLOAD_RETRY_DELAY_SECONDS * (
                config.DOWNLOAD_RETRY_BACKOFF ** (attempt - 1)
            )
            logger.info(
                f"Retrying in {delay:.1f}s...",
                extra={"video_id": video_id, "stage": "download"},
            )
            time.sleep(delay)

    _safe_rmtree(stage_dir)

    return DownloadResult(
        success=False,
        error=last_error or "Download failed after all retries",
        attempt_count=config.DOWNLOAD_MAX_RETRIES,
        elapsed_seconds=time.monotonic() - start_time,
    )


def _find_downloaded_file(directory: Path, video_id: str) -> Optional[Path]:
    """
    Locate the FINAL merged media file.
    Ignore intermediate stream files like:
      .f399.mp4
      .f140.m4a
    """

    candidates = sorted(directory.glob(f"{video_id}*"))

    for c in candidates:

        name = c.name.lower()

        # Skip temporary/intermediate yt-dlp files
        if ".f" in name:
            continue

        if c.suffix.lower() == ".mp4":
            return c

    # fallback
    for c in candidates:
        if ".f" not in c.name.lower():
            return c

    return None


def _safe_rmtree(path: Path) -> None:
    """Remove a directory tree, silently ignoring errors."""
    try:
        if path.exists():
            shutil.rmtree(path, ignore_errors=True)
    except Exception:
        pass
