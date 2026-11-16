"""
downloader/youtube_downloader.py

YouTube media acquisition using yt-dlp.

Design principles:
- Downloads are atomic: partial files are staged in temp then moved on success.
- Only transient failures are retried with exponential backoff.
- No yt-dlp objects are stored -- each call creates a fresh context.
- Progress hooks emit structured log events, not print statements.
- Audio and video are always merged into a single MP4 for pipeline compatibility.
- JavaScript challenge support is checked before touching the network.
"""

from __future__ import annotations

import importlib.util
import re
import shutil
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from urllib.parse import urlsplit, urlunsplit

from ..config import AcquisitionConfig, default_config
from ..exceptions.acquisition_errors import DiskSpaceError, PartialDownloadError
from ..logging_config import get_logger

logger = get_logger("downloader.youtube")

_URL_PATTERN = re.compile(r"https?://[^\s'\"<>]+", re.IGNORECASE)
_SECRET_HEADER_PATTERN = re.compile(
    r"(?i)\b(cookie|set-cookie|authorization|x-api-key)\s*[:=]\s*[^\s]+"
)


@dataclass
class DownloadResult:
    success: bool
    video_path: Optional[Path] = None
    title: Optional[str] = None
    duration_seconds: Optional[float] = None
    thumbnail_url: Optional[str] = None
    error: Optional[str] = None
    error_code: Optional[str] = None
    retryable: bool = False
    attempt_count: int = 0
    elapsed_seconds: float = 0.0


@dataclass(frozen=True)
class FailureInfo:
    """A stable, user-facing classification of a download failure."""

    code: str
    message: str
    retryable: bool


def _failure(code: str, message: str, retryable: bool = False) -> FailureInfo:
    return FailureInfo(code=code, message=message, retryable=retryable)


def _access_denied_failure() -> FailureInfo:
    return _failure(
        "access_denied",
        "YouTube refused the media download (HTTP 403). ReelIQ does not "
        "bypass access controls. Check that yt-dlp and its challenge solver "
        "are current and that Node.js is available, then retry. If YouTube "
        "continues to block this network, upload the source file instead.",
        retryable=False,
    )


def _classify_ytdlp_error(error_str: str) -> FailureInfo:
    """Map yt-dlp error text to a stable code, message, and retry policy.

    Ordering matters: specific access failures are checked before generic
    network and 403 text. Unknown failures are deliberately not retried so a
    permanent problem cannot turn into a request loop.
    """
    low = (error_str or "").lower()

    if any(
        key in low
        for key in (
            "no supported javascript runtime",
            "signature solving failed",
            "n challenge solving failed",
            "challenge solver",
            "remote component challenge solver",
            "yt-dlp-ejs",
        )
    ):
        return _failure(
            "js_challenge_unavailable",
            "YouTube's JavaScript challenge could not be solved. Install the "
            "yt-dlp[default] extra (yt-dlp-ejs) and a Node.js 22+ or Deno "
            "runtime on PATH, then restart ReelIQ and retry.",
            retryable=False,
        )

    if any(key in low for key in ("private video", "video is private")):
        return _failure(
            "private_video",
            "This video is private or requires account access. ReelIQ does "
            "not sign in to YouTube accounts. Ask the owner for access or "
            "upload a file you are allowed to use.",
            retryable=False,
        )

    if any(
        key in low
        for key in ("age-restricted", "age restricted", "confirm your age")
    ):
        return _failure(
            "age_restricted",
            "This video is age-restricted and requires a signed-in account. "
            "ReelIQ does not bypass age gates. Upload a file you have "
            "legitimate access to instead.",
            retryable=False,
        )

    if any(
        key in low
        for key in (
            "not available in your country",
            "not available in your region",
            "geo-restricted",
            "geo restricted",
            "blocked in your country",
        )
    ):
        return _failure(
            "region_restricted",
            "This video is not available in this server's region. ReelIQ does "
            "not bypass regional restrictions. Upload the file if you have "
            "legitimate access to it.",
            retryable=False,
        )

    if any(
        key in low
        for key in (
            "sign in to confirm",
            "login required",
            "authentication required",
            "use --cookies",
            "cookies",
            "not a bot",
        )
    ):
        return _failure(
            "authentication_required",
            "YouTube requires sign-in or bot verification for this video. "
            "ReelIQ does not accept cookies or account credentials. Try a "
            "different public video or upload the file instead.",
            retryable=False,
        )

    if any(key in low for key in ("http error 429", "too many requests")):
        return _failure(
            "rate_limited",
            "YouTube is rate-limiting this server (HTTP 429). ReelIQ does not "
            "retry automatically. Wait a few minutes, then retry the project.",
            retryable=False,
        )

    if any(
        key in low
        for key in (
            "requested format is not available",
            "no video formats found",
            "only images are available",
            "format is not available",
        )
    ):
        return _failure(
            "format_unavailable",
            "The requested video format was not available from this source. "
            "Update yt-dlp and retry, or upload the source file instead.",
            retryable=False,
        )

    if any(
        key in low
        for key in (
            "video unavailable",
            "this video is unavailable",
            "has been removed",
            "no longer available",
            "has been terminated",
            "account associated with this video has been terminated",
            "incomplete youtube id",
            "does not exist",
        )
    ):
        return _failure(
            "video_unavailable",
            "This video is unavailable. It may have been removed, made "
            "private, or blocked by the platform.",
            retryable=False,
        )

    if any(key in low for key in ("http error 403", "forbidden", "access denied")):
        return _access_denied_failure()

    if any(key in low for key in ("timed out", "timeout", "read timed")):
        return _failure(
            "network_timeout",
            "The download timed out before it completed. This is usually "
            "temporary; retry the project.",
            retryable=True,
        )

    if any(
        key in low
        for key in (
            "connection reset",
            "connection aborted",
            "connection refused",
            "network is unreachable",
            "temporary failure",
            "name or service not known",
            "no address associated with hostname",  # transient DNS (errno -5), seen on real jobs
            "getaddrinfo",
            "remote end closed connection",
            "ssl",
            "http error 500",
            "http error 502",
            "http error 503",
            "http error 504",
            "unable to download webpage",
            "unable to connect",
        )
    ):
        return _failure(
            "network_error",
            "A temporary network error interrupted the download. Retry the "
            "project.",
            retryable=True,
        )

    if any(
        key in low
        for key in (
            "partial download",
            "downloaded file is empty",
            "no file found",
            "truncated",
        )
    ):
        return _failure(
            "incomplete_download",
            "yt-dlp reported success but did not produce a complete MP4. "
            "Incomplete files are never treated as media; retry the project.",
            retryable=True,
        )

    return _failure(
        "download_failed",
        "The download failed unexpectedly. Retry the project; if the problem "
        "persists, upload the source file instead.",
        retryable=False,
    )


def _sanitize_error(message: str) -> str:
    """Redact signed media URLs and credentials from log-bound text."""
    text = str(message or "").strip()

    def _redact_url(match: re.Match[str]) -> str:
        try:
            parts = urlsplit(match.group(0))
            host = parts.netloc.rsplit("@", 1)[-1]
            return urlunsplit((parts.scheme, host, parts.path, "", ""))
        except Exception:
            return "https://[redacted]"

    text = _URL_PATTERN.sub(_redact_url, text)
    text = _SECRET_HEADER_PATTERN.sub(r"\1=[redacted]", text)
    return text


def _available_js_runtimes(config: AcquisitionConfig) -> dict[str, dict]:
    """Return only JavaScript runtimes that actually exist on PATH."""
    raw = str(getattr(config, "YTDLP_JS_RUNTIMES", "node,deno") or "")
    names = [name.strip().lower() for name in raw.split(",") if name.strip()]
    runtimes: dict[str, dict] = {}
    for name in names:
        if shutil.which(name):
            runtimes[name] = {}
    return runtimes


def _runtime_failure(config: AcquisitionConfig) -> Optional[FailureInfo]:
    """Check the full yt-dlp YouTube runtime before making a request."""
    missing: list[str] = []
    if importlib.util.find_spec("yt_dlp_ejs") is None:
        missing.append("the yt-dlp-ejs challenge solver")
    if not _available_js_runtimes(config):
        missing.append("Node.js 22+ or Deno on PATH")
    if not missing:
        return None
    return _failure(
        "js_challenge_unavailable",
        "YouTube download support is incomplete: missing "
        + " and ".join(missing)
        + ". Install yt-dlp[default] and a supported JavaScript runtime, "
        "then restart ReelIQ and retry.",
        retryable=False,
    )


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
        DownloadResult -- never raises; errors are captured in the result.
    """
    try:
        import yt_dlp  # noqa: import inside function to allow mocking in tests
    except ImportError:
        return DownloadResult(
            success=False,
            error=(
                "yt-dlp is not installed. Install the project requirements "
                "(yt-dlp[default]) and retry."
            ),
            error_code="ytdlp_missing",
            retryable=False,
        )

    if video_id is None:
        video_id = str(uuid.uuid4())

    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        _check_disk_space(output_dir, config.MIN_FREE_DISK_BYTES)
    except DiskSpaceError as exc:
        return DownloadResult(
            success=False,
            error=str(exc),
            error_code="insufficient_disk_space",
            retryable=False,
        )
    except OSError as exc:
        return DownloadResult(
            success=False,
            error=f"Could not prepare the download directory: {exc}",
            error_code="storage_error",
            retryable=False,
        )

    runtime_failure = _runtime_failure(config)
    if runtime_failure is not None:
        logger.error(
            "YouTube runtime is incomplete: %s", runtime_failure.message
        )
        return DownloadResult(
            success=False,
            error=runtime_failure.message,
            error_code=runtime_failure.code,
            retryable=runtime_failure.retryable,
        )

    runtimes = _available_js_runtimes(config)

    # Stage downloads in a temp subdirectory to keep output_dir clean.
    stage_dir = output_dir / f".stage_{video_id}"
    stage_dir.mkdir(parents=True, exist_ok=True)

    # yt-dlp output template -- video_id prefix makes filenames deterministic.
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
        "continuedl": True,         # Resume genuinely transient partial downloads
        "noprogress": True,
        "js_runtimes": runtimes,
        "postprocessors": [
            {
                "key": "FFmpegVideoConvertor",
                "preferedformat": "mp4",
            }
        ],
    }

    # yt-dlp's ffmpeg_location expects a directory or binary path, not a bare
    # executable name. When FFMPEG_BINARY is just "ffmpeg" (the system PATH
    # default), omit the option so yt-dlp auto-detects ffmpeg from PATH.
    # Only set it when an explicit directory/binary path is configured.
    ffmpeg_location = Path(config.FFMPEG_BINARY)
    if ffmpeg_location.is_absolute() or ffmpeg_location.parent.name:
        ydl_opts["ffmpeg_location"] = config.FFMPEG_BINARY

    last_failure: Optional[FailureInfo] = None
    last_error: Optional[str] = None
    start_time = time.monotonic()
    max_attempts = max(1, int(config.DOWNLOAD_MAX_RETRIES))

    for attempt in range(1, max_attempts + 1):
        logger.info(
            f"Download attempt {attempt}/{max_attempts}",
            extra={"video_id": video_id, "source_url": url, "stage": "download"},
        )

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=True)

            if info is None:
                raise yt_dlp.utils.DownloadError(
                    "yt-dlp returned no info dict -- possibly a playlist URL"
                )

            title = info.get("title", "untitled")
            duration = float(info.get("duration", 0))
            thumbnail_url = info.get("thumbnail")

            downloaded_path = _find_downloaded_file(stage_dir, video_id)
            if not downloaded_path:
                raise PartialDownloadError(
                    f"Download reported success but no complete MP4 was found in {stage_dir}"
                )

            if downloaded_path.stat().st_size == 0:
                raise PartialDownloadError(
                    f"Downloaded file is empty: {downloaded_path}"
                )

            # Move from stage to the final destination only after a complete,
            # non-zero MP4 exists. A .part file can never reach this branch.
            final_path = output_dir / downloaded_path.name
            shutil.move(str(downloaded_path), str(final_path))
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
            last_error = _sanitize_error(str(exc))
            last_failure = _classify_ytdlp_error(str(exc))
        except PartialDownloadError as exc:
            last_error = _sanitize_error(str(exc))
            last_failure = _failure(
                "incomplete_download",
                "yt-dlp reported success but did not produce a complete MP4. "
                "Incomplete files are never treated as media; retry the project.",
                retryable=True,
            )
        except Exception as exc:
            last_error = _sanitize_error(str(exc))
            last_failure = _classify_ytdlp_error(str(exc))
            if last_failure.code == "download_failed":
                logger.warning(
                    "Unexpected download error: %s",
                    last_error[:300],
                    extra={"video_id": video_id, "stage": "download"},
                )

        logger.warning(
            "Download attempt %s failed (%s): %s",
            attempt,
            last_failure.code if last_failure else "download_failed",
            (last_error or "no detail")[:300],
            extra={"video_id": video_id, "stage": "download"},
        )

        if last_failure is None or not last_failure.retryable:
            break

        if attempt < max_attempts:
            delay = config.DOWNLOAD_RETRY_DELAY_SECONDS * (
                config.DOWNLOAD_RETRY_BACKOFF ** (attempt - 1)
            )
            logger.info(
                f"Retrying transient failure in {delay:.1f}s...",
                extra={"video_id": video_id, "stage": "download"},
            )
            time.sleep(delay)

    _safe_rmtree(stage_dir)

    failure = last_failure or _failure(
        "download_failed",
        "The download failed unexpectedly. Retry the project; if the problem "
        "persists, upload the source file instead.",
        retryable=False,
    )

    return DownloadResult(
        success=False,
        error=failure.message,
        error_code=failure.code,
        retryable=failure.retryable,
        attempt_count=attempt,
        elapsed_seconds=time.monotonic() - start_time,
    )


def _find_downloaded_file(directory: Path, video_id: str) -> Optional[Path]:
    """
    Locate the FINAL merged media file.

    Ignore intermediate and incomplete files such as:
      .f399.mp4
      .f140.m4a
      video.mp4.part
      video.mp4.ytdl
    """
    try:
        candidates = sorted(
            path
            for path in directory.iterdir()
            if path.is_file() and path.name.lower().startswith(video_id.lower())
        )
    except OSError:
        return None

    for candidate in candidates:
        name = candidate.name.lower()
        if ".part" in name or name.endswith((".ytdl", ".tmp", ".temp")):
            continue
        # Skip per-format intermediates such as .f399.mp4 and .f140.m4a.
        if ".f" in name:
            continue
        if candidate.suffix.lower() == ".mp4":
            return candidate

    return None


def _safe_rmtree(path: Path) -> None:
    """Remove a directory tree, silently ignoring errors."""
    try:
        if path.exists():
            shutil.rmtree(path, ignore_errors=True)
    except Exception:
        pass
