"""
config.py

Runtime configuration for video_acquisition.

All values are read from environment variables with safe defaults.
This makes the module compatible with:
  - local development (no env setup required)
  - Docker containers
  - future cloud deployments
  - CI/CD pipelines

Do NOT hardcode paths or credentials here.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path


def _env_int(key: str, default: int) -> int:
    try:
        return int(os.getenv(key, str(default)))
    except ValueError:
        return default


def _env_float(key: str, default: float) -> float:
    try:
        return float(os.getenv(key, str(default)))
    except ValueError:
        return default


def _env_bool(key: str, default: bool) -> bool:
    val = os.getenv(key, "").lower()
    if val in ("1", "true", "yes"):
        return True
    if val in ("0", "false", "no"):
        return False
    return default


class AcquisitionConfig:
    """
    Centralised configuration object.
    Instantiate once and pass into submodules — avoids scattered os.getenv calls.
    """

    # ── Storage ────────────────────────────────────────────────────────────────
    # Base directory for all temporary and working files
    STORAGE_BASE: Path = Path(
        os.getenv(
            "HORIZON_STORAGE_BASE",
            str(Path(__file__).resolve().parents[2] / "data" / "reeliq"),
        )
    )

    TEMP_DIR: Path = STORAGE_BASE / "temp"
    MEDIA_DIR: Path = STORAGE_BASE / "media"
    THUMBNAIL_DIR: Path = STORAGE_BASE / "thumbnails"
    AUDIO_DIR: Path = STORAGE_BASE / "audio"

    # ── Download ───────────────────────────────────────────────────────────────
    DOWNLOAD_TIMEOUT_SECONDS: int = _env_int("HORIZON_DOWNLOAD_TIMEOUT", 300)
    DOWNLOAD_MAX_RETRIES: int = _env_int("HORIZON_DOWNLOAD_MAX_RETRIES", 3)
    DOWNLOAD_RETRY_DELAY_SECONDS: float = _env_float("HORIZON_DOWNLOAD_RETRY_DELAY", 2.0)
    DOWNLOAD_RETRY_BACKOFF: float = _env_float("HORIZON_DOWNLOAD_RETRY_BACKOFF", 2.0)

    # JavaScript runtime(s) yt-dlp may use for YouTube signature/challenge
    # solving. Only runtimes actually present on PATH are passed to yt-dlp.
    # Comma-separated names, for example "node,deno". Node 22+ is recommended.
    YTDLP_JS_RUNTIMES: str = os.getenv(
        "HORIZON_YTDLP_JS_RUNTIMES", "node,deno"
    )

    # ── Quality ────────────────────────────────────────────────────────────────
    # yt-dlp format selector — prefer 1080p h264, fallback to best available.
    # "ext=mp4" alone is not h264: YouTube also serves AV1 in mp4, and yt-dlp
    # ranks AV1 first. Decoding AV1 to re-encode it made normalisation of real
    # 7-9 minute videos exceed the 30-minute timeout (cycle 5).
    YTDLP_FORMAT: str = os.getenv(
        "HORIZON_YTDLP_FORMAT",
        "bestvideo[vcodec^=avc1][height<=1080]+bestaudio[ext=m4a]"
        "/bestvideo[ext=mp4][height<=1080]+bestaudio[ext=m4a]"
        "/bestvideo[height<=1080]+bestaudio"
        "/best[height<=1080]"
        "/best",
    )

    # ── Normalisation ──────────────────────────────────────────────────────────
    # Target FPS for normalised output (0 = preserve original)
    NORMALIZE_TARGET_FPS: int = _env_int("HORIZON_NORMALIZE_FPS", 0)
    NORMALIZE_TARGET_AUDIO_SAMPLE_RATE: int = _env_int("HORIZON_NORMALIZE_SAMPLE_RATE", 44100)
    NORMALIZE_TARGET_AUDIO_CHANNELS: int = _env_int("HORIZON_NORMALIZE_CHANNELS", 2)

    # FFmpeg codec for normalised container
    NORMALIZE_VIDEO_CODEC: str = os.getenv("HORIZON_NORMALIZE_VIDEO_CODEC", "libx264")
    NORMALIZE_AUDIO_CODEC: str = os.getenv("HORIZON_NORMALIZE_AUDIO_CODEC", "aac")
    NORMALIZE_CONTAINER: str = os.getenv("HORIZON_NORMALIZE_CONTAINER", "mp4")

    # Pixel format for normalised output (max compatibility)
    NORMALIZE_PIXEL_FORMAT: str = os.getenv("HORIZON_NORMALIZE_PIX_FMT", "yuv420p")

    # Video encoding quality
    NORMALIZE_VIDEO_PRESET: str = os.getenv("HORIZON_NORMALIZE_PRESET", "fast")
    NORMALIZE_VIDEO_CRF: int = _env_int("HORIZON_NORMALIZE_CRF", 18)

    # Encoder hardware strategy (future: nvenc, cuda, vaapi)
    ENCODER_STRATEGY: str = os.getenv("HORIZON_ENCODER_STRATEGY", "software")

    # Normalisation timeout (default 30 minutes)
    NORMALIZE_TIMEOUT_SECONDS: int = _env_int("HORIZON_NORMALIZE_TIMEOUT", 1800)

    # Audio extraction timeout (default 10 minutes)
    AUDIO_EXTRACT_TIMEOUT_SECONDS: int = _env_int("HORIZON_AUDIO_EXTRACT_TIMEOUT", 600)

    # ── Thumbnail ──────────────────────────────────────────────────────────────
    THUMBNAIL_TIMESTAMP_OFFSET: float = _env_float("HORIZON_THUMBNAIL_OFFSET", 5.0)
    THUMBNAIL_WIDTH: int = _env_int("HORIZON_THUMBNAIL_WIDTH", 1280)

    # ── Disk space guard ───────────────────────────────────────────────────────
    # Minimum free bytes required before starting a download (default: 2 GB)
    MIN_FREE_DISK_BYTES: int = _env_int("HORIZON_MIN_FREE_DISK_BYTES", 2 * 1024 * 1024 * 1024)

    # ── FFmpeg ─────────────────────────────────────────────────────────────────
    # Default to the "ffmpeg" executable on the system PATH so the same config
    # works in Docker (ffmpeg installed via apt) and local dev. Override with
    # HORIZON_FFMPEG_BINARY when ffmpeg lives at a custom absolute path.
    FFMPEG_BINARY: str = os.getenv("HORIZON_FFMPEG_BINARY", "ffmpeg")
    FFPROBE_BINARY: str = "ffprobe"
    FFMPEG_LOG_LEVEL: str = os.getenv("HORIZON_FFMPEG_LOG_LEVEL", "error")

    # ── Concurrency ────────────────────────────────────────────────────────────
    MAX_CONCURRENT_DOWNLOADS: int = _env_int("HORIZON_MAX_CONCURRENT_DOWNLOADS", 2)

    def ensure_directories(self) -> None:
        """Create all required storage directories if they don't exist."""
        for d in (self.TEMP_DIR, self.MEDIA_DIR, self.THUMBNAIL_DIR, self.AUDIO_DIR):
            d.mkdir(parents=True, exist_ok=True)


# Module-level default instance — import this in submodules
default_config = AcquisitionConfig()

# Tests must never reach real data (see infrastructure/test_guard.py).
from infrastructure.test_guard import check_storage_path as _check_storage  # noqa: E402

_check_storage(default_config.STORAGE_BASE, source="HORIZON_STORAGE_BASE")
