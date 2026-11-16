"""
infrastructure/config.py

Canonical infrastructure configuration for the ReelIQ platform.

Defines the authoritative storage layout, database connection, retention
policies, and cache settings used by the entire system.

All values are environment-variable-driven with safe local defaults.
A local ``.env.local`` file is loaded when present; the production-style
``.env`` file is intentionally not loaded automatically so a checkout can
run locally without a Postgres/Redis stack.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

try:  # python-dotenv is optional at runtime
    from dotenv import load_dotenv

    _REPO_ROOT = Path(__file__).resolve().parent.parent
    load_dotenv(_REPO_ROOT / ".env.local", override=False)
except Exception:  # pragma: no cover - dotenv is a soft dependency
    _REPO_ROOT = Path(__file__).resolve().parent.parent


_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_STORAGE_BASE = _REPO_ROOT / "data" / "reeliq"


def _env_str(key: str, default: str) -> str:
    return os.getenv(key, default)


def _env_int(key: str, default: int) -> int:
    try:
        return int(os.getenv(key, str(default)))
    except (ValueError, TypeError):
        return default


def _env_float(key: str, default: float) -> float:
    try:
        return float(os.getenv(key, str(default)))
    except (ValueError, TypeError):
        return default


def _env_bool(key: str, default: bool) -> bool:
    val = os.getenv(key, "").lower().strip()
    if val in ("1", "true", "yes"):
        return True
    if val in ("0", "false", "no"):
        return False
    return default


class InfrastructureConfig:
    """
    Single source of truth for infrastructure settings.

    Usage:
        from infrastructure.config import default_infra_config as cfg
        path = cfg.resolve(cfg.NORMALIZED_DIR, video_id, "master.mp4")
    """

    # ── Storage Base ────────────────────────────────────────────────────────────
    STORAGE_BASE: Path = Path(
        _env_str(
            "HORIZON_STORAGE_BASE",
            str(_DEFAULT_STORAGE_BASE),
        )
    ).expanduser().resolve()

    # ── Canonical Directory Layout ──────────────────────────────────────────────
    RAW_MEDIA_DIR: Path = STORAGE_BASE / "media"
    NORMALIZED_DIR: Path = STORAGE_BASE / "normalized"
    AUDIO_DIR: Path = STORAGE_BASE / "audio"
    TRANSCRIPT_DIR: Path = STORAGE_BASE / "transcripts"
    CLIP_DIR: Path = STORAGE_BASE / "clip_candidates"
    RENDERED_DIR: Path = STORAGE_BASE / "rendered_clips"
    EXPORT_DIR: Path = STORAGE_BASE / "exports"
    THUMBNAIL_DIR: Path = STORAGE_BASE / "thumbnails"
    TEMP_DIR: Path = STORAGE_BASE / "temp"
    LOG_DIR: Path = STORAGE_BASE / "logs"
    # Local mode only: rotating, redacted JSON-lines file LOG_DIR/reeliq.log.
    # Celery/Compose always logs JSON lines to stdout (never a shared file).
    LOG_FILE_ENABLED: bool = _env_bool("HORIZON_LOG_FILE", True)
    METADATA_DIR: Path = STORAGE_BASE / "metadata"

    # ── Database ────────────────────────────────────────────────────────────────
    DATABASE_URL: str = _env_str(
        "HORIZON_DATABASE_URL",
        f"sqlite:///{STORAGE_BASE / 'horizon.db'}",
    )
    DATABASE_ECHO: bool = _env_bool("HORIZON_DATABASE_ECHO", False)
    DATABASE_POOL_SIZE: int = _env_int("HORIZON_DATABASE_POOL_SIZE", 5)
    DATABASE_MAX_OVERFLOW: int = _env_int("HORIZON_DATABASE_MAX_OVERFLOW", 10)

    # ── Retention Policies (None = keep forever) ────────────────────────────────
    TEMP_RETENTION_HOURS: float = _env_float("HORIZON_TEMP_RETENTION_HOURS", 24)
    RAW_MEDIA_RETENTION_DAYS: Optional[float] = _env_float(
        "HORIZON_RAW_MEDIA_RETENTION_DAYS", 7
    )
    AUDIO_RETENTION_DAYS: Optional[float] = _env_float(
        "HORIZON_AUDIO_RETENTION_DAYS", 7
    )
    THUMBNAIL_RETENTION_DAYS: Optional[float] = _env_float(
        "HORIZON_THUMBNAIL_RETENTION_DAYS", 30
    )
    TRANSCRIPT_RETENTION_DAYS: Optional[float] = None
    NORMALIZED_RETENTION_DAYS: Optional[float] = None
    CLIP_RETENTION_DAYS: Optional[float] = None

    # ── Cache ───────────────────────────────────────────────────────────────────
    CACHE_ENABLED: bool = _env_bool("HORIZON_CACHE_ENABLED", True)
    CACHE_MAX_ENTRIES: int = _env_int("HORIZON_CACHE_MAX_ENTRIES", 1000)

    # ── Fingerprint ─────────────────────────────────────────────────────────────
    FINGERPRINT_READ_SIZE: int = _env_int(
        "HORIZON_FINGERPRINT_READ_SIZE", 65536
    )  # 64 KB header for fast hash

    # ── Orchestration / Celery ──────────────────────────────────────────────────
    CELERY_BROKER_URL: str = _env_str(
        "HORIZON_CELERY_BROKER_URL",
        "redis://localhost:6379/0",
    )
    CELERY_RESULT_BACKEND: str = _env_str(
        "HORIZON_CELERY_RESULT_BACKEND",
        "redis://localhost:6379/1",
    )
    CELERY_TASK_DEFAULT_QUEUE: str = _env_str(
        "HORIZON_CELERY_DEFAULT_QUEUE", "horizon.default"
    )
    CELERY_TASK_ACKS_LATE: bool = _env_bool(
        "HORIZON_CELERY_TASK_ACKS_LATE", True
    )
    CELERY_TASK_REJECT_ON_WORKER_LOST: bool = _env_bool(
        "HORIZON_CELERY_REJECT_ON_LOST", True
    )
    CELERY_TASK_SOFT_TIME_LIMIT: int = _env_int(
        "HORIZON_CELERY_SOFT_TIME_LIMIT", 3600
    )  # 1 hour
    CELERY_TASK_TIME_LIMIT: int = _env_int(
        "HORIZON_CELERY_TIME_LIMIT", 3900
    )  # 65 min hard limit
    CELERY_MAX_RETRIES: int = _env_int("HORIZON_CELERY_MAX_RETRIES", 3)
    CELERY_RETRY_DELAY_SECONDS: float = _env_float(
        "HORIZON_CELERY_RETRY_DELAY", 10.0
    )
    CELERY_RETRY_BACKOFF: float = _env_float(
        "HORIZON_CELERY_RETRY_BACKOFF", 2.0
    )

    # ── Queue Names (isolated per pipeline stage) ────────────────────────────────
    QUEUE_ACQUISITION: str = _env_str(
        "HORIZON_QUEUE_ACQUISITION", "horizon.acquisition"
    )
    QUEUE_NORMALIZATION: str = _env_str(
        "HORIZON_QUEUE_NORMALIZATION", "horizon.normalization"
    )
    QUEUE_TRANSCRIPTION: str = _env_str(
        "HORIZON_QUEUE_TRANSCRIPTION", "horizon.transcription"
    )
    QUEUE_CLIP_DETECTION: str = _env_str(
        "HORIZON_QUEUE_CLIP_DETECTION", "horizon.clip_detection"
    )
    QUEUE_RENDERING: str = _env_str(
        "HORIZON_QUEUE_RENDERING", "horizon.rendering"
    )
    QUEUE_EXPORT: str = _env_str(
        "HORIZON_QUEUE_EXPORT", "horizon.export"
    )
    QUEUE_INTELLIGENCE: str = _env_str(
        "HORIZON_QUEUE_INTELLIGENCE", "horizon.intelligence"
    )

    # ── GPU Worker Queue Mapping (future) ────────────────────────────────────────
    # When GPU workers are deployed, these queues route to GPU-enabled Celery
    # worker pools. CPU default workers subscribe to standard queues.
    GPU_QUEUE_TRANSCRIPTION: str = _env_str(
        "HORIZON_GPU_QUEUE_TRANSCRIPTION", "horizon.gpu.transcription"
    )
    GPU_QUEUE_RENDERING: str = _env_str(
        "HORIZON_GPU_QUEUE_RENDERING", "horizon.gpu.rendering"
    )
    GPU_QUEUE_INFERENCE: str = _env_str(
        "HORIZON_GPU_QUEUE_INFERENCE", "horizon.gpu.inference"
    )
    GPU_WORKER_ENABLED: bool = _env_bool("HORIZON_GPU_WORKER_ENABLED", False)

    # ── FastAPI Service ─────────────────────────────────────────────────────────
    API_HOST: str = _env_str("HORIZON_API_HOST", "127.0.0.1")
    API_PORT: int = _env_int("HORIZON_API_PORT", 8000)
    API_RELOAD: bool = _env_bool("HORIZON_API_RELOAD", False)
    # Comma-separated exact origins allowed to call the API cross-origin with
    # credentials (e.g. "https://app.example.in"). Empty = same-origin only.
    # "*" is rejected: wildcards cannot be combined with session cookies.
    API_CORS_ORIGINS: str = _env_str(
        "HORIZON_API_CORS_ORIGINS", ""
    )
    API_REQUEST_TIMEOUT_SECONDS: int = _env_int(
        "HORIZON_API_REQUEST_TIMEOUT", 30
    )
    API_MAX_UPLOAD_SIZE_MB: int = _env_int(
        "HORIZON_API_MAX_UPLOAD_SIZE_MB", 1024
    )

    # ── Server-side path imports ────────────────────────────────────────────────
    # ``source_type="local"`` lets an API caller name a file on the *server's*
    # filesystem. That is an arbitrary-file-read primitive, so it is disabled
    # by default. When enabled (trusted operator tooling only), the resolved
    # path must sit inside LOCAL_IMPORT_DIR. Browser users upload instead.
    ALLOW_LOCAL_PATH_SUBMISSION: bool = _env_bool(
        "HORIZON_ALLOW_LOCAL_PATH_SUBMISSION", False
    )
    LOCAL_IMPORT_DIR: Path = Path(
        _env_str("HORIZON_LOCAL_IMPORT_DIR", str(STORAGE_BASE / "imports"))
    ).expanduser().resolve()

    # Snapshot an existing SQLite database before applying schema migrations.
    DB_AUTO_BACKUP: bool = _env_bool("HORIZON_DB_AUTO_BACKUP", True)

    # ── Accounts & sessions ─────────────────────────────────────────────────────
    REGISTRATION_OPEN: bool = _env_bool("HORIZON_REGISTRATION_OPEN", True)
    # Sliding idle timeout and hard absolute lifetime for login sessions.
    SESSION_IDLE_HOURS: int = _env_int("HORIZON_SESSION_IDLE_HOURS", 24 * 7)
    SESSION_ABSOLUTE_HOURS: int = _env_int("HORIZON_SESSION_ABSOLUTE_HOURS", 24 * 30)
    # last_seen_at is written at most this often per session (limits DB writes).
    SESSION_TOUCH_INTERVAL_SECONDS: int = _env_int(
        "HORIZON_SESSION_TOUCH_INTERVAL_SECONDS", 300
    )
    # Secure cookies need HTTPS. "true"/"false" forces the flag; empty means
    # derive from APP_ENV (off only for development/test, on everywhere else).
    SESSION_COOKIE_SECURE_OVERRIDE: str = _env_str("HORIZON_SESSION_COOKIE_SECURE", "")
    # Throttles, checked before any password hashing (per API process).
    AUTH_LOGIN_LIMIT_PER_IP: int = _env_int("HORIZON_AUTH_LOGIN_LIMIT_PER_IP", 20)
    AUTH_LOGIN_IP_WINDOW_SECONDS: int = _env_int("HORIZON_AUTH_LOGIN_IP_WINDOW_SECONDS", 300)
    AUTH_LOGIN_LIMIT_PER_EMAIL: int = _env_int("HORIZON_AUTH_LOGIN_LIMIT_PER_EMAIL", 10)
    AUTH_LOGIN_EMAIL_WINDOW_SECONDS: int = _env_int(
        "HORIZON_AUTH_LOGIN_EMAIL_WINDOW_SECONDS", 900
    )
    AUTH_REGISTER_LIMIT_PER_IP: int = _env_int("HORIZON_AUTH_REGISTER_LIMIT_PER_IP", 5)
    AUTH_REGISTER_IP_WINDOW_SECONDS: int = _env_int(
        "HORIZON_AUTH_REGISTER_IP_WINDOW_SECONDS", 3600
    )
    AUTH_PASSWORD_CHANGE_LIMIT: int = _env_int("HORIZON_AUTH_PASSWORD_CHANGE_LIMIT", 5)
    AUTH_PASSWORD_CHANGE_WINDOW_SECONDS: int = _env_int(
        "HORIZON_AUTH_PASSWORD_CHANGE_WINDOW_SECONDS", 900
    )
    # Database-backed (shared across processes) account lockout.
    ACCOUNT_LOCKOUT_THRESHOLD: int = _env_int("HORIZON_ACCOUNT_LOCKOUT_THRESHOLD", 10)
    ACCOUNT_LOCKOUT_MINUTES: int = _env_int("HORIZON_ACCOUNT_LOCKOUT_MINUTES", 15)
    # Requests allowed to wait for a hashing thread before 503 is returned.
    AUTH_HASH_QUEUE: int = _env_int("HORIZON_AUTH_HASH_QUEUE", 4)
    # Bearer token for Prometheus scraping /api/v1/metrics (>= 32 chars).
    # Empty: metrics are available to signed-in admins only.
    METRICS_TOKEN: str = _env_str("HORIZON_METRICS_TOKEN", "")
    # scrypt cost (log2 N). 17 is the OWASP minimum; tests lower it for speed.
    # Values are clamped to [14, 18] by infrastructure.auth.passwords.
    PASSWORD_HASH_LOG2_N: int = max(14, min(18, _env_int("HORIZON_PASSWORD_HASH_LOG2_N", 17)))

    # ── Runtime mode ────────────────────────────────────────────────────────────
    # "local" runs the pipeline in an in-process worker pool (no Redis needed).
    # "celery" dispatches to Celery workers, as used by docker-compose.
    TASK_MODE: str = _env_str("HORIZON_TASK_MODE", "local").lower().strip()
    LOCAL_JOB_CONCURRENCY: int = _env_int("HORIZON_LOCAL_JOB_CONCURRENCY", 1)
    # After a restart, local mode resumes interrupted jobs younger than this.
    RECOVERY_MAX_AGE_HOURS: float = _env_float("HORIZON_RECOVERY_MAX_AGE_HOURS", 24.0)
    APP_ENV: str = _env_str("HORIZON_APP_ENV", "development")
    APP_VERSION: str = _env_str("HORIZON_APP_VERSION", "1.0.0")
    APP_NAME: str = _env_str("HORIZON_APP_NAME", "ReelIQ")
    APP_TAGLINE: str = _env_str("HORIZON_APP_TAGLINE", "Your videos. Smarter clips.")
    # Optional natural-language direction endpoint. ReelIQ always has an
    # honest, deterministic transcript-keyword fallback when no LLM is set.
    LLM_API_KEY: str = _env_str("HORIZON_LLM_API_KEY", "")
    LLM_BASE_URL: str = _env_str("HORIZON_LLM_BASE_URL", "")
    LLM_MODEL: str = _env_str("HORIZON_LLM_MODEL", "")

    # ── Pipeline defaults ───────────────────────────────────────────────────────
    DEFAULT_CLIP_COUNT: int = _env_int("HORIZON_DEFAULT_CLIP_COUNT", 5)
    MAX_CLIP_COUNT: int = _env_int("HORIZON_MAX_CLIP_COUNT", 10)
    DEFAULT_EXPORT_PROFILE: str = _env_str(
        "HORIZON_DEFAULT_EXPORT_PROFILE", "tiktok"
    )
    # Face-aware vertical framing when MediaPipe is installed (requirements-vision.txt); "off" disables it.
    FACE_FRAMING: bool = os.getenv("HORIZON_FACE_FRAMING", "on").strip().lower() != "off"
    DEFAULT_CAPTION_STYLE: str = _env_str(
        "HORIZON_DEFAULT_CAPTION_STYLE", "tiktok"
    )
    MIN_CLIP_DURATION_SECONDS: float = _env_float(
        "HORIZON_PRODUCT_MIN_CLIP_SECONDS", 5.0
    )
    MAX_CLIP_DURATION_SECONDS: float = _env_float(
        "HORIZON_PRODUCT_MAX_CLIP_SECONDS", 60.0
    )

    # ── V2 production decision chain ────────────────────────────────────────────
    # V2 is opt-in until the production decision chain has passed acceptance.
    # The legacy detector remains the explicit fallback and is never removed by
    # this flag.
    V2_SELECTION_ENABLED: bool = _env_bool(
        "HORIZON_V2_SELECTION_ENABLED", False
    )
    V2_LEGACY_FALLBACK_ENABLED: bool = _env_bool(
        "HORIZON_V2_LEGACY_FALLBACK_ENABLED", True
    )
    # Routing confidence is an uncalibrated heuristic score, not a probability.
    # It may select a ranking policy, but it must not be used as a probability.
    V2_USE_ROUTING: bool = _env_bool("HORIZON_V2_USE_ROUTING", True)
    V2_MAX_OVERLAP_RATIO: float = _env_float(
        "HORIZON_V2_MAX_OVERLAP_RATIO", 0.3
    )
    V2_MAX_DUPLICATE_TOPIC: int = _env_int(
        "HORIZON_V2_MAX_DUPLICATE_TOPIC", 2
    )
    V2_MAX_DUPLICATE_SPEAKER: int = _env_int(
        "HORIZON_V2_MAX_DUPLICATE_SPEAKER", 2
    )
    V2_MAX_DUPLICATE_STORY_PHASE: int = _env_int(
        "HORIZON_V2_MAX_DUPLICATE_STORY_PHASE", 2
    )
    V2_MIN_GAP_SECONDS: float = _env_float(
        "HORIZON_V2_MIN_GAP_SECONDS", 0.0
    )
    V2_MAX_CANDIDATES_TOTAL: int = _env_int(
        "HORIZON_V2_MAX_CANDIDATES_TOTAL", 100
    )
    V2_MAX_CANDIDATES_PER_STRATEGY: int = _env_int(
        "HORIZON_V2_MAX_CANDIDATES_PER_STRATEGY", 20
    )
    V2_MAX_REFINEMENT_EXTENSION_SECONDS: float = _env_float(
        "HORIZON_V2_MAX_REFINEMENT_EXTENSION_SECONDS", 3.0
    )
    # Speech-aware completion is separate from the generic extension cap. It
    # only finishes the sentence containing an original boundary. Set to 0 to
    # disable it without disabling the rest of V2 refinement.
    V2_MAX_SENTENCE_EXTENSION_SECONDS: float = _env_float(
        "HORIZON_V2_MAX_SENTENCE_EXTENSION_SECONDS", 8.0
    )

    # ── Uploads / security ──────────────────────────────────────────────────────
    # Only these extensions are accepted for direct uploads.
    ALLOWED_UPLOAD_EXTENSIONS: tuple[str, ...] = (
        ".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi",
    )
    # YouTube imports are restricted to genuine YouTube hosts.
    ALLOWED_YOUTUBE_HOSTS: tuple[str, ...] = (
        "youtube.com", "www.youtube.com", "m.youtube.com",
        "youtu.be", "www.youtu.be",
    )
    MAX_VIDEO_DURATION_SECONDS: int = _env_int(
        "HORIZON_MAX_VIDEO_DURATION_SECONDS", 3 * 60 * 60
    )

    # ── Rate Limiting / Quotas (future multi-user) ───────────────────────────────
    RATE_LIMIT_REQUESTS_PER_MINUTE: int = _env_int(
        "HORIZON_RATE_LIMIT_RPM", 60
    )
    MAX_CONCURRENT_JOBS_PER_USER: int = _env_int(
        "HORIZON_MAX_CONCURRENT_JOBS", 5
    )

    # ── Telemetry ────────────────────────────────────────────────────────────────
    TELEMETRY_ENABLED: bool = _env_bool("HORIZON_TELEMETRY_ENABLED", True)
    METRICS_PORT: int = _env_int("HORIZON_METRICS_PORT", 9090)
    OTEL_SERVICE_NAME: str = _env_str(
        "HORIZON_OTEL_SERVICE_NAME", "reeliq"
    )
    OTEL_EXPORTER_OTLP_ENDPOINT: str = _env_str(
        "HORIZON_OTEL_ENDPOINT", "http://localhost:4317"
    )

    def ensure_directories(self) -> None:
        """Create all canonical storage directories."""
        for d in (
            self.RAW_MEDIA_DIR,
            self.NORMALIZED_DIR,
            self.AUDIO_DIR,
            self.TRANSCRIPT_DIR,
            self.CLIP_DIR,
            self.RENDERED_DIR,
            self.EXPORT_DIR,
            self.THUMBNAIL_DIR,
            self.TEMP_DIR,
            self.LOG_DIR,
            self.METADATA_DIR,
        ):
            d.mkdir(parents=True, exist_ok=True)

    def all_directories(self) -> list[Path]:
        """Return all canonical directories (for iteration)."""
        return [
            self.RAW_MEDIA_DIR,
            self.NORMALIZED_DIR,
            self.AUDIO_DIR,
            self.TRANSCRIPT_DIR,
            self.CLIP_DIR,
            self.RENDERED_DIR,
            self.EXPORT_DIR,
            self.THUMBNAIL_DIR,
            self.TEMP_DIR,
            self.LOG_DIR,
            self.METADATA_DIR,
        ]


# Module-level default — import this in consumers
default_infra_config = InfrastructureConfig()

# Tests must never reach real data (see infrastructure/test_guard.py).
from infrastructure.test_guard import check_database_url as _check_db  # noqa: E402
from infrastructure.test_guard import check_storage_path as _check_storage  # noqa: E402

_check_storage(default_infra_config.STORAGE_BASE, source="HORIZON_STORAGE_BASE")
_check_db(default_infra_config.DATABASE_URL)
