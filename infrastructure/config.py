"""
infrastructure/config.py

Canonical infrastructure configuration for the STUDIO-Horizon platform.

Defines the authoritative storage layout, database connection, retention
policies, and cache settings used by the entire system.

All values are environment-variable-driven with safe defaults.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Optional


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
            str(Path(tempfile.gettempdir()) / "studiohorizon"),
        )
    )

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
    API_HOST: str = _env_str("HORIZON_API_HOST", "0.0.0.0")
    API_PORT: int = _env_int("HORIZON_API_PORT", 8000)
    API_RELOAD: bool = _env_bool("HORIZON_API_RELOAD", False)
    API_CORS_ORIGINS: str = _env_str(
        "HORIZON_API_CORS_ORIGINS", "*"
    )
    API_REQUEST_TIMEOUT_SECONDS: int = _env_int(
        "HORIZON_API_REQUEST_TIMEOUT", 30
    )
    API_MAX_UPLOAD_SIZE_MB: int = _env_int(
        "HORIZON_API_MAX_UPLOAD_SIZE_MB", 2048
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
        "HORIZON_OTEL_SERVICE_NAME", "studio-horizon"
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
