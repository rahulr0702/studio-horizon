"""
config.py — Runtime configuration for transcription_engine.

All values are read from environment variables with production-safe defaults.
No secrets, no hardcoded paths.

Supported model sizes (faster-whisper):
  tiny / base / small / medium / large-v2 / large-v3

Compute types:
  int8      — CPU-optimised, recommended default
  float16   — GPU half-precision
  float32   — GPU full-precision (most accurate, slowest)
  int8_float16 — GPU mixed

Device:
  cpu / cuda / auto
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path


SUPPORTED_MODELS = frozenset({
    "tiny", "tiny.en",
    "base", "base.en",
    "small", "small.en",
    "medium", "medium.en",
    "large-v1", "large-v2", "large-v3",
})

SUPPORTED_COMPUTE_TYPES = frozenset({
    "int8", "float16", "float32", "int8_float16"
})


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
    v = os.getenv(key, "").lower()
    if v in ("1", "true", "yes"):
        return True
    if v in ("0", "false", "no"):
        return False
    return default


class TranscriptionConfig:
    # ── Model ──────────────────────────────────────────────────────────────────
    MODEL_NAME: str = os.getenv("HORIZON_WHISPER_MODEL", "base")
    DEVICE: str = os.getenv("HORIZON_WHISPER_DEVICE", "cpu")
    COMPUTE_TYPE: str = os.getenv("HORIZON_WHISPER_COMPUTE_TYPE", "int8")

    # Number of CPU threads for faster-whisper (0 = auto)
    CPU_THREADS: int = _env_int("HORIZON_WHISPER_CPU_THREADS", 0)
    NUM_WORKERS: int = _env_int("HORIZON_WHISPER_NUM_WORKERS", 1)

    # ── Transcription behaviour ────────────────────────────────────────────────
    # Language hint (None = auto-detect)
    LANGUAGE: str | None = os.getenv("HORIZON_WHISPER_LANGUAGE") or None

    # Word-level timestamps (slightly slower but required for subtitle_engine)
    WORD_TIMESTAMPS: bool = _env_bool("HORIZON_WHISPER_WORD_TIMESTAMPS", True)

    # VAD (Voice Activity Detection) filter — reduces hallucinations on silence
    VAD_FILTER: bool = _env_bool("HORIZON_WHISPER_VAD_FILTER", True)
    VAD_MIN_SILENCE_DURATION_MS: int = _env_int("HORIZON_WHISPER_VAD_MIN_SILENCE_MS", 500)
    # Silero VAD discards singing over music. When it keeps less than this
    # share of a long enough track, decode again without VAD.
    VAD_RETRY_MAX_COVERAGE: float = _env_float("HORIZON_WHISPER_VAD_RETRY_COVERAGE", 0.10)
    VAD_RETRY_MIN_DURATION: float = _env_float("HORIZON_WHISPER_VAD_RETRY_MIN_SECONDS", 20.0)

    # Beam size (higher = more accurate, slower)
    BEAM_SIZE: int = _env_int("HORIZON_WHISPER_BEAM_SIZE", 5)

    # Best of (sampling diversity, only relevant without beam search)
    BEST_OF: int = _env_int("HORIZON_WHISPER_BEST_OF", 5)

    # Temperature sequence (fallback on decode failure)
    TEMPERATURE: tuple = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)

    # Minimum segment length to include (seconds)
    MIN_SEGMENT_DURATION: float = _env_float("HORIZON_MIN_SEGMENT_DURATION", 0.35)

    # ── Timeout ────────────────────────────────────────────────────────────────
    # Max wall-clock time per transcription (seconds). 0 = no limit.
    TRANSCRIPTION_TIMEOUT_SECONDS: int = _env_int("HORIZON_TRANSCRIPTION_TIMEOUT", 0)

    # ── Storage ────────────────────────────────────────────────────────────────
    STORAGE_BASE: Path = Path(
        os.getenv(
            "HORIZON_STORAGE_BASE",
            str(Path(__file__).resolve().parents[2] / "data" / "reeliq"),
        )
    )
    TRANSCRIPT_DIR: Path = STORAGE_BASE / "transcripts"

    # ── Model cache ────────────────────────────────────────────────────────────
    # faster-whisper downloads models here (defaults to ~/.cache/huggingface)
    MODEL_CACHE_DIR: str | None = os.getenv("HORIZON_WHISPER_MODEL_CACHE") or None

    def validate(self) -> None:
        """Raise ValueError on invalid configuration at startup."""
        if self.MODEL_NAME not in SUPPORTED_MODELS:
            raise ValueError(
                f"Unsupported Whisper model: {self.MODEL_NAME!r}. "
                f"Supported: {sorted(SUPPORTED_MODELS)}"
            )
        if self.COMPUTE_TYPE not in SUPPORTED_COMPUTE_TYPES:
            raise ValueError(
                f"Unsupported compute type: {self.COMPUTE_TYPE!r}. "
                f"Supported: {sorted(SUPPORTED_COMPUTE_TYPES)}"
            )
        if self.DEVICE not in ("cpu", "cuda", "auto"):
            raise ValueError(f"Unsupported device: {self.DEVICE!r}. Use: cpu / cuda / auto")

    def ensure_directories(self) -> None:
        self.TRANSCRIPT_DIR.mkdir(parents=True, exist_ok=True)


default_config = TranscriptionConfig()

# Tests must never reach real data (see infrastructure/test_guard.py).
from infrastructure.test_guard import check_storage_path as _check_storage  # noqa: E402

_check_storage(default_config.STORAGE_BASE, source="HORIZON_STORAGE_BASE")
