"""
models/whisper_loader.py

Whisper model lifecycle management for transcription_engine.

CRITICAL ARCHITECTURE DECISION — MODEL SINGLETON:
faster-whisper models are heavy (~hundreds of MB to several GB).
Loading a model for every transcription request would be prohibitively slow.
This module implements a process-level singleton with:
  - Lazy loading (model not loaded until first request)
  - Reuse across requests within the same process
  - Thread-safe load guard (prevents double-load under concurrency)
  - Explicit reload capability (for model switching in long-running services)
  - Clean unload for memory reclamation

THREAD SAFETY NOTE:
faster-whisper's WhisperModel is NOT documented as thread-safe.
For concurrent transcription, the recommended pattern is:
  - One model instance per process (multiprocessing)
  - OR a pool of N model instances managed externally
  - Do NOT share a single model instance across concurrent threads
This module exposes get_model() which is safe to call from multiple threads
(the load itself is guarded), but callers must NOT call model.transcribe()
from multiple threads simultaneously.

FUTURE EXTENSIBILITY:
The ModelHandle abstraction decouples callers from faster-whisper internals.
Future backends (WhisperX, remote inference, quantized GGML) can be swapped
by implementing the same interface — callers never import faster_whisper directly.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Optional

from ..config import TranscriptionConfig, default_config, SUPPORTED_MODELS
from ..exceptions.transcription_errors import ModelLoadError, UnsupportedModelError
from ..logging_config import get_logger

logger = get_logger("models.whisper_loader")


@dataclass
class ModelHandle:
    """
    Wraps a loaded faster-whisper WhisperModel with metadata.
    Callers interact with this — never with WhisperModel directly.
    """
    model_name: str
    device: str
    compute_type: str
    loaded_at: float = field(default_factory=time.monotonic)
    use_count: int = 0
    _model: object = field(default=None, repr=False)  # WhisperModel instance

    @property
    def model(self) -> object:
        """The raw faster-whisper WhisperModel. Use only inside transcription/."""
        return self._model

    @property
    def age_seconds(self) -> float:
        return time.monotonic() - self.loaded_at

    def increment_use(self) -> None:
        self.use_count += 1


class WhisperModelRegistry:
    """
    Process-level registry of loaded Whisper models.

    Within a single process: one model instance is shared across requests.
    Across processes (multiprocessing): each process loads its own instance.

    Design:
    - _load_lock prevents concurrent load races.
    - _models dict allows multiple model sizes to coexist (e.g. base + large).
      In practice, most deployments use one size. Multi-model support is
      provided for future routing (e.g. route short clips to tiny, long to large).
    """

    def __init__(self) -> None:
        self._models: dict[str, ModelHandle] = {}
        self._load_lock = threading.Lock()

    def get_model(
        self,
        config: TranscriptionConfig = default_config,
    ) -> ModelHandle:
        """
        Return a ready ModelHandle for the configured model.
        Loads the model if not already in registry.
        Thread-safe.
        """
        model_key = f"{config.MODEL_NAME}:{config.DEVICE}:{config.COMPUTE_TYPE}"

        # Fast path — model already loaded
        handle = self._models.get(model_key)
        if handle is not None:
            handle.increment_use()
            logger.debug(
                f"Reusing model (use_count={handle.use_count}, age={handle.age_seconds:.0f}s)",
                extra={"model_name": config.MODEL_NAME, "stage": "model"},
            )
            return handle

        # Slow path — need to load; acquire lock to prevent double-load
        with self._load_lock:
            # Re-check after acquiring lock (another thread may have loaded it)
            handle = self._models.get(model_key)
            if handle is not None:
                handle.increment_use()
                return handle

            handle = self._load_model(config, model_key)
            self._models[model_key] = handle
            return handle

    def _load_model(
        self,
        config: TranscriptionConfig,
        model_key: str,
    ) -> ModelHandle:
        if config.MODEL_NAME not in SUPPORTED_MODELS:
            raise UnsupportedModelError(
                f"Model {config.MODEL_NAME!r} is not supported. "
                f"Supported: {sorted(SUPPORTED_MODELS)}"
            )

        logger.info(
            f"Loading Whisper model: {config.MODEL_NAME} "
            f"[device={config.DEVICE}, compute={config.COMPUTE_TYPE}]",
            extra={"model_name": config.MODEL_NAME, "stage": "model_load"},
        )

        load_start = time.monotonic()

        try:
            from faster_whisper import WhisperModel  # imported here to allow mocking

            kwargs: dict = {
                "model_size_or_path": config.MODEL_NAME,
                "device": config.DEVICE,
                "compute_type": config.COMPUTE_TYPE,
                "num_workers": config.NUM_WORKERS,
            }

            if config.CPU_THREADS > 0:
                kwargs["cpu_threads"] = config.CPU_THREADS

            if config.MODEL_CACHE_DIR:
                kwargs["download_root"] = config.MODEL_CACHE_DIR

            raw_model = WhisperModel(**kwargs)

        except ImportError as exc:
            raise ModelLoadError(
                "faster-whisper is not installed. Run: pip install faster-whisper"
            ) from exc
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to load Whisper model {config.MODEL_NAME!r}: {exc}"
            ) from exc

        load_duration = time.monotonic() - load_start
        logger.info(
            f"Model loaded in {load_duration:.2f}s",
            extra={"model_name": config.MODEL_NAME, "stage": "model_load"},
        )

        handle = ModelHandle(
            model_name=config.MODEL_NAME,
            device=config.DEVICE,
            compute_type=config.COMPUTE_TYPE,
            _model=raw_model,
            use_count=1,
        )
        handle.loaded_at = time.monotonic() - load_duration  # back-date to load start

        return handle

    def unload_model(self, model_name: str, device: str, compute_type: str) -> bool:
        """
        Remove a model from the registry and release its memory.
        Returns True if a model was removed.

        NOTE: Python's garbage collector handles actual memory release —
        there is no explicit CUDA free() here. For GPU memory, ensure
        no other references to the model exist.
        """
        model_key = f"{model_name}:{device}:{compute_type}"
        with self._load_lock:
            handle = self._models.pop(model_key, None)
            if handle:
                logger.info(
                    f"Unloaded model: {model_name} (was used {handle.use_count} times)",
                    extra={"model_name": model_name, "stage": "model"},
                )
                del handle  # explicit del to hint GC
                return True
        return False

    def unload_all(self) -> None:
        """Unload all models. Call on process shutdown."""
        with self._load_lock:
            for key in list(self._models.keys()):
                del self._models[key]
            self._models.clear()
        logger.info("All Whisper models unloaded")

    def list_loaded(self) -> list[dict]:
        """Return metadata about all currently loaded models."""
        with self._load_lock:
            return [
                {
                    "model_name": h.model_name,
                    "device": h.device,
                    "compute_type": h.compute_type,
                    "use_count": h.use_count,
                    "age_seconds": round(h.age_seconds, 1),
                }
                for h in self._models.values()
            ]


# Process-level singleton registry
_registry = WhisperModelRegistry()


def get_model(config: TranscriptionConfig = default_config) -> ModelHandle:
    """
    Module-level convenience function.
    Returns a ready ModelHandle from the process-level registry.
    """
    return _registry.get_model(config)


def unload_all_models() -> None:
    """Call on process/worker shutdown to release model memory."""
    _registry.unload_all()
