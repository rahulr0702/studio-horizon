"""Container user and model cache (D1, Compose verification 2026-11-13).

Before: ``adduser --system`` gave the container user HOME=/nonexistent and no
model cache was configured, so every transcription in Docker failed with
"Permission denied: '/nonexistent'" (faster-whisper), and after pointing the
model download elsewhere, again inside hf_xet's own cache (HF_HOME).
"""

from __future__ import annotations

import re
import sys
import types
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
DOCKERFILE = (REPO / "docker" / "Dockerfile").read_text(encoding="utf-8")


def _services() -> dict:
    compose = yaml.safe_load((REPO / "docker-compose.yml").read_text(encoding="utf-8"))
    return compose["services"]


def _run_block(starts_with: str) -> str:
    """The full (line-continued) RUN instruction that begins with ``starts_with``."""
    text = DOCKERFILE.replace("\r\n", "\n")
    start = end = text.index(starts_with)
    while True:
        line_end = text.index("\n", end)
        if not text[end:line_end].rstrip().endswith("\\"):
            return text[start:line_end]
        end = line_end + 1


def test_container_user_gets_a_real_home():
    block = _run_block("RUN addgroup")
    assert "--home /home/${APP_USER}" in block
    assert "mkdir -p /home/${APP_USER}" in block
    assert "chown ${APP_USER}:${APP_USER} /home/${APP_USER}" in block
    assert "/nonexistent" not in block


def test_model_cache_directories_exist_and_belong_to_the_user():
    block = _run_block("RUN mkdir -p /data/media")
    assert re.search(r"(^|\s)/data/models(\s|$)", block)
    assert re.search(r"(^|\s)/data/models/hf(\s|$)", block)
    assert "chown -R ${APP_USER}:${APP_USER} ${APP_HOME} /data" in block


def test_api_and_worker_get_both_cache_locations_on_the_data_volume():
    services = _services()
    for name in ("api", "worker", "worker-media"):
        env = services[name]["environment"]
        assert env["HORIZON_WHISPER_MODEL_CACHE"] == "/data/models", name
        assert env["HF_HOME"] == "/data/models/hf", name
        assert env["HORIZON_STORAGE_BASE"] == "/data", name
        assert "horizon_data:/data" in services[name]["volumes"], name


def test_loader_passes_the_model_cache_to_faster_whisper(monkeypatch):
    from services.transcription_engine.config import TranscriptionConfig
    from services.transcription_engine.models.whisper_loader import WhisperModelRegistry

    seen: dict = {}

    class FakeWhisperModel:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FakeWhisperModel))
    config = TranscriptionConfig()
    monkeypatch.setattr(config, "MODEL_CACHE_DIR", "/data/models")
    WhisperModelRegistry().get_model(config)
    assert seen["download_root"] == "/data/models"
