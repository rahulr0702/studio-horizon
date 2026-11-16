"""Regression tests for rebuilding media context between pipeline stages."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest

from infrastructure.lifecycle.job_tracker import default_job_tracker
from orchestration.tasks.media_context import build_job_media
from orchestration.tasks.transcription import _reuse_transcript
from services.video_acquisition.contracts.media_contracts import MediaObject


def _job(tmp_path: Path, *, duration: float = 207.3) -> tuple[str, Path]:
    video_id = uuid.uuid4().hex
    video = tmp_path / f"{video_id}.mp4"
    video.write_bytes(b"not-a-real-video")
    default_job_tracker.create(
        video_id=video_id,
        source_type="local",
        source_url=str(video),
        title="The Future of Creative Work",
        config={"source_width": 1280, "source_height": 720},
    )
    default_job_tracker.update(
        video_id,
        duration_seconds=duration,
        was_normalized=True,
    )
    return video_id, video


def test_build_job_media_uses_real_duration_and_resolution(tmp_path: Path):
    video_id, video = _job(tmp_path)

    media = build_job_media(video_id, str(video))

    assert isinstance(media, MediaObject)
    assert media.video_id == video_id
    assert media.duration_seconds == pytest.approx(207.3)
    assert media.title == "The Future of Creative Work"
    assert media.resolution.width == 1280
    assert media.resolution.height == 720
    assert media.local_video_path == str(video)
    assert media.was_normalized is True


def test_build_job_media_rejects_missing_video(tmp_path: Path):
    video_id, video = _job(tmp_path)
    video.unlink()

    with pytest.raises(RuntimeError, match="Prepared video is missing"):
        build_job_media(video_id, str(video))


def test_cached_transcript_is_ignored_when_duration_is_wrong(tmp_path: Path):
    video_id, _ = _job(tmp_path, duration=207.3)
    transcript = tmp_path / "transcript.json"
    transcript.write_text(
        json.dumps(
            {
                "duration_seconds": 1.0,
                "segments": [{"text": "truncated"}],
            }
        ),
        encoding="utf-8",
    )

    assert _reuse_transcript(video_id, transcript) is None


def _current_decoder() -> dict:
    from services.transcription_engine.config import TranscriptionConfig
    from services.transcription_engine.transcription.transcriber import DECODER_VERSION

    return {"model_name": TranscriptionConfig.MODEL_NAME, "compute_type": TranscriptionConfig.COMPUTE_TYPE,
            "speech_detection": {"decoder_version": DECODER_VERSION}}


def test_cached_transcript_is_reused_when_duration_matches(tmp_path: Path):
    video_id, _ = _job(tmp_path, duration=207.3)
    transcript = tmp_path / "transcript.json"
    transcript.write_text(
        json.dumps(
            {
                "duration_seconds": 207.0,
                "segments": [{"text": "complete"}],
                "full_text": "complete",
                **_current_decoder(),
            }
        ),
        encoding="utf-8",
    )

    result = _reuse_transcript(video_id, transcript)

    assert result is not None
    assert result["success"] is True
    assert result["segment_count"] == 1


def test_a_transcript_from_an_older_decoder_is_made_again_on_retry(tmp_path: Path):
    """Cycle 5: four retries reused run-3 transcripts made before the
    punctuation repair, so a collapsed transcript was never repaired."""
    video_id, _ = _job(tmp_path, duration=207.3)
    old = {**_current_decoder(), "speech_detection": {"classification": "speech"}}   # no decoder_version
    transcript = tmp_path / "transcript.json"
    transcript.write_text(json.dumps({"duration_seconds": 207.0, "segments": [{"text": "x"}], **old}),
                          encoding="utf-8")
    assert _reuse_transcript(video_id, transcript) is None
    other_model = {**_current_decoder(), "model_name": "tiny"}
    transcript.write_text(json.dumps({"duration_seconds": 207.0, "segments": [{"text": "x"}], **other_model}),
                          encoding="utf-8")
    assert _reuse_transcript(video_id, transcript) is None
