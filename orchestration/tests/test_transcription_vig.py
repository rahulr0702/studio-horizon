"""Regression tests for transcript-to-VIG persistence and cached reuse.

The tests use the repository-wide isolated SQLite database/storage configured
by ``conftest.py``. Every job gets a fresh video_id, so persisted rows cannot
leak between tests.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

from infrastructure.database.repository import default_repository
from infrastructure.lifecycle.job_tracker import default_job_tracker
from infrastructure.storage.path_resolver import default_resolver
from orchestration.tasks.transcription import (
    _persist_video_brain,
    _reuse_transcript,
    transcribe_media,
)
from services.transcription_engine.contracts.transcript_contracts import (
    TranscriptResult,
    TranscriptSegment,
    TranscriptWord,
)
from services.video_intelligence_graph.models import FeatureLayer, TranscriptLayer
from services.video_intelligence_graph.service import VideoIntelligenceGraphService
from services.video_intelligence_graph.versioning import GraphLayerType
from services.transcription_engine.config import TranscriptionConfig
from services.transcription_engine.transcription.transcriber import DECODER_VERSION


def _job(tmp_path: Path, *, duration: float = 60.0) -> tuple[str, Path]:
    video_id = uuid.uuid4().hex
    video = tmp_path / f"{video_id}.mp4"
    video.write_bytes(b"isolated-test-video")
    default_job_tracker.create(
        video_id=video_id,
        source_type="local",
        source_url=str(video),
        title="Transcript VIG regression",
        config={"source_width": 1280, "source_height": 720},
    )
    default_job_tracker.update(
        video_id,
        duration_seconds=duration,
        was_normalized=True,
    )
    return video_id, video


def _transcript(
    video_id: str,
    segments: list[TranscriptSegment],
    *,
    duration: float = 60.0,
) -> TranscriptResult:
    return TranscriptResult(
        transcript_id=f"test-{video_id}",
        video_id=video_id,
        duration_seconds=duration,
        language="en",
        model_name="test-model",
        segments=segments,
    )


def _segment(
    *,
    text: str,
    start: float,
    end: float,
    words: list[TranscriptWord] | None = None,
    confidence: float | None = 0.8,
    index: int = 0,
) -> TranscriptSegment:
    return TranscriptSegment(
        segment_id=f"segment-{index}",
        index=index,
        start=start,
        end=end,
        text=text,
        confidence=confidence,
        words=words or [],
    )


def _load_graph(video_id: str) -> TranscriptLayer:
    service = VideoIntelligenceGraphService(repo=default_repository)
    transcript = service.load_transcript(video_id)
    assert transcript is not None
    return transcript


def _load_features(video_id: str):
    service = VideoIntelligenceGraphService(repo=default_repository)
    features = service.load_features(video_id)
    assert features is not None
    return features


def _cached_payload(
    video_id: str,
    segments: list[dict],
    *,
    duration: float = 60.0,
    full_text: str | None = None,
) -> dict:
    payload = {
        "transcript_id": f"cached-{video_id}",
        "schema_version": "1.0",
        "video_id": video_id,
        "duration_seconds": duration,
        "language": "en",
        # Reuse requires the current decoder (cycle 5, decoder_version).
        "model_name": TranscriptionConfig.MODEL_NAME,
        "compute_type": TranscriptionConfig.COMPUTE_TYPE,
        "speech_detection": {"decoder_version": DECODER_VERSION},
        "segments": segments,
        "was_empty": False,
    }
    if full_text is not None:
        payload["full_text"] = full_text
    return payload


def _write_cached(video_id: str, payload: dict) -> Path:
    path = default_resolver.resolve(
        "transcript_json", video_id, f"{video_id}.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _run_cached_transcription(
    monkeypatch: pytest.MonkeyPatch,
    video_id: str,
    video: Path,
) -> tuple[dict, list[dict]]:
    dispatched: list[dict] = []

    def _capture_dispatch(task, **kwargs):
        dispatched.append(kwargs)

    monkeypatch.setattr(
        "orchestration.tasks.transcription.dispatch_next",
        _capture_dispatch,
    )
    result = transcribe_media.apply(
        kwargs={
            "video_id": video_id,
            "video_path": str(video),
            "audio_path": None,
        }
    ).get()
    return result, dispatched


def test_persist_preserves_multiple_timed_words(tmp_path: Path):
    video_id, _ = _job(tmp_path)
    words = [
        TranscriptWord(word="Hello", start=0.1, end=0.5, confidence=0.9),
        TranscriptWord(word="world", start=0.6, end=1.2, confidence=0.7),
    ]
    transcript = _transcript(
        video_id,
        [_segment(text="Hello world", start=0.0, end=1.5, words=words)],
    )

    _persist_video_brain(video_id, transcript)

    loaded = _load_graph(video_id)
    assert len(loaded.segments) == 1
    assert loaded.segments[0].text == "Hello world"
    assert [word.word for word in loaded.segments[0].words] == [
        "Hello",
        "world",
    ]
    assert [word.start for word in loaded.segments[0].words] == [0.1, 0.6]
    assert [word.end for word in loaded.segments[0].words] == [0.5, 1.2]
    assert [word.confidence for word in loaded.segments[0].words] == [
        0.9,
        0.7,
    ]


def test_persist_preserves_available_speaker_label(tmp_path: Path):
    video_id, _ = _job(tmp_path)
    segment = SimpleNamespace(
        text="A labelled segment",
        start=0.0,
        end=1.0,
        confidence=0.75,
        speaker="SPEAKER_01",
        words=[
            TranscriptWord(
                word="labelled",
                start=0.1,
                end=0.9,
                confidence=0.88,
            )
        ],
    )
    transcript = SimpleNamespace(
        segments=[segment],
        full_text="A labelled segment",
        word_count=1,
        duration_seconds=60.0,
        language="en",
        title="Speaker test",
    )

    _persist_video_brain(video_id, transcript)

    loaded = _load_graph(video_id)
    assert loaded.segments[0].speaker == "SPEAKER_01"


def test_persist_leaves_missing_speaker_absent(tmp_path: Path):
    video_id, _ = _job(tmp_path)
    transcript = _transcript(
        video_id,
        [
            _segment(
                text="No speaker attribution",
                start=0.0,
                end=1.0,
                words=[
                    TranscriptWord(word="speaker", start=0.0, end=0.5),
                ],
            )
        ],
    )

    _persist_video_brain(video_id, transcript)

    loaded = _load_graph(video_id)
    assert loaded.segments[0].speaker is None


def test_persist_marks_transcription_features_as_not_run(tmp_path: Path):
    """Transcription must not seed synthetic measured-looking feature values."""
    video_id, _ = _job(tmp_path)
    transcript = _transcript(
        video_id,
        [_segment(text="A transcript is not an audio analysis", start=0.0, end=1.0)],
    )

    _persist_video_brain(video_id, transcript)

    features = _load_features(video_id)
    assert features.analysis_status == "not_run"
    assert features.analysis_method == "transcription_seed"
    assert features.speech_ratio is None
    assert features.silence_ratio is None
    assert features.music_ratio is None
    assert features.total_audio_events == 0
    assert features.audio_events == []
    assert features.prosody == []
    assert features.analysis_limitations

    routing = VideoIntelligenceGraphService(
        repo=default_repository
    ).load_routing(video_id)
    assert routing is not None
    feature_signals = [
        contribution
        for contribution in routing.classification.signal_contributions
        if contribution.signal.value.startswith("feature_")
    ]
    assert feature_signals == []


def test_persist_preserves_completed_features(tmp_path: Path):
    """Re-transcribing must not downgrade a completed feature analysis."""
    video_id, _ = _job(tmp_path)
    service = VideoIntelligenceGraphService(repo=default_repository)
    completed = FeatureLayer(
        analysis_status="completed",
        analysis_method="test_extractor",
        speech_ratio=0.75,
        silence_ratio=0.1,
    )
    service.save_features(video_id, completed)
    transcript = _transcript(
        video_id,
        [_segment(text="Re-transcribed audio", start=0.0, end=1.0)],
    )

    _persist_video_brain(video_id, transcript)

    features = _load_features(video_id)
    assert features.analysis_status == "completed"
    assert features.analysis_method == "test_extractor"
    assert features.speech_ratio == 0.75
    assert features.silence_ratio == 0.1

    routing = service.load_routing(video_id)
    assert routing is not None
    feature_signal_names = {
        contribution.signal.value
        for contribution in routing.classification.signal_contributions
        if contribution.signal.value.startswith("feature_")
    }
    assert "feature_speech_ratio" in feature_signal_names
    assert "feature_silence_ratio" in feature_signal_names


def test_word_timestamps_survive_persisted_serialization_and_reload(
    tmp_path: Path,
):
    video_id, _ = _job(tmp_path)
    transcript = _transcript(
        video_id,
        [
            _segment(
                text="Serialized words",
                start=0.0,
                end=1.0,
                words=[
                    TranscriptWord(
                        word="Serialized",
                        start=0.1,
                        end=0.4,
                        confidence=0.91,
                    ),
                    TranscriptWord(
                        word="words",
                        start=0.5,
                        end=0.95,
                        confidence=0.82,
                    ),
                ],
            )
        ],
    )

    _persist_video_brain(video_id, transcript)

    record = default_repository.get_graph_layer(
        video_id, GraphLayerType.TRANSCRIPT.value
    )
    assert record is not None
    persisted = json.loads(record.data)
    assert persisted["segments"][0]["words"] == [
        {
            "word": "Serialized",
            "start": 0.1,
            "end": 0.4,
            "confidence": 0.91,
        },
        {
            "word": "words",
            "start": 0.5,
            "end": 0.95,
            "confidence": 0.82,
        },
    ]

    reloaded = _load_graph(video_id)
    assert [word.word for word in reloaded.segments[0].words] == [
        "Serialized",
        "words",
    ]


def test_persisted_word_count_matches_source_transcript(tmp_path: Path):
    video_id, _ = _job(tmp_path)
    transcript = _transcript(
        video_id,
        [
            _segment(
                text="one two",
                start=0.0,
                end=1.0,
                words=[
                    TranscriptWord(word="one", start=0.0, end=0.4),
                    TranscriptWord(word="two", start=0.5, end=1.0),
                ],
                index=0,
            ),
            _segment(
                text="three four five",
                start=1.0,
                end=2.0,
                words=[],
                index=1,
            ),
        ],
    )
    assert transcript.word_count == 5

    _persist_video_brain(video_id, transcript)

    loaded = _load_graph(video_id)
    assert loaded.word_count == transcript.word_count == 5
    assert loaded.full_text == "one two three four five"


def test_cached_transcript_rebuilds_complete_vig(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    video_id, video = _job(tmp_path)
    cached_path = _write_cached(
        video_id,
        _cached_payload(
            video_id,
            [
                {
                    "segment_id": "segment-0",
                    "index": 0,
                    "start": 0.0,
                    "end": 2.0,
                    "text": "Hello world",
                    "confidence": 0.75,
                    "speaker": "SPEAKER_00",
                    "words": [
                        {
                            "word": "Hello",
                            "start": 0.0,
                            "end": 1.0,
                            "confidence": 0.9,
                        },
                        {
                            "word": "world",
                            "start": 1.0,
                            "end": 2.0,
                            "confidence": 0.8,
                        },
                    ],
                    "language": "en",
                }
            ],
        ),
    )

    result, dispatched = _run_cached_transcription(
        monkeypatch, video_id, video
    )

    assert result["success"] is True
    assert result["segment_count"] == 1
    assert result["full_text_length"] == len("Hello world")
    assert dispatched == [{"video_id": video_id, "transcript_path": str(cached_path)}]

    loaded = _load_graph(video_id)
    assert loaded.full_text == "Hello world"
    assert loaded.word_count == 2
    assert loaded.segments[0].speaker == "SPEAKER_00"
    assert [word.word for word in loaded.segments[0].words] == [
        "Hello",
        "world",
    ]
    assert [word.start for word in loaded.segments[0].words] == [0.0, 1.0]


def test_cached_transcript_reuse_keeps_features_not_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    video_id, video = _job(tmp_path)
    _write_cached(
        video_id,
        _cached_payload(
            video_id,
            [
                {
                    "segment_id": "segment-0",
                    "index": 0,
                    "start": 0.0,
                    "end": 2.0,
                    "text": "Cached transcript",
                    "confidence": 0.75,
                }
            ],
        ),
    )

    result, _ = _run_cached_transcription(monkeypatch, video_id, video)
    assert result["success"] is True

    features = _load_features(video_id)
    assert features.analysis_status == "not_run"
    assert features.analysis_method == "transcription_seed"
    assert features.speech_ratio is None
    assert features.total_audio_events == 0
    assert features.analysis_limitations


def test_second_cached_run_replaces_stale_transcript_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    video_id, video = _job(tmp_path)
    _write_cached(
        video_id,
        _cached_payload(
            video_id,
            [
                {
                    "segment_id": "segment-0",
                    "index": 0,
                    "start": 0.0,
                    "end": 1.0,
                    "text": "old transcript",
                    "confidence": 0.5,
                    "words": [
                        {
                            "word": "old",
                            "start": 0.0,
                            "end": 1.0,
                            "confidence": 0.5,
                        }
                    ],
                }
            ],
        ),
    )

    first_result, _ = _run_cached_transcription(monkeypatch, video_id, video)
    assert first_result["success"] is True
    assert [word.word for word in _load_graph(video_id).segments[0].words] == [
        "old"
    ]

    _write_cached(
        video_id,
        _cached_payload(
            video_id,
            [
                {
                    "segment_id": "segment-0",
                    "index": 0,
                    "start": 0.0,
                    "end": 2.0,
                    "text": "new version",
                    "confidence": 0.95,
                    "speaker": "SPEAKER_02",
                    "words": [
                        {
                            "word": "new",
                            "start": 0.0,
                            "end": 1.0,
                            "confidence": 0.95,
                        },
                        {
                            "word": "version",
                            "start": 1.0,
                            "end": 2.0,
                            "confidence": 0.93,
                        },
                    ],
                }
            ],
        ),
    )

    second_result, _ = _run_cached_transcription(monkeypatch, video_id, video)
    assert second_result["success"] is True

    loaded = _load_graph(video_id)
    assert loaded.full_text == "new version"
    assert loaded.word_count == 2
    assert loaded.segments[0].speaker == "SPEAKER_02"
    assert [word.word for word in loaded.segments[0].words] == [
        "new",
        "version",
    ]
    assert "old" not in loaded.full_text


def test_transcript_without_words_remains_compatible(tmp_path: Path):
    video_id, _ = _job(tmp_path)
    transcript = _transcript(
        video_id,
        [
            _segment(
                text="Legacy transcript without word timings",
                start=0.0,
                end=2.0,
                words=[],
                confidence=0.42,
            )
        ],
    )

    _persist_video_brain(video_id, transcript)

    loaded = _load_graph(video_id)
    assert loaded.segments[0].words == []
    assert loaded.segments[0].confidence == 0.42
    assert loaded.word_count == 5
    assert loaded.full_text == "Legacy transcript without word timings"


def test_invalid_word_timestamps_are_not_persisted(tmp_path: Path):
    video_id, _ = _job(tmp_path)
    segment = SimpleNamespace(
        text="good bad after",
        start=0.0,
        end=3.0,
        confidence=0.7,
        words=[
            SimpleNamespace(word="good", start=0.0, end=1.0, confidence=0.9),
            SimpleNamespace(word="bad", start=2.0, end=1.0, confidence=0.9),
            SimpleNamespace(
                word="nonfinite",
                start=float("nan"),
                end=2.5,
                confidence=0.9,
            ),
            SimpleNamespace(word="after", start=2.0, end=3.0, confidence=0.9),
        ],
    )
    transcript = SimpleNamespace(
        segments=[segment],
        full_text="good bad after",
        word_count=3,
        duration_seconds=60.0,
        language="en",
    )

    _persist_video_brain(video_id, transcript)

    loaded = _load_graph(video_id)
    assert [word.word for word in loaded.segments[0].words] == [
        "good",
        "after",
    ]


def test_cached_transcript_summary_still_honours_duration_guard(tmp_path: Path):
    video_id, _ = _job(tmp_path, duration=60.0)
    cached_path = tmp_path / "transcript.json"
    cached_path.write_text(
        json.dumps(
            {
                "duration_seconds": 1.0,
                "segments": [{"text": "truncated"}],
            }
        ),
        encoding="utf-8",
    )

    assert _reuse_transcript(video_id, cached_path) is None
