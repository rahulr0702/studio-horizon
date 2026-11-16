"""Focused tests for Phase 3 media signal extraction and consumption.

The media fixtures are real encoded files created in a temporary directory.
Their *content* is deterministic (synthetic speech-like audio and solid-color
video), so they are unit-test fixtures, not the real-media verification run.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

from services.content_type_router.router import ContentTypeRouter
from services.emotion_intelligence.engine import EmotionIntelligenceEngine
from services.segment_intelligence.models import (
    SegmentLayer,
    SegmentType,
    SemanticSegment,
)
from services.segment_intelligence.signals import extract_all_signals
from services.video_intelligence_graph.extraction import (
    extract_media_signals,
    summarize_extraction,
)
from services.video_intelligence_graph.extraction import audio as audio_module
from services.video_intelligence_graph.extraction.audio import extract_audio_features
from services.video_intelligence_graph.extraction.errors import AnalysisUnavailable
from services.video_intelligence_graph.extraction.visual import extract_visual_structure
from services.video_intelligence_graph.models import (
    GraphMetadata,
    TimeRange,
    TranscriptLayer,
    TranscriptSegment,
    VideoBrain,
)
from services.video_intelligence_graph.service import VideoIntelligenceGraphService


def _write_wav(path: Path, samples: np.ndarray, sample_rate: int = 16_000) -> Path:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())
    return path


def _speech_like(duration: float, sample_rate: int = 16_000) -> np.ndarray:
    """Deterministic voiced signal that the Silero VAD accepts as speech."""
    time = np.arange(int(sample_rate * duration), dtype=np.float64) / sample_rate
    signal = np.zeros_like(time)
    for harmonic in range(1, 15):
        signal += (0.2 / harmonic) * np.sin(
            2.0 * np.pi * 110.0 * harmonic * time + 0.2 * harmonic
        )
    envelope = 0.6 + 0.4 * np.sin(2.0 * np.pi * 3.0 * time)
    return (0.6 * signal * envelope).astype(np.float32)


def _run_ffmpeg(*args: str) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg is required to generate visual test fixtures")
    completed = subprocess.run(
        [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", *args],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if completed.returncode != 0:
        pytest.fail(f"ffmpeg fixture generation failed: {completed.stderr}")


@pytest.fixture(scope="module")
def media_dir(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("phase3-media")


@pytest.fixture(scope="module")
def speech_pause_wav(media_dir: Path) -> Path:
    sample_rate = 16_000
    signal = np.concatenate(
        [
            _speech_like(2.0, sample_rate),
            np.zeros(int(sample_rate * 2.5), dtype=np.float32),
            _speech_like(2.0, sample_rate),
        ]
    )
    return _write_wav(media_dir / "speech_pause.wav", signal, sample_rate)


@pytest.fixture(scope="module")
def no_speech_wav(media_dir: Path) -> Path:
    sample_rate = 16_000
    rng = np.random.default_rng(7)
    noise = rng.normal(0.0, 0.0005, sample_rate * 3).astype(np.float32)
    return _write_wav(media_dir / "no_speech.wav", noise, sample_rate)


@pytest.fixture(scope="module")
def two_scene_video(media_dir: Path) -> Path:
    path = media_dir / "two_scene.mp4"
    _run_ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=c=red:s=160x90:r=10:d=2.5",
        "-f",
        "lavfi",
        "-i",
        "color=c=blue:s=160x90:r=10:d=2.5",
        "-filter_complex",
        "[0:v][1:v]concat=n=2:v=1:a=0[v]",
        "-map",
        "[v]",
        "-c:v",
        "mpeg4",
        "-q:v",
        "2",
        "-pix_fmt",
        "yuv420p",
        str(path),
    )
    return path


@pytest.fixture(scope="module")
def solid_video(media_dir: Path) -> Path:
    path = media_dir / "solid.mp4"
    _run_ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=c=green:s=160x90:r=10:d=3",
        "-c:v",
        "mpeg4",
        "-q:v",
        "2",
        "-pix_fmt",
        "yuv420p",
        str(path),
    )
    return path


class TestAudioFeatureExtraction:
    def test_decodes_real_file_and_extracts_measured_signals(self, speech_pause_wav):
        features = extract_audio_features(speech_pause_wav)

        assert features.analysis_status == "completed"
        assert features.analysis_error is None
        assert features.audio_duration_seconds == pytest.approx(6.5, abs=0.02)
        assert features.audio_sample_rate_hz == 16_000
        assert features.audio_channels == 1
        assert features.music_ratio is None

        assert len(features.prosody) >= 6
        times = [point.time for point in features.prosody]
        assert times == sorted(times)
        assert all(0.0 <= time <= features.audio_duration_seconds for time in times)
        assert all(
            point.energy_db is not None and math.isfinite(point.energy_db)
            for point in features.prosody
        )
        assert all(point.pitch_hz is None for point in features.prosody)
        assert all(point.speaking_rate_wps is None for point in features.prosody)
        assert features.average_energy_db is not None

        assert features.speech_intervals
        for interval in features.speech_intervals:
            assert 0.0 <= interval.start < interval.end <= features.audio_duration_seconds
            assert interval.confidence is None or 0.0 <= interval.confidence <= 1.0
            assert interval.source == "silero_vad_v6_onnx"
        assert features.speech_ratio is not None
        assert 0.0 <= features.speech_ratio <= 1.0
        assert features.silence_ratio is not None
        assert 0.0 < features.silence_ratio <= 1.0

        assert features.audio_events
        for event in features.audio_events:
            assert event.event_type == "silence"
            assert event.source == "numpy_rms_energy_threshold"
            assert event.label == "low_energy_non_speech"
            assert 0.0 <= event.start < event.end <= features.audio_duration_seconds
        assert features.total_audio_events == len(features.audio_events)
        assert any("No audio-event classifier" in item for item in features.analysis_limitations)

    def test_no_speech_media_reports_zero_speech_and_measured_silence(
        self,
        no_speech_wav,
    ):
        features = extract_audio_features(no_speech_wav)

        assert features.analysis_status == "completed"
        assert features.speech_intervals == []
        assert features.speech_ratio == 0.0
        assert features.silence_ratio is not None
        assert features.silence_ratio > 0.9
        assert features.audio_events
        assert all(event.event_type == "silence" for event in features.audio_events)
        assert features.average_energy_db is not None
        assert features.average_energy_db < -45.0

    def test_missing_vad_dependency_is_partial_not_fabricated(
        self,
        speech_pause_wav,
        monkeypatch,
    ):
        def _unavailable(*args, **kwargs):
            raise AnalysisUnavailable("onnxruntime is not installed")

        monkeypatch.setattr(audio_module, "_detect_speech", _unavailable)
        features = extract_audio_features(speech_pause_wav)

        assert features.analysis_status == "partial"
        assert features.analysis_error is None
        assert features.speech_intervals == []
        assert features.speech_ratio is None
        assert features.prosody
        assert features.audio_events
        assert any(
            "Speech activity unavailable" in item and "onnxruntime" in item
            for item in features.analysis_limitations
        )

    def test_video_without_audio_is_explicitly_unavailable(self, two_scene_video):
        features = extract_audio_features(two_scene_video)

        assert features.analysis_status in ("unavailable", "failed")
        assert features.analysis_error
        assert features.speech_intervals == []
        assert features.prosody == []
        assert features.audio_events == []

    def test_missing_media_is_unavailable(self, tmp_path):
        features = extract_audio_features(tmp_path / "missing.mp4")

        assert features.analysis_status == "unavailable"
        assert features.analysis_error is not None
        assert features.speech_intervals == []
        assert features.prosody == []

    def test_empty_and_corrupt_media_fail_explicitly(self, tmp_path):
        empty = tmp_path / "empty.mp4"
        empty.write_bytes(b"")
        corrupt = tmp_path / "corrupt.mp4"
        corrupt.write_bytes(b"this is not media")

        empty_features = extract_audio_features(empty)
        corrupt_features = extract_audio_features(corrupt)

        assert empty_features.analysis_status == "failed"
        assert empty_features.analysis_error is not None
        assert corrupt_features.analysis_status == "failed"
        assert corrupt_features.analysis_error is not None


class TestVisualStructureExtraction:
    def test_extracts_metadata_frames_and_scene_cut_candidate(self, two_scene_video):
        structure = extract_visual_structure(two_scene_video)

        assert structure.analysis_status == "completed"
        assert structure.analysis_error is None
        assert structure.video_duration_seconds == pytest.approx(5.0, abs=0.1)
        assert structure.frame_rate == pytest.approx(10.0, abs=0.01)
        assert structure.width == 160
        assert structure.height == 90
        assert structure.sampled_frame_count >= 9
        assert structure.sampled_frame_count == len(structure.frames)

        frame_times = [frame.time for frame in structure.frames]
        assert frame_times == sorted(frame_times)
        assert all(
            0.0 <= time <= structure.video_duration_seconds
            for time in frame_times
        )
        assert structure.frames[0].change_score is None
        assert all(
            frame.change_score is None or 0.0 <= frame.change_score <= 1.0
            for frame in structure.frames
        )

        cuts = [
            cut
            for segment in structure.segments
            for cut in segment.scene_cuts
        ]
        assert cuts
        assert min(abs(cut.time - 2.5) for cut in cuts) <= 0.6
        assert structure.total_scene_cuts == len(cuts)
        assert structure.total_segments == len(structure.segments)
        assert structure.segments[0].start == 0.0
        assert structure.segments[-1].end == pytest.approx(
            structure.video_duration_seconds,
            abs=1e-6,
        )
        assert all(
            left.end <= right.start + 1e-6
            for left, right in zip(structure.segments, structure.segments[1:])
        )
        assert any("candidates" in item for item in structure.analysis_limitations)

    def test_solid_video_has_no_false_scene_cut(self, solid_video):
        structure = extract_visual_structure(solid_video)

        assert structure.analysis_status == "completed"
        assert structure.sampled_frame_count > 0
        assert structure.total_scene_cuts == 0
        assert structure.total_segments == 1
        assert structure.segments[0].scene_cuts == []

    def test_audio_only_media_has_no_video_stream(self, speech_pause_wav):
        structure = extract_visual_structure(speech_pause_wav)

        assert structure.analysis_status == "unavailable"
        assert structure.analysis_error is not None
        assert "video stream" in structure.analysis_error
        assert structure.frames == []
        assert structure.total_scene_cuts == 0

    def test_missing_pyav_dependency_is_unavailable(
        self,
        two_scene_video,
        monkeypatch,
    ):
        monkeypatch.setitem(sys.modules, "av", None)
        structure = extract_visual_structure(two_scene_video)

        assert structure.analysis_status == "unavailable"
        assert structure.analysis_error is not None
        assert "PyAV" in structure.analysis_error
        assert structure.frames == []

    def test_sample_cap_is_explicit(self, two_scene_video):
        structure = extract_visual_structure(two_scene_video, max_frames=2)

        assert structure.analysis_status == "partial"
        assert structure.sampled_frame_count == 2
        assert any("Sampling cap" in item for item in structure.analysis_limitations)

    def test_missing_and_empty_media_fail_explicitly(self, tmp_path):
        missing = extract_visual_structure(tmp_path / "missing.mp4")
        empty_path = tmp_path / "empty.mp4"
        empty_path.write_bytes(b"")
        empty = extract_visual_structure(empty_path)

        assert missing.analysis_status == "unavailable"
        assert missing.analysis_error is not None
        assert empty.analysis_status == "failed"
        assert empty.analysis_error is not None
        assert missing.frames == empty.frames == []


class TestExtractionOrchestration:
    def test_missing_path_returns_explicit_unavailable_layers(self):
        features, structure = extract_media_signals(None)

        assert features.analysis_status == "unavailable"
        assert structure.analysis_status == "unavailable"
        assert features.analysis_error
        assert structure.analysis_error
        assert features.prosody == []
        assert structure.frames == []

        summary = summarize_extraction(features, structure)
        assert summary["audio"]["status"] == "unavailable"
        assert summary["visual"]["status"] == "unavailable"

    def test_audio_and_visual_extractors_are_independent(
        self,
        speech_pause_wav,
        two_scene_video,
    ):
        audio_features, _ = extract_media_signals(speech_pause_wav)
        _, video_structure = extract_media_signals(two_scene_video)

        assert audio_features.analysis_status == "completed"
        assert video_structure.analysis_status == "completed"


class TestPersistenceAndConsumers:
    @pytest.fixture
    def repo_and_service(self, tmp_path):
        from infrastructure.config import InfrastructureConfig
        from infrastructure.database.repository import Repository

        config = InfrastructureConfig()
        config.DATABASE_URL = f"sqlite:///{tmp_path / 'phase3_graph.db'}"
        config.STORAGE_BASE = tmp_path / "storage"
        config.STORAGE_BASE.mkdir()
        repo = Repository(config=config)
        repo.create_job("vid_phase3", "local")
        service = VideoIntelligenceGraphService(repo=repo)
        return repo, service, config

    def test_layers_round_trip_with_new_fields(
        self,
        repo_and_service,
        speech_pause_wav,
        two_scene_video,
    ):
        repo, service, config = repo_and_service
        features = extract_audio_features(speech_pause_wav)
        structure = extract_visual_structure(two_scene_video)

        service.save_features("vid_phase3", features)
        service.save_structure("vid_phase3", structure)

        loaded_features = service.load_features("vid_phase3")
        loaded_structure = service.load_structure("vid_phase3")

        assert loaded_features is not None
        assert loaded_structure is not None
        assert loaded_features.analysis_status == features.analysis_status
        assert loaded_features.speech_intervals == features.speech_intervals
        assert loaded_features.prosody == features.prosody
        assert loaded_features.audio_events == features.audio_events
        assert loaded_features.analysis_limitations == features.analysis_limitations
        assert loaded_structure.analysis_status == structure.analysis_status
        assert loaded_structure.frames == structure.frames
        assert loaded_structure.segments == structure.segments
        assert loaded_structure.total_scene_cuts == structure.total_scene_cuts
        assert loaded_structure.total_segments == structure.total_segments

        raw_features = json.loads(
            repo.get_graph_layer("vid_phase3", "features").data
        )
        raw_structure = json.loads(
            repo.get_graph_layer("vid_phase3", "structure").data
        )
        assert raw_features["schema_version"] == 2
        assert "speech_intervals" in raw_features
        assert raw_structure["schema_version"] == 2
        assert "frames" in raw_structure

        assert str(config.DATABASE_URL).startswith("sqlite:///")
        assert config.STORAGE_BASE != Path.cwd() / "data" / "reeliq"
        assert Path(config.STORAGE_BASE).is_relative_to(
            Path(config.DATABASE_URL[len("sqlite:///") :]).parent
        )

    def test_v1_layers_remain_readable(self, repo_and_service):
        repo, service, _ = repo_and_service
        legacy = {
            "schema_version": 1,
            "prosody": [],
            "audio_events": [],
            "average_energy_db": None,
            "silence_ratio": None,
            "speech_ratio": None,
            "music_ratio": None,
            "total_audio_events": 0,
        }
        repo.save_graph_layer(
            "vid_phase3",
            "features",
            json.dumps(legacy),
            schema_version=1,
        )

        loaded = service.load_features("vid_phase3")

        assert loaded is not None
        assert loaded.schema_version == 1
        assert loaded.analysis_status == "not_run"
        assert loaded.speech_intervals == []
        assert loaded.analysis_limitations == []

    def test_segment_router_and_emotion_consume_extracted_signals(
        self,
        speech_pause_wav,
        two_scene_video,
    ):
        features = extract_audio_features(speech_pause_wav)
        structure = extract_visual_structure(two_scene_video)
        transcript = TranscriptLayer(
            segments=[
                TranscriptSegment(text="First topic", start=0.0, end=2.5),
                TranscriptSegment(text="Second topic", start=2.5, end=5.0),
            ],
            full_text="First topic Second topic",
            word_count=4,
        )
        metadata = GraphMetadata(
            video_id="vid_consumers",
            duration_seconds=5.0,
        )
        brain = VideoBrain.assemble(
            video_id="vid_consumers",
            metadata=metadata,
            transcript=transcript,
            features=features,
            structure=structure,
        )

        signals = extract_all_signals(brain)
        assert signals["pause"]
        assert signals["scene_cut"]
        assert signals["prosody_change"]
        for group in signals.values():
            for signal in group:
                assert 0.0 <= signal.time <= 5.0 + 1e-6

        routing = ContentTypeRouter().route(brain)
        signal_names = {
            contribution.signal.value
            for contribution in routing.classification.signal_contributions
        }
        assert "feature_speech_ratio" in signal_names
        assert "feature_audio_events" in signal_names
        assert "structure_scene_frequency" in signal_names

        brain.segments = SegmentLayer(
            video_id="vid_consumers",
            segments=[
                SemanticSegment(
                    segment_id="seg_0",
                    video_id="vid_consumers",
                    segment_index=0,
                    time_range=TimeRange(start=0.0, end=5.0),
                    segment_type=SegmentType.STRUCTURAL,
                    confidence=0.8,
                    transcript_excerpt="First topic Second topic",
                )
            ],
            total_segments=1,
        )
        emotions = EmotionIntelligenceEngine().analyze(brain)

        assert emotions.total_segments == 1
        evidence = emotions.segments[0].supporting_evidence
        assert evidence["prosody_points_in_segment"] > 0
        assert evidence["audio_event_contribution"] < 0.0
