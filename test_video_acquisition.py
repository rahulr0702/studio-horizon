"""
tests/test_video_acquisition.py

Unit and integration tests for the video_acquisition module.

Run with:
    pytest services/video_acquisition/tests/ -v

Tests use mocking to avoid real network calls or FFmpeg dependencies.
Integration tests (marked @pytest.mark.integration) require actual
FFmpeg installation and are skipped in CI by default.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch, mock_open

import pytest


# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture
def temp_dir(tmp_path):
    """Provide a clean temporary directory."""
    return tmp_path


@pytest.fixture
def sample_ffprobe_output():
    """Realistic ffprobe JSON output for a 1080p H.264 video."""
    return {
        "streams": [
            {
                "index": 0,
                "codec_name": "h264",
                "codec_type": "video",
                "width": 1920,
                "height": 1080,
                "r_frame_rate": "30/1",
                "avg_frame_rate": "30/1",
                "bit_rate": "4000000",
            },
            {
                "index": 1,
                "codec_name": "aac",
                "codec_type": "audio",
                "channels": 2,
                "sample_rate": "44100",
                "bit_rate": "128000",
            },
        ],
        "format": {
            "filename": "/tmp/test.mp4",
            "format_name": "mp4",
            "duration": "120.5",
            "tags": {"title": "Test Video"},
        },
    }


# ── URL Validator Tests ────────────────────────────────────────────────────────

class TestURLValidator:
    from services.video_acquisition.validators.url_validator import classify_url, Platform

    def test_standard_youtube_url(self):
        from services.video_acquisition.validators.url_validator import classify_url
        result = classify_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
        assert result.is_valid is True
        assert result.video_id == "dQw4w9WgXcQ"
        assert result.normalised_url == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"

    def test_short_youtube_url(self):
        from services.video_acquisition.validators.url_validator import classify_url
        result = classify_url("https://youtu.be/dQw4w9WgXcQ")
        assert result.is_valid is True
        assert result.video_id == "dQw4w9WgXcQ"

    def test_youtube_shorts_url(self):
        from services.video_acquisition.validators.url_validator import classify_url
        result = classify_url("https://www.youtube.com/shorts/dQw4w9WgXcQ")
        assert result.is_valid is True
        assert result.video_id == "dQw4w9WgXcQ"

    def test_youtube_embed_url(self):
        from services.video_acquisition.validators.url_validator import classify_url
        result = classify_url("https://www.youtube.com/embed/dQw4w9WgXcQ")
        assert result.is_valid is True

    def test_url_without_scheme(self):
        from services.video_acquisition.validators.url_validator import classify_url
        result = classify_url("youtube.com/watch?v=dQw4w9WgXcQ")
        # Should still be detected by regex
        assert result.is_valid is True

    def test_unsupported_platform(self):
        from services.video_acquisition.validators.url_validator import classify_url
        result = classify_url("https://vimeo.com/123456789")
        assert result.is_valid is False
        assert "not supported" in result.error.lower()

    def test_empty_url(self):
        from services.video_acquisition.validators.url_validator import classify_url
        result = classify_url("")
        assert result.is_valid is False

    def test_malformed_url(self):
        from services.video_acquisition.validators.url_validator import classify_url
        result = classify_url("not_a_url_at_all")
        assert result.is_valid is False

    def test_url_with_extra_params(self):
        from services.video_acquisition.validators.url_validator import classify_url
        result = classify_url(
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ&list=PLxxx&index=1"
        )
        assert result.is_valid is True
        assert result.video_id == "dQw4w9WgXcQ"

    def test_whitespace_stripped(self):
        from services.video_acquisition.validators.url_validator import classify_url
        result = classify_url("  https://youtu.be/dQw4w9WgXcQ  ")
        assert result.is_valid is True


# ── Metadata Extractor Tests ───────────────────────────────────────────────────

class TestMetadataExtractor:

    def test_extract_video_info(self, sample_ffprobe_output):
        from services.video_acquisition.metadata.extractor import extract_video_info
        info = extract_video_info(sample_ffprobe_output)
        assert info.codec == "h264"
        assert info.fps == 30.0
        assert info.resolution.width == 1920
        assert info.resolution.height == 1080
        assert info.bitrate_kbps == 4000

    def test_extract_audio_info(self, sample_ffprobe_output):
        from services.video_acquisition.metadata.extractor import extract_audio_info
        info = extract_audio_info(sample_ffprobe_output)
        assert info is not None
        assert info.codec == "aac"
        assert info.channels == 2
        assert info.sample_rate == 44100

    def test_extract_duration(self, sample_ffprobe_output):
        from services.video_acquisition.metadata.extractor import extract_duration
        duration = extract_duration(sample_ffprobe_output)
        assert duration == pytest.approx(120.5)

    def test_extract_title(self, sample_ffprobe_output):
        from services.video_acquisition.metadata.extractor import extract_title_from_probe
        title = extract_title_from_probe(sample_ffprobe_output)
        assert title == "Test Video"

    def test_no_video_stream_raises(self):
        from services.video_acquisition.metadata.extractor import extract_video_info
        from services.video_acquisition.exceptions.acquisition_errors import MetadataExtractionError
        probe = {"streams": [], "format": {}}
        with pytest.raises(MetadataExtractionError):
            extract_video_info(probe)

    def test_no_audio_stream_returns_none(self):
        from services.video_acquisition.metadata.extractor import extract_audio_info
        probe = {"streams": [{"codec_type": "video", "codec_name": "h264",
                               "width": 1920, "height": 1080,
                               "r_frame_rate": "30/1"}]}
        result = extract_audio_info(probe)
        assert result is None

    def test_parse_rational_fps(self):
        from services.video_acquisition.metadata.extractor import _parse_rational
        assert _parse_rational("30/1") == pytest.approx(30.0)
        assert _parse_rational("30000/1001") == pytest.approx(29.97, rel=0.01)
        assert _parse_rational("25/1") == pytest.approx(25.0)
        assert _parse_rational("0/0") == 0.0

    def test_resolution_aspect_ratio(self):
        from services.video_acquisition.contracts.media_contracts import Resolution
        r = Resolution(width=1920, height=1080)
        assert r.aspect_ratio == pytest.approx(16 / 9, rel=0.01)
        assert r.is_vertical is False
        assert r.label == "1080p"

    def test_vertical_resolution(self):
        from services.video_acquisition.contracts.media_contracts import Resolution
        r = Resolution(width=1080, height=1920)
        assert r.is_vertical is True


# ── Media Contracts Tests ──────────────────────────────────────────────────────

class TestMediaContracts:

    def test_media_object_construction(self, tmp_path):
        from services.video_acquisition.contracts.media_contracts import (
            MediaObject, MediaStatus, SourceType, VideoInfo, Resolution
        )
        # Create a dummy file so path validation passes
        fake_video = tmp_path / "test.mp4"
        fake_video.write_bytes(b"fake")

        obj = MediaObject(
            source_type=SourceType.YOUTUBE,
            source_url="https://www.youtube.com/watch?v=test",
            title="Test",
            duration_seconds=60.0,
            video=VideoInfo(
                codec="h264",
                fps=30.0,
                resolution=Resolution(width=1920, height=1080),
            ),
            local_video_path=str(fake_video),
            status=MediaStatus.READY,
        )
        assert obj.fps == 30.0
        assert obj.video_codec == "h264"
        assert obj.resolution.width == 1920

    def test_relative_path_raises(self):
        from services.video_acquisition.contracts.media_contracts import (
            MediaObject, SourceType, VideoInfo, Resolution
        )
        with pytest.raises(Exception):
            MediaObject(
                source_type=SourceType.YOUTUBE,
                title="Test",
                duration_seconds=60.0,
                video=VideoInfo(codec="h264", fps=30.0,
                                resolution=Resolution(width=1920, height=1080)),
                local_video_path="relative/path.mp4",
            )

    def test_pipeline_dict_serialisable(self, tmp_path):
        from services.video_acquisition.contracts.media_contracts import (
            MediaObject, MediaStatus, SourceType, VideoInfo, Resolution
        )
        fake_video = tmp_path / "test.mp4"
        fake_video.write_bytes(b"fake")

        obj = MediaObject(
            source_type=SourceType.LOCAL,
            title="Test",
            duration_seconds=30.0,
            video=VideoInfo(codec="h264", fps=25.0,
                            resolution=Resolution(width=1280, height=720)),
            local_video_path=str(fake_video),
            status=MediaStatus.READY,
        )
        d = obj.to_pipeline_dict()
        # Should be JSON serialisable
        serialised = json.dumps(d)
        assert "video_id" in serialised


# ── Temp Manager Tests ─────────────────────────────────────────────────────────

class TestTempManager:

    def test_track_and_cleanup(self, tmp_path):
        from services.video_acquisition.config import AcquisitionConfig
        from services.video_acquisition.temp_manager.file_tracker import TempFileTracker

        config = AcquisitionConfig()
        config.TEMP_DIR = tmp_path / "temp"
        config.MEDIA_DIR = tmp_path / "media"
        config.THUMBNAIL_DIR = tmp_path / "thumbnails"
        config.AUDIO_DIR = tmp_path / "audio"

        tracker = TempFileTracker(config)
        vid = str(uuid.uuid4())

        # Create a real file and register it
        test_file = tmp_path / "test.tmp"
        test_file.write_text("test")
        tracker.register(vid, test_file)

        assert test_file.exists()
        count = tracker.cleanup(vid)
        assert count == 1
        assert not test_file.exists()

    def test_session_context_manager(self, tmp_path):
        from services.video_acquisition.config import AcquisitionConfig
        from services.video_acquisition.temp_manager.file_tracker import TempFileTracker

        config = AcquisitionConfig()
        config.TEMP_DIR = tmp_path / "temp"
        config.MEDIA_DIR = tmp_path / "media"
        config.THUMBNAIL_DIR = tmp_path / "thumbnails"
        config.AUDIO_DIR = tmp_path / "audio"

        tracker = TempFileTracker(config)
        vid = str(uuid.uuid4())

        test_file = tmp_path / "tracked.tmp"
        test_file.write_text("data")

        with tracker.session(vid) as sess:
            sess.track(test_file)
            assert test_file.exists()

        # File should be cleaned up on context exit
        assert not test_file.exists()

    def test_cleanup_nonexistent_is_safe(self, tmp_path):
        from services.video_acquisition.config import AcquisitionConfig
        from services.video_acquisition.temp_manager.file_tracker import TempFileTracker

        config = AcquisitionConfig()
        config.TEMP_DIR = tmp_path / "temp"
        config.MEDIA_DIR = tmp_path / "media"
        config.THUMBNAIL_DIR = tmp_path / "thumbnails"
        config.AUDIO_DIR = tmp_path / "audio"

        tracker = TempFileTracker(config)
        # Should not raise
        count = tracker.cleanup("nonexistent-id")
        assert count == 0


# ── Needs Normalisation Tests ──────────────────────────────────────────────────

class TestNeedsNormalisation:

    def test_already_normalised_file(self, tmp_path):
        from unittest.mock import patch
        from services.video_acquisition.normalizers.media_normalizer import needs_normalisation
        from services.video_acquisition.config import default_config

        fake_mp4 = tmp_path / "test.mp4"
        fake_mp4.write_bytes(b"fake")

        mock_probe = {
            "streams": [
                {"codec_type": "video", "codec_name": "h264", "width": 1920, "height": 1080,
                 "r_frame_rate": "30/1", "pix_fmt": "yuv420p"},
                {"codec_type": "audio", "codec_name": "aac", "channels": 2,
                 "sample_rate": "44100"},
            ],
            "format": {"format_name": "mp4", "duration": "60.0"},
        }

        with patch(
            "services.video_acquisition.normalizers.profile_detector.probe_media",
            return_value=mock_probe,
        ):
            result = needs_normalisation(fake_mp4, default_config)

        assert result is False

    def test_mkv_requires_normalisation(self, tmp_path):
        from unittest.mock import patch
        from services.video_acquisition.normalizers.media_normalizer import needs_normalisation
        from services.video_acquisition.config import default_config

        fake_mkv = tmp_path / "test.mkv"
        fake_mkv.write_bytes(b"fake")

        mock_probe = {
            "streams": [
                {"codec_type": "video", "codec_name": "h264", "width": 1920, "height": 1080,
                 "r_frame_rate": "30/1", "pix_fmt": "yuv420p"},
                {"codec_type": "audio", "codec_name": "aac", "channels": 2,
                 "sample_rate": "44100"},
            ],
            "format": {"format_name": "matroska", "duration": "60.0"},
        }

        with patch(
            "services.video_acquisition.normalizers.profile_detector.probe_media",
            return_value=mock_probe,
        ):
            result = needs_normalisation(fake_mkv, default_config)

        assert result is True


# ── Exception Hierarchy Tests ──────────────────────────────────────────────────

class TestExceptions:

    def test_recovery_flags(self):
        from services.video_acquisition.exceptions.acquisition_errors import (
            NetworkError, PrivateVideoError, DownloadError
        )
        assert NetworkError("test").recoverable is True
        assert PrivateVideoError("test").recoverable is False
        assert DownloadError("test").recoverable is False

    def test_inheritance(self):
        from services.video_acquisition.exceptions.acquisition_errors import (
            AcquisitionError, DownloadError, NetworkError, ValidationError, InvalidURLError
        )
        assert issubclass(NetworkError, DownloadError)
        assert issubclass(DownloadError, AcquisitionError)
        assert issubclass(InvalidURLError, ValidationError)
        assert issubclass(ValidationError, AcquisitionError)


# ── Profile Detector Tests ──────────────────────────────────────────────────────

class TestProfileDetector:

    def _make_probe(self, **overrides) -> dict:
        base = {
            "streams": [
                {"codec_type": "video", "codec_name": "h264", "width": 1920,
                 "height": 1080, "r_frame_rate": "30/1", "pix_fmt": "yuv420p"},
                {"codec_type": "audio", "codec_name": "aac", "channels": 2,
                 "sample_rate": "44100"},
            ],
            "format": {"format_name": "mp4", "duration": "60.0"},
        }
        # Deep merge overrides
        for key, val in overrides.items():
            if isinstance(val, dict):
                for k2, v2 in val.items():
                    if isinstance(v2, list):
                        base[key][k2] = v2
                    elif isinstance(v2, dict):
                        base[key][k2].update(v2)
                    else:
                        base[key][k2] = v2
            else:
                base[key] = val
        return base

    def test_fully_compliant_profile(self, tmp_path):
        from unittest.mock import patch
        from services.video_acquisition.normalizers.profile_detector import detect_profile
        from services.video_acquisition.config import default_config

        fake = tmp_path / "test.mp4"
        fake.write_bytes(b"fake")

        with patch(
            "services.video_acquisition.normalizers.profile_detector.probe_media",
            return_value=self._make_probe(),
        ):
            profile = detect_profile(fake, default_config)

        assert profile.is_fully_compliant is True
        assert profile.needs_video_transcode is False
        assert profile.needs_audio_transcode is False
        assert profile.container == "mp4"
        assert profile.video_codec == "h264"
        assert profile.pixel_format == "yuv420p"
        assert profile.audio_codec == "aac"
        assert profile.fps == pytest.approx(30.0)
        assert profile.audio_channels == 2
        assert profile.audio_sample_rate == 44100

    def test_noncompliant_video_codec(self, tmp_path):
        from unittest.mock import patch
        from services.video_acquisition.normalizers.profile_detector import detect_profile
        from services.video_acquisition.config import default_config

        fake = tmp_path / "test.mkv"
        fake.write_bytes(b"fake")

        with patch(
            "services.video_acquisition.normalizers.profile_detector.probe_media",
            return_value=self._make_probe(),
        ):
            # Override to VP9
            probe = self._make_probe()
            probe["streams"][0]["codec_name"] = "vp9"
            with patch(
                "services.video_acquisition.normalizers.profile_detector.probe_media",
                return_value=probe,
            ):
                profile = detect_profile(fake, default_config)

        assert profile.is_fully_compliant is False
        assert profile.needs_video_transcode is True
        assert profile.video_codec == "vp9"

    def test_noncompliant_pixel_format(self, tmp_path):
        from unittest.mock import patch
        from services.video_acquisition.normalizers.profile_detector import detect_profile
        from services.video_acquisition.config import default_config

        fake = tmp_path / "test.mp4"
        fake.write_bytes(b"fake")

        probe = self._make_probe()
        probe["streams"][0]["pix_fmt"] = "yuv422p"

        with patch(
            "services.video_acquisition.normalizers.profile_detector.probe_media",
            return_value=probe,
        ):
            profile = detect_profile(fake, default_config)

        assert profile.needs_video_transcode is True
        assert profile.is_pixel_format_compliant is False

    def test_noncompliant_fps(self, tmp_path):
        from unittest.mock import patch
        from services.video_acquisition.normalizers.profile_detector import detect_profile
        from services.video_acquisition.config import AcquisitionConfig

        config = AcquisitionConfig()
        config.NORMALIZE_TARGET_FPS = 30

        fake = tmp_path / "test.mp4"
        fake.write_bytes(b"fake")

        probe = self._make_probe()
        probe["streams"][0]["r_frame_rate"] = "24000/1001"  # ~23.976

        with patch(
            "services.video_acquisition.normalizers.profile_detector.probe_media",
            return_value=probe,
        ):
            profile = detect_profile(fake, config)

        assert profile.needs_video_transcode is True
        assert profile.is_fps_compliant is False
        assert profile.fps == pytest.approx(23.976, rel=0.01)

    def test_noncompliant_audio_codec(self, tmp_path):
        from unittest.mock import patch
        from services.video_acquisition.normalizers.profile_detector import detect_profile
        from services.video_acquisition.config import default_config

        fake = tmp_path / "test.mp4"
        fake.write_bytes(b"fake")

        probe = self._make_probe()
        probe["streams"][1]["codec_name"] = "mp3"

        with patch(
            "services.video_acquisition.normalizers.profile_detector.probe_media",
            return_value=probe,
        ):
            profile = detect_profile(fake, default_config)

        assert profile.needs_audio_transcode is True
        assert profile.is_audio_codec_compliant is False

    def test_noncompliant_audio_channels(self, tmp_path):
        from unittest.mock import patch
        from services.video_acquisition.normalizers.profile_detector import detect_profile
        from services.video_acquisition.config import default_config

        fake = tmp_path / "test.mp4"
        fake.write_bytes(b"fake")

        probe = self._make_probe()
        probe["streams"][1]["channels"] = 6  # 5.1 surround

        with patch(
            "services.video_acquisition.normalizers.profile_detector.probe_media",
            return_value=probe,
        ):
            profile = detect_profile(fake, default_config)

        assert profile.needs_audio_transcode is True
        assert profile.is_audio_channels_compliant is False

    def test_noncompliant_container(self, tmp_path):
        from unittest.mock import patch
        from services.video_acquisition.normalizers.profile_detector import detect_profile
        from services.video_acquisition.config import default_config

        fake = tmp_path / "test.mkv"
        fake.write_bytes(b"fake")

        probe = self._make_probe()
        probe["format"]["format_name"] = "matroska"

        with patch(
            "services.video_acquisition.normalizers.profile_detector.probe_media",
            return_value=probe,
        ):
            profile = detect_profile(fake, default_config)

        assert profile.is_fully_compliant is False
        assert profile.is_container_compliant is False

    def test_probe_failure_fallback(self, tmp_path):
        from unittest.mock import patch
        from services.video_acquisition.normalizers.profile_detector import detect_profile
        from services.video_acquisition.config import default_config

        fake = tmp_path / "test.mp4"
        fake.write_bytes(b"fake")

        with patch(
            "services.video_acquisition.normalizers.profile_detector.probe_media",
            side_effect=Exception("probe failed"),
        ):
            profile = detect_profile(fake, default_config)

        # Fallback profile: fully non-compliant
        assert profile.is_fully_compliant is False
        assert profile.needs_video_transcode is True
        assert profile.needs_audio_transcode is True

    def test_duration_anomaly_high_fps(self, tmp_path):
        from unittest.mock import patch
        from services.video_acquisition.normalizers.profile_detector import detect_profile
        from services.video_acquisition.config import default_config

        fake = tmp_path / "test.mp4"
        fake.write_bytes(b"fake")

        probe = self._make_probe()
        probe["streams"][0]["r_frame_rate"] = "120/1"  # 120 fps

        with patch(
            "services.video_acquisition.normalizers.profile_detector.probe_media",
            return_value=probe,
        ):
            profile = detect_profile(fake, default_config)

        assert profile.fps == pytest.approx(120.0)
        assert profile.needs_video_transcode is False  # fps target 0 = no constraint

    def test_no_audio_stream(self, tmp_path):
        from unittest.mock import patch
        from services.video_acquisition.normalizers.profile_detector import detect_profile
        from services.video_acquisition.config import default_config

        fake = tmp_path / "test.mp4"
        fake.write_bytes(b"fake")

        probe = self._make_probe()
        probe["streams"] = [probe["streams"][0]]  # remove audio stream

        with patch(
            "services.video_acquisition.normalizers.profile_detector.probe_media",
            return_value=probe,
        ):
            profile = detect_profile(fake, default_config)

        assert profile.has_audio is False
        assert profile.needs_audio_transcode is True
        assert profile.audio_codec is None


# ── FFmpeg Command Builder Tests ─────────────────────────────────────────────────

class TestFFmpegCommandBuilder:

    def test_build_full_transcode(self):
        from services.video_acquisition.normalizers.ffmpeg_command_builder import (
            FFmpegCommandBuilder,
        )
        from pathlib import Path

        cmd = (
            FFmpegCommandBuilder(ffmpeg_bin="ffmpeg")
            .input(Path("in.mp4"))
            .transcode_video(codec="libx264", preset="fast", crf=18, pixel_fmt="yuv420p")
            .transcode_audio(codec="aac", channels=2, sample_rate=44100)
            .set_movflags("+faststart")
            .set_log_level("error")
            .output(Path("out.mp4"))
            .build()
        )

        assert cmd[0] == "ffmpeg"
        assert "-i" in cmd
        assert "in.mp4" in cmd
        assert "-c:v" in cmd
        assert "libx264" in cmd
        assert "-preset" in cmd
        assert "fast" in cmd
        assert "-crf" in cmd
        assert "18" in cmd
        assert "-pix_fmt" in cmd
        assert "yuv420p" in cmd
        assert "-c:a" in cmd
        assert "aac" in cmd
        assert "-ac" in cmd
        assert "2" in cmd
        assert "-ar" in cmd
        assert "44100" in cmd
        assert "-movflags" in cmd
        assert "+faststart" in cmd
        assert "-loglevel" in cmd
        assert "error" in cmd
        assert cmd[-1] == "out.mp4"

    def test_build_stream_copy_video(self):
        from services.video_acquisition.normalizers.ffmpeg_command_builder import (
            FFmpegCommandBuilder,
        )
        from pathlib import Path

        cmd = (
            FFmpegCommandBuilder(ffmpeg_bin="ffmpeg")
            .input(Path("in.mp4"))
            .stream_copy_video()
            .transcode_audio(codec="aac", channels=2, sample_rate=44100)
            .output(Path("out.mp4"))
            .build()
        )

        assert "-c:v" in cmd
        assert "copy" in cmd
        assert "-c:a" in cmd
        assert "aac" in cmd
        # No transcode video args
        assert "-preset" not in cmd
        assert "-crf" not in cmd

    def test_build_stream_copy_audio(self):
        from services.video_acquisition.normalizers.ffmpeg_command_builder import (
            FFmpegCommandBuilder,
        )
        from pathlib import Path

        cmd = (
            FFmpegCommandBuilder(ffmpeg_bin="ffmpeg")
            .input(Path("in.mp4"))
            .transcode_video(codec="libx264", preset="fast", crf=18, pixel_fmt="yuv420p")
            .stream_copy_audio()
            .output(Path("out.mp4"))
            .build()
        )

        assert "-c:v" in cmd
        assert "libx264" in cmd
        assert "-c:a" in cmd
        assert "copy" in cmd

    def test_build_full_stream_copy(self):
        from services.video_acquisition.normalizers.ffmpeg_command_builder import (
            FFmpegCommandBuilder,
        )
        from pathlib import Path

        cmd = (
            FFmpegCommandBuilder(ffmpeg_bin="ffmpeg")
            .input(Path("in.mkv"))
            .stream_copy_video()
            .stream_copy_audio()
            .output(Path("out.mp4"))
            .build()
        )

        assert "-c:v" in cmd
        assert "copy" in cmd
        assert "-c:a" in cmd
        assert "copy" in cmd
        assert "-preset" not in cmd
        assert "-crf" not in cmd

    def test_encoder_strategy_software(self):
        from services.video_acquisition.normalizers.ffmpeg_command_builder import (
            FFmpegCommandBuilder, EncoderStrategy,
        )

        builder = FFmpegCommandBuilder(encoder_strategy=EncoderStrategy.SOFTWARE)
        assert builder.strategy_h264_encoder() == "libx264"
        assert builder.strategy_hevc_encoder() == "libx265"

    def test_encoder_strategy_nvenc(self):
        from services.video_acquisition.normalizers.ffmpeg_command_builder import (
            FFmpegCommandBuilder, EncoderStrategy,
        )

        builder = FFmpegCommandBuilder(encoder_strategy=EncoderStrategy.NVENC)
        assert builder.strategy_h264_encoder() == "h264_nvenc"
        assert builder.strategy_hevc_encoder() == "hevc_nvenc"

    def test_encoder_strategy_vaapi(self):
        from services.video_acquisition.normalizers.ffmpeg_command_builder import (
            FFmpegCommandBuilder, EncoderStrategy,
        )

        builder = FFmpegCommandBuilder(encoder_strategy=EncoderStrategy.VAAPI)
        assert builder.strategy_h264_encoder() == "h264_vaapi"
        assert builder.strategy_hevc_encoder() == "hevc_vaapi"

    def test_duplicate_video_action_raises(self):
        from services.video_acquisition.normalizers.ffmpeg_command_builder import (
            FFmpegCommandBuilder,
        )
        from pathlib import Path

        builder = (
            FFmpegCommandBuilder()
            .input(Path("in.mp4"))
            .transcode_video(codec="libx264", preset="fast", crf=18, pixel_fmt="yuv420p")
        )
        with pytest.raises(RuntimeError, match="already set"):
            builder.stream_copy_video()

    def test_missing_input_raises(self):
        from services.video_acquisition.normalizers.ffmpeg_command_builder import (
            FFmpegCommandBuilder,
        )
        from pathlib import Path

        builder = (
            FFmpegCommandBuilder()
            .transcode_video(codec="libx264", preset="fast", crf=18, pixel_fmt="yuv420p")
            .output(Path("out.mp4"))
        )
        with pytest.raises(RuntimeError, match="Input not set"):
            builder.build()

    def test_missing_output_raises(self):
        from services.video_acquisition.normalizers.ffmpeg_command_builder import (
            FFmpegCommandBuilder,
        )
        from pathlib import Path

        builder = (
            FFmpegCommandBuilder()
            .input(Path("in.mp4"))
            .stream_copy_video()
            .stream_copy_audio()
        )
        with pytest.raises(RuntimeError, match="Output not set"):
            builder.build()

    def test_fps_parameter_included(self):
        from services.video_acquisition.normalizers.ffmpeg_command_builder import (
            FFmpegCommandBuilder,
        )
        from pathlib import Path

        cmd = (
            FFmpegCommandBuilder(ffmpeg_bin="ffmpeg")
            .input(Path("in.mp4"))
            .transcode_video(
                codec="libx264", preset="fast", crf=18,
                pixel_fmt="yuv420p", fps=30,
            )
            .stream_copy_audio()
            .output(Path("out.mp4"))
            .build()
        )

        assert "-r" in cmd
        assert "30" in cmd


# ── Normalization Pipeline Tests ────────────────────────────────────────────────

class TestNormalizationPipeline:

    def test_fully_compliant_bypasses_transcode(self, tmp_path):
        from unittest.mock import patch
        from services.video_acquisition.normalizers.normalization_pipeline import (
            NormalizationPipeline,
        )
        from services.video_acquisition.config import AcquisitionConfig

        config = AcquisitionConfig()
        config.NORMALIZE_TARGET_FPS = 0
        config.FFPROBE_BINARY = "ffprobe"
        config.FFMPEG_LOG_LEVEL = "error"

        source = tmp_path / "source.mp4"
        source.write_bytes(b"video data")
        dest = tmp_path / "dest.mp4"

        probe = {
            "streams": [
                {"codec_type": "video", "codec_name": "h264", "width": 1920,
                 "height": 1080, "r_frame_rate": "30/1", "pix_fmt": "yuv420p"},
                {"codec_type": "audio", "codec_name": "aac", "channels": 2,
                 "sample_rate": "44100"},
            ],
            "format": {"format_name": "mp4", "duration": "60.0"},
        }

        with patch(
            "services.video_acquisition.normalizers.normalization_pipeline.detect_profile",
            return_value=None,
        ) as mock_detect:
            from services.video_acquisition.normalizers.profile_detector import MediaProfile
            compliant_profile = MediaProfile(
                container="mp4", video_codec="h264", audio_codec="aac",
                pixel_format="yuv420p", fps=30.0, width=1920, height=1080,
                has_audio=True, audio_channels=2, audio_sample_rate=44100,
                is_container_compliant=True, is_video_codec_compliant=True,
                is_audio_codec_compliant=True, is_pixel_format_compliant=True,
                is_fps_compliant=True, is_audio_channels_compliant=True,
                is_audio_sample_rate_compliant=True,
                needs_video_transcode=False, needs_audio_transcode=False,
                is_fully_compliant=True,
            )
            mock_detect.return_value = compliant_profile

            pipeline = NormalizationPipeline(config)
            result = pipeline.run(source, dest)

        assert result.was_required is False
        assert result.output_path == dest
        assert dest.exists()
        assert dest.read_bytes() == b"video data"

    def test_video_transcode_decision(self):
        from services.video_acquisition.normalizers.normalization_pipeline import (
            NormalizationPipeline,
        )
        from services.video_acquisition.normalizers.profile_detector import MediaProfile
        from services.video_acquisition.config import default_config

        profile = MediaProfile(
            container="mp4", video_codec="vp9", audio_codec="aac",
            pixel_format="yuv420p", fps=30.0, width=1920, height=1080,
            has_audio=True, audio_channels=2, audio_sample_rate=44100,
            is_container_compliant=True, is_video_codec_compliant=False,
            is_audio_codec_compliant=True, is_pixel_format_compliant=True,
            is_fps_compliant=True, is_audio_channels_compliant=True,
            is_audio_sample_rate_compliant=True,
            needs_video_transcode=True, needs_audio_transcode=False,
            is_fully_compliant=False,
        )

        pipeline = NormalizationPipeline(default_config)
        decision = pipeline._decide(profile, force=False)

        assert decision.should_normalize is True
        assert decision.video_action == "transcode"
        assert decision.audio_action == "stream_copy"
        assert "codec=vp9" in decision.decision_reason

    def test_audio_transcode_decision(self):
        from services.video_acquisition.normalizers.normalization_pipeline import (
            NormalizationPipeline,
        )
        from services.video_acquisition.normalizers.profile_detector import MediaProfile
        from services.video_acquisition.config import default_config

        profile = MediaProfile(
            container="mp4", video_codec="h264", audio_codec="mp3",
            pixel_format="yuv420p", fps=30.0, width=1920, height=1080,
            has_audio=True, audio_channels=2, audio_sample_rate=44100,
            is_container_compliant=True, is_video_codec_compliant=True,
            is_audio_codec_compliant=False, is_pixel_format_compliant=True,
            is_fps_compliant=True, is_audio_channels_compliant=True,
            is_audio_sample_rate_compliant=True,
            needs_video_transcode=False, needs_audio_transcode=True,
            is_fully_compliant=False,
        )

        pipeline = NormalizationPipeline(default_config)
        decision = pipeline._decide(profile, force=False)

        assert decision.should_normalize is True
        assert decision.video_action == "stream_copy"
        assert decision.audio_action == "transcode"
        assert "codec=mp3" in decision.decision_reason

    def test_full_transcode_decision(self):
        from services.video_acquisition.normalizers.normalization_pipeline import (
            NormalizationPipeline,
        )
        from services.video_acquisition.normalizers.profile_detector import MediaProfile
        from services.video_acquisition.config import default_config

        profile = MediaProfile(
            container="webm", video_codec="vp9", audio_codec="opus",
            pixel_format="yuv420p", fps=30.0, width=1920, height=1080,
            has_audio=True, audio_channels=2, audio_sample_rate=48000,
            is_container_compliant=False, is_video_codec_compliant=False,
            is_audio_codec_compliant=False, is_pixel_format_compliant=True,
            is_fps_compliant=True, is_audio_channels_compliant=True,
            is_audio_sample_rate_compliant=False,
            needs_video_transcode=True, needs_audio_transcode=True,
            is_fully_compliant=False,
        )

        pipeline = NormalizationPipeline(default_config)
        decision = pipeline._decide(profile, force=False)

        assert decision.should_normalize is True
        assert decision.video_action == "transcode"
        assert decision.audio_action == "transcode"

    def test_remux_decision(self):
        """Container not MP4 but codecs compliant → stream copy (remux)."""
        from services.video_acquisition.normalizers.normalization_pipeline import (
            NormalizationPipeline,
        )
        from services.video_acquisition.normalizers.profile_detector import MediaProfile
        from services.video_acquisition.config import default_config

        profile = MediaProfile(
            container="mov", video_codec="h264", audio_codec="aac",
            pixel_format="yuv420p", fps=30.0, width=1920, height=1080,
            has_audio=True, audio_channels=2, audio_sample_rate=44100,
            is_container_compliant=False, is_video_codec_compliant=True,
            is_audio_codec_compliant=True, is_pixel_format_compliant=True,
            is_fps_compliant=True, is_audio_channels_compliant=True,
            is_audio_sample_rate_compliant=True,
            needs_video_transcode=False, needs_audio_transcode=False,
            is_fully_compliant=False,
        )

        pipeline = NormalizationPipeline(default_config)
        decision = pipeline._decide(profile, force=False)

        assert decision.should_normalize is True
        assert decision.video_action == "stream_copy"
        assert decision.audio_action == "stream_copy"
        assert decision.needs_remux is True

    def test_force_full_transcode(self):
        from services.video_acquisition.normalizers.normalization_pipeline import (
            NormalizationPipeline,
        )
        from services.video_acquisition.normalizers.profile_detector import MediaProfile
        from services.video_acquisition.config import default_config

        profile = MediaProfile(
            container="mp4", video_codec="h264", audio_codec="aac",
            pixel_format="yuv420p", fps=30.0, width=1920, height=1080,
            has_audio=True, audio_channels=2, audio_sample_rate=44100,
            is_container_compliant=True, is_video_codec_compliant=True,
            is_audio_codec_compliant=True, is_pixel_format_compliant=True,
            is_fps_compliant=True, is_audio_channels_compliant=True,
            is_audio_sample_rate_compliant=True,
            needs_video_transcode=False, needs_audio_transcode=False,
            is_fully_compliant=True,
        )

        pipeline = NormalizationPipeline(default_config)
        decision = pipeline._decide(profile, force=True)

        assert decision.should_normalize is True
        assert decision.video_action == "transcode"
        assert decision.audio_action == "transcode"

    def test_ffmpeg_execution_failure(self, tmp_path):
        from unittest.mock import patch
        from services.video_acquisition.normalizers.normalization_pipeline import (
            NormalizationPipeline,
        )
        from services.video_acquisition.normalizers.profile_detector import MediaProfile
        from services.video_acquisition.config import AcquisitionConfig
        from services.video_acquisition.exceptions.acquisition_errors import FFmpegError

        config = AcquisitionConfig()
        config.NORMALIZE_TARGET_FPS = 0
        config.FFMPEG_BINARY = "ffmpeg"
        config.FFPROBE_BINARY = "ffprobe"
        config.NORMALIZE_TIMEOUT_SECONDS = 30

        source = tmp_path / "source.mp4"
        source.write_bytes(b"video data")
        dest = tmp_path / "dest.mp4"

        profile = MediaProfile(
            container="mp4", video_codec="vp9", audio_codec="aac",
            pixel_format="yuv420p", fps=30.0, width=1920, height=1080,
            has_audio=True, audio_channels=2, audio_sample_rate=44100,
            is_container_compliant=True, is_video_codec_compliant=False,
            is_audio_codec_compliant=True, is_pixel_format_compliant=True,
            is_fps_compliant=True, is_audio_channels_compliant=True,
            is_audio_sample_rate_compliant=True,
            needs_video_transcode=True, needs_audio_transcode=False,
            is_fully_compliant=False,
        )

        with patch(
            "services.video_acquisition.normalizers.normalization_pipeline.detect_profile",
            return_value=profile,
        ), patch(
            "services.video_acquisition.normalizers.normalization_pipeline.subprocess.run",
            return_value=type("Result", (), {"returncode": 1, "stdout": "", "stderr": "error"})(),
        ):
            pipeline = NormalizationPipeline(config)
            with pytest.raises(FFmpegError, match="normalisation failed"):
                pipeline.run(source, dest)

    def test_profile_detection_timing_recorded(self, tmp_path):
        from unittest.mock import patch
        from services.video_acquisition.normalizers.normalization_pipeline import (
            NormalizationPipeline,
        )
        from services.video_acquisition.normalizers.profile_detector import MediaProfile
        from services.video_acquisition.config import AcquisitionConfig

        config = AcquisitionConfig()
        config.NORMALIZE_TARGET_FPS = 0

        source = tmp_path / "source.mp4"
        source.write_bytes(b"video data")
        dest = tmp_path / "dest.mp4"

        profile = MediaProfile(
            container="mp4", video_codec="h264", audio_codec="aac",
            pixel_format="yuv420p", fps=30.0, width=1920, height=1080,
            has_audio=True, audio_channels=2, audio_sample_rate=44100,
            is_container_compliant=True, is_video_codec_compliant=True,
            is_audio_codec_compliant=True, is_pixel_format_compliant=True,
            is_fps_compliant=True, is_audio_channels_compliant=True,
            is_audio_sample_rate_compliant=True,
            needs_video_transcode=False, needs_audio_transcode=False,
            is_fully_compliant=True,
        )

        with patch(
            "services.video_acquisition.normalizers.normalization_pipeline.detect_profile",
            return_value=profile,
        ):
            pipeline = NormalizationPipeline(config)
            result = pipeline.run(source, dest)

        assert result.timing.profile_detect_ms >= 0
        assert result.timing.total_ms >= 0


# ── Config Tests ─────────────────────────────────────────────────────────────────

class TestAcquisitionConfig:

    def test_new_normalize_settings_have_defaults(self):
        from services.video_acquisition.config import AcquisitionConfig

        config = AcquisitionConfig()
        assert config.NORMALIZE_PIXEL_FORMAT == "yuv420p"
        assert config.NORMALIZE_VIDEO_PRESET == "fast"
        assert config.NORMALIZE_VIDEO_CRF == 18
        assert config.ENCODER_STRATEGY == "software"
        assert config.NORMALIZE_TIMEOUT_SECONDS == 1800
        assert config.AUDIO_EXTRACT_TIMEOUT_SECONDS == 600
