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
                 "r_frame_rate": "30/1"},
                {"codec_type": "audio", "codec_name": "aac", "channels": 2,
                 "sample_rate": "44100"},
            ],
            "format": {"format_name": "mp4", "duration": "60.0"},
        }

        with patch(
            "services.video_acquisition.normalizers.media_normalizer.probe_media",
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
                 "r_frame_rate": "30/1"},
                {"codec_type": "audio", "codec_name": "aac", "channels": 2,
                 "sample_rate": "44100"},
            ],
            "format": {"format_name": "matroska", "duration": "60.0"},
        }

        with patch(
            "services.video_acquisition.normalizers.media_normalizer.probe_media",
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
