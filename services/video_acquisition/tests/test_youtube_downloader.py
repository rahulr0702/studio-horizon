"""Regression tests for YouTube acquisition failure handling.

These tests never contact YouTube. A fake yt-dlp module is injected so we can
exercise 403s, unavailable sources, transient retries, missing runtime
support, and incomplete downloads deterministically.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from services.video_acquisition.config import default_config
from services.video_acquisition.downloader import youtube_downloader as downloader
from services.video_acquisition.validators.media_validator import validate_media_file


class FakeDownloadError(Exception):
    """Stand-in for yt_dlp.utils.DownloadError."""


class _BaseFakeYDL:
    calls = 0

    def __init__(self, opts):
        self.opts = opts
        type(self).calls += 1

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def _write(self, extension: str = "mp4", payload: bytes = b"fake-mp4") -> Path:
        path = Path(self.opts["outtmpl"].replace("%(ext)s", extension))
        path.write_bytes(payload)
        return path

    def extract_info(self, url: str, download: bool = True):
        raise NotImplementedError


def _install_fake_ytdlp(monkeypatch, ydl_class):
    fake_module = types.SimpleNamespace(
        YoutubeDL=ydl_class,
        utils=types.SimpleNamespace(DownloadError=FakeDownloadError),
    )
    monkeypatch.setitem(sys.modules, "yt_dlp", fake_module)


@pytest.fixture
def runtime_ready(monkeypatch):
    monkeypatch.setattr(downloader, "_runtime_failure", lambda config: None)
    monkeypatch.setattr(
        downloader, "_available_js_runtimes", lambda config: {"node": {}}
    )
    monkeypatch.setattr(downloader.time, "sleep", lambda seconds: None)


def test_http_403_is_permanent_and_not_retried(tmp_path, monkeypatch, runtime_ready):
    class ForbiddenYDL(_BaseFakeYDL):
        calls = 0

        def extract_info(self, url, download=True):
            raise FakeDownloadError(
                "ERROR: unable to download video data: HTTP Error 403: Forbidden"
            )

    _install_fake_ytdlp(monkeypatch, ForbiddenYDL)

    result = downloader.download_youtube_video(
        "https://www.youtube.com/watch?v=E8gmARGvPlI",
        tmp_path,
        config=default_config,
    )

    assert result.success is False
    assert result.error_code == "access_denied"
    assert result.retryable is False
    assert result.attempt_count == 1
    assert ForbiddenYDL.calls == 1
    assert "bypass access controls" in result.error


def test_unavailable_video_is_not_retried(tmp_path, monkeypatch, runtime_ready):
    class UnavailableYDL(_BaseFakeYDL):
        calls = 0

        def extract_info(self, url, download=True):
            raise FakeDownloadError("ERROR: [youtube] abc: Video unavailable")

    _install_fake_ytdlp(monkeypatch, UnavailableYDL)

    result = downloader.download_youtube_video(
        "https://www.youtube.com/watch?v=abc",
        tmp_path,
        config=default_config,
    )

    assert result.success is False
    assert result.error_code == "video_unavailable"
    assert result.retryable is False
    assert result.attempt_count == 1
    assert UnavailableYDL.calls == 1


def test_transient_network_failure_retries_then_succeeds(
    tmp_path, monkeypatch, runtime_ready
):
    class FlakyYDL(_BaseFakeYDL):
        extract_calls = 0

        def extract_info(self, url, download=True):
            type(self).extract_calls += 1
            if type(self).extract_calls == 1:
                raise FakeDownloadError("Read timed out while connecting")
            self._write()
            return {"title": "Recovered fixture", "duration": 12.5}

    _install_fake_ytdlp(monkeypatch, FlakyYDL)

    result = downloader.download_youtube_video(
        "https://www.youtube.com/watch?v=retry_me",
        tmp_path,
        config=default_config,
    )

    assert result.success is True
    assert result.video_path is not None
    assert result.video_path.is_file()
    assert result.attempt_count == 2
    assert FlakyYDL.extract_calls == 2


def test_rate_limit_does_not_hammer_the_source(
    tmp_path, monkeypatch, runtime_ready
):
    class RateLimitedYDL(_BaseFakeYDL):
        calls = 0

        def extract_info(self, url, download=True):
            raise FakeDownloadError("HTTP Error 429: Too Many Requests")

    _install_fake_ytdlp(monkeypatch, RateLimitedYDL)

    result = downloader.download_youtube_video(
        "https://www.youtube.com/watch?v=rate_limited",
        tmp_path,
        config=default_config,
    )

    assert result.success is False
    assert result.error_code == "rate_limited"
    assert result.retryable is False
    assert result.attempt_count == 1
    assert RateLimitedYDL.calls == 1


def test_partial_download_is_never_reported_as_media(
    tmp_path, monkeypatch, runtime_ready
):
    class PartialYDL(_BaseFakeYDL):
        calls = 0

        def extract_info(self, url, download=True):
            type(self).calls += 1
            self._write(extension="mp4.part")
            return {"title": "Partial fixture", "duration": 9.0}

    _install_fake_ytdlp(monkeypatch, PartialYDL)

    result = downloader.download_youtube_video(
        "https://www.youtube.com/watch?v=partial",
        tmp_path,
        config=default_config,
    )

    assert result.success is False
    assert result.error_code == "incomplete_download"
    assert result.video_path is None
    assert not list(tmp_path.glob("*.mp4"))
    assert not list(tmp_path.glob("**/*.part"))


def test_missing_javascript_runtime_fails_before_network(
    tmp_path, monkeypatch
):
    import importlib.util

    original_find_spec = importlib.util.find_spec

    def fake_find_spec(name):
        if name == "yt_dlp_ejs":
            return None
        return original_find_spec(name)

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
    monkeypatch.setattr(downloader.shutil, "which", lambda name: None)

    class NeverCalledYDL(_BaseFakeYDL):
        def extract_info(self, url, download=True):
            raise AssertionError("network should not be touched")

    _install_fake_ytdlp(monkeypatch, NeverCalledYDL)

    result = downloader.download_youtube_video(
        "https://www.youtube.com/watch?v=no_runtime",
        tmp_path,
        config=default_config,
    )

    assert result.success is False
    assert result.error_code == "js_challenge_unavailable"
    assert result.retryable is False
    assert NeverCalledYDL.calls == 0


def test_signed_media_urls_are_redacted_from_errors():
    redacted = downloader._sanitize_error(
        "failed https://rr4.googlevideo.com/videoplayback?expire=1&sig=secret "
        "cookie=private-value"
    )

    assert "sig=secret" not in redacted
    assert "cookie=private-value" not in redacted
    assert "googlevideo.com" in redacted


def test_media_without_audio_is_valid_when_audio_is_not_required(monkeypatch):
    import json
    import subprocess

    class Result:
        returncode = 0
        stdout = json.dumps(
            {
                "streams": [
                    {
                        "codec_type": "video",
                        "codec_name": "h264",
                        "width": 1280,
                        "height": 720,
                    }
                ],
                "format": {"format_name": "mov,mp4,m4a,3gp,3g2,mj2"},
            }
        )
        stderr = ""

    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: Result())
    source = Path(__file__).with_name("fake-video.mp4")
    source.write_bytes(b"not-empty")

    try:
        validation = validate_media_file(source, "ffprobe")
    finally:
        source.unlink(missing_ok=True)

    assert validation.is_valid is True
    assert validation.has_audio is False


def test_default_format_prefers_h264_over_av1_in_mp4():
    # Real YouTube jobs (cycle 5): "bestvideo[ext=mp4]" picked AV1 (also mp4);
    # normalising AV1 timed out after 30 minutes on 7-9 minute videos.
    from yt_dlp import YoutubeDL

    from services.video_acquisition.config import AcquisitionConfig

    formats = [
        {"format_id": "137", "ext": "mp4", "vcodec": "avc1.640028", "acodec": "none", "height": 1080, "width": 1920,
         "fps": 30, "tbr": 1600, "vbr": 1600, "protocol": "https", "url": "x", "quality": 9},
        {"format_id": "399", "ext": "mp4", "vcodec": "av01.0.08M.08", "acodec": "none", "height": 1080, "width": 1920,
         "fps": 30, "tbr": 1600, "vbr": 1600, "protocol": "https", "url": "x", "quality": 9},
        {"format_id": "140", "ext": "m4a", "vcodec": "none", "acodec": "mp4a.40.2", "tbr": 128, "abr": 128,
         "protocol": "https", "url": "x", "quality": 3},
    ]
    ydl = YoutubeDL({"quiet": True})
    info = {"formats": formats, "id": "t", "title": "t", "extractor": "youtube"}
    ydl.sort_formats(info)
    chosen = list(ydl.build_format_selector(AcquisitionConfig().YTDLP_FORMAT)(
        {"formats": info["formats"], "has_merged_format": False, "incomplete_formats": False}))
    assert chosen[0]["format_id"] == "137+140"


def test_a_transient_dns_failure_is_retried():
    # Two real YouTube jobs (cycle 5) failed on attempt 1 of 3 with this message.
    from services.video_acquisition.downloader.youtube_downloader import _classify_ytdlp_error

    info = _classify_ytdlp_error("ERROR: \r[download] Got error: [Errno -5] No address associated with hostname")
    assert info.retryable and info.code == "network_error"
