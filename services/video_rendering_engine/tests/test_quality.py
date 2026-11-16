"""Export quality gate on real (tiny) MP4s made with FFmpeg."""

import json
import shutil
import subprocess
from types import SimpleNamespace as W

import pytest

from services.video_rendering_engine.quality import failure_message, inspect_render, read_report, sidecar_path

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


def _mp4(path, seconds=3.0, audio_seconds=None, size="108x192"):
    audio_seconds = seconds if audio_seconds is None else audio_seconds
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=s={size}:r=15:d={seconds}",
                    "-f", "lavfi", "-i", f"sine=d={audio_seconds}", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", str(path)], check=True)
    return str(path)


def test_good_export_passes_and_writes_a_sidecar(tmp_path):
    out = _mp4(tmp_path / "ok.mp4")
    report = inspect_render(out, width=108, height=192, clip_start=10.0, clip_end=13.0,
                            words=[W(word="hello", start=10.1, end=10.5)], captions_expected=True, layout="fit_blur")
    assert report["passed"], report
    assert report["layout"] == "fit_blur"  # the editor previews the framing the export used
    assert read_report(out) == json.loads(sidecar_path(out).read_text())


def test_desync_wrong_size_and_length_are_rejected_with_reasons(tmp_path):
    out = _mp4(tmp_path / "bad.mp4", seconds=3.0, audio_seconds=1.0, size="100x100")
    report = inspect_render(out, width=108, height=192, clip_start=0.0, clip_end=5.0)
    assert not report["passed"]
    message = failure_message(report)
    assert "expected 108x192" in message and "should be 5.00s" in message and "re-render to resync" in message


def test_word_cut_and_unsafe_captions_are_warnings_not_rejections(tmp_path):
    out = _mp4(tmp_path / "warn.mp4")
    report = inspect_render(out, width=108, height=192, clip_start=10.0, clip_end=13.0,
                            words=[W(word="interrupted", start=12.8, end=13.4)],
                            caption_lines_y=[0.9], safe_bottom=0.78)
    assert report["passed"]
    failed = {c["name"] for c in report["checks"] if not c["ok"]}
    assert failed == {"natural boundaries", "caption safe zone"}
