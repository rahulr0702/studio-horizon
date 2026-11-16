"""Vertical renders must be centred on the source (real FFmpeg).

Regression: the post-scale crop offset was "(output - input) / 2", which is
negative; FFmpeg clamps it to 0, so every 9:16 clip showed the left edge of a
16:9 source. These tests render a synthetic frame with coloured thirds and a
white centre marker through the production command builder and read pixels.
"""

from __future__ import annotations

import shutil
import subprocess

import pytest

from services.video_rendering_engine.ffmpeg.command_builder import RenderCommandBuilder
from services.video_rendering_engine.ffmpeg.filter_graph import FilterGraph
from services.video_rendering_engine.profiles.registry import ProfileRegistry

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="FFmpeg not installed")

BANDS = ("drawbox=x=0:y=0:w=640:h=1080:c=0x2050ff:t=fill,"      # left third: blue
         "drawbox=x=640:y=0:w=640:h=1080:c=0xe03030:t=fill,"    # centre third: red
         "drawbox=x=1280:y=0:w=640:h=1080:c=0x20b050:t=fill,"   # right third: green
         "drawbox=x=860:y=340:w=200:h=400:c=white:t=fill")      # centred subject


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    path = tmp_path_factory.mktemp("crop") / "bands.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=1920x1080:r=30:d=2",
                    "-vf", BANDS, "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


def _pixels(video, row, tmp_path):
    frame = tmp_path / "frame.png"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "1", "-i", str(video), "-frames:v", "1", str(frame)],
                   check=True)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(frame), "-vf", f"crop=iw:1:0:{row},format=rgb24",
                          "-f", "rawvideo", "-"], check=True, capture_output=True).stdout
    return [tuple(raw[i:i + 3]) for i in range(0, len(raw), 3)]


def _dominant(rgb):
    if min(rgb) > 200:
        return "white"
    return max(zip(rgb, ("red", "green", "blue")))[1]


def test_vertical_profile_crops_the_centre_of_a_landscape_source(source, tmp_path):
    profile = ProfileRegistry().get("tiktok")
    out = tmp_path / "vertical.mp4"
    cmd = RenderCommandBuilder.for_clip(source_path=str(source), output_path=str(out),
                                        start_time=0.0, end_time=2.0, profile=profile).build()
    subprocess.run(cmd, check=True, capture_output=True)

    edge_row = _pixels(out, 200, tmp_path)
    assert {_dominant(edge_row[x]) for x in (10, 540, 1069)} == {"red"}  # centre third only

    subject_row = _pixels(out, 960, tmp_path)
    whites = [x for x, rgb in enumerate(subject_row) if _dominant(rgb) == "white"]
    assert whites, "the centred subject must be visible"
    assert abs((whites[0] + whites[-1]) / 2 - 540) <= 4  # subject centred in the output


def test_custom_crop_still_selects_the_requested_region(source, tmp_path):
    """A manual crop of the right third must show the right third."""
    profile = ProfileRegistry().get("tiktok")
    out = tmp_path / "right.mp4"
    cmd = RenderCommandBuilder.for_clip(source_path=str(source), output_path=str(out), start_time=0.0,
                                        end_time=2.0, profile=profile,
                                        crop_params={"x": 1312, "y": 0, "width": 608, "height": 1080}).build()
    subprocess.run(cmd, check=True, capture_output=True)
    assert {_dominant(p) for p in _pixels(out, 200, tmp_path)[20:1060]} == {"green"}


def test_filter_graph_pipeline_uses_centred_offsets():
    graph = FilterGraph.vertical_clip_pipeline(target_width=1080, target_height=1920)
    text = graph.build() if hasattr(graph, "build") else str(graph)
    assert "(iw-ow)/2" in text and "(ih-oh)/2" in text
    assert "(1080-iw)" not in text


def test_face_crop_is_in_source_pixels_like_every_other_crop():
    # Found in cycle 4 with MediaPipe on a real 1920x1080 talking-head vlog:
    # the face sits at x~0.70 and the dormant face crop returned a 1080x1920
    # box in scaled-output space, which the renderer would apply to the
    # 1920x1080 source (crops are applied before scaling).
    from services.video_rendering_engine.crop.face_detector import FaceDetector

    crop = FaceDetector._compute_crop([(0.70, 0.4), (0.68, 0.4), (0.71, 0.5)], 1920, 1080, 1080, 1920)
    assert (crop["width"], crop["height"]) == (608, 1080)          # 9:16 of the source height
    assert crop["x"] + crop["width"] <= 1920 and crop["y"] == 0
    assert crop["x"] < 0.70 * 1920 < crop["x"] + crop["width"]       # the face is inside the crop
    assert abs((crop["x"] + crop["width"] / 2) - 0.70 * 1920) < 2    # and centred on it
