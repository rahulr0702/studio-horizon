"""Choose between filling the frame (crop) and fitting it (blurred background).

A vertical crop of a landscape source keeps a central strip (32% of a 16:9
frame). When most of the picture's detail lies outside that strip, as with
slides and screen recordings, cropping destroys the content; the clip is
then fitted whole over a blurred copy of itself instead.
"""

from __future__ import annotations

import subprocess
from typing import Any

import numpy as np

FILL = "fill"
FIT_BLUR = "fit_blur"
LAYOUTS = ("auto", FILL, FIT_BLUR)

_SAMPLE_WIDTH = 320
_SAMPLES = 5
# shortcut: calibrated on 4 real videos (slides 0.78-0.80, talking head and
# music videos 0.57-0.67, crowd wide shot 0.74). Recalibrate on the
# benchmark set; the creator can always override per clip.
OUTSIDE_DETAIL_THRESHOLD = 0.75
# Share of sampled frames that must lose content before the whole clip is fitted.
MIN_LOSING_SHARE = 0.3


def outside_detail_share(gray: np.ndarray, target_w: int, target_h: int) -> float:
    """Share of edge energy outside the strip an aspect-fill crop keeps."""
    h, w = gray.shape
    keep = min(w, h * target_w / target_h)
    lo, hi = int((w - keep) / 2), int((w + keep) / 2)
    grad = np.abs(np.diff(gray, axis=1))[:-1, :] + np.abs(np.diff(gray, axis=0))[:, :-1]
    total = float(grad.sum())
    if total <= 0.0:
        return 0.0
    return float((grad[:, :lo].sum() + grad[:, hi:].sum()) / total)


def _sample_gray(source: str, start: float, end: float, ffmpeg_bin: str) -> list[np.ndarray]:
    frames = []
    for k in range(_SAMPLES):
        t = start + (end - start) * (k + 0.5) / _SAMPLES
        raw = subprocess.run(
            [ffmpeg_bin, "-v", "error", "-ss", f"{t:.3f}", "-i", source, "-frames:v", "1",
             "-vf", f"scale={_SAMPLE_WIDTH}:-2,format=gray", "-f", "rawvideo", "-"],
            capture_output=True, timeout=30,
        ).stdout
        if raw and len(raw) % _SAMPLE_WIDTH == 0:
            frames.append(np.frombuffer(raw, np.uint8).reshape(-1, _SAMPLE_WIDTH).astype(np.float32))
    return frames


def choose_layout(
    source: str,
    start: float,
    end: float,
    target_w: int,
    target_h: int,
    ffmpeg_bin: str = "ffmpeg",
) -> tuple[str, dict[str, Any]]:
    """Return (layout, evidence). Falls back to FILL when it cannot measure."""
    try:
        frames = _sample_gray(source, start, end, ffmpeg_bin)
    except (OSError, subprocess.SubprocessError) as exc:
        return FILL, {"method": "outside_detail", "error": str(exc)}
    if not frames:
        return FILL, {"method": "outside_detail", "error": "no frames decoded"}
    h, w = frames[0].shape
    if w / h <= target_w / target_h + 1e-3:
        return FILL, {"method": "outside_detail", "reason": "source is not wider than the target"}
    shares = [outside_detail_share(f, target_w, target_h) for f in frames]
    share = float(np.median(shares))
    # A clip that cuts between a talking head and a slide or whiteboard loses the
    # slide in a crop even when most frames are the face (real lecture, cycle 5):
    # fit when a substantial share of frames would lose their content.
    losing = sum(1 for s in shares if s > OUTSIDE_DETAIL_THRESHOLD) / len(shares)
    layout = FIT_BLUR if losing >= MIN_LOSING_SHARE else FILL
    return layout, {
        "method": "outside_detail",
        "outside_detail_share": round(share, 3),
        "frames_losing_content": round(losing, 2),
        "threshold": OUTSIDE_DETAIL_THRESHOLD,
        "frames": len(frames),
    }
