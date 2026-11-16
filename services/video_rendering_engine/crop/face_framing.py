"""Face-aware vertical framing: decide between centre crop, face crop and blurred fit.

Cycle-4 evidence: on a real talking-head vlog the speaker sat on the right
third, and the centre 9:16 crop cut the face in 50 of 51 sampled frames.

Only used where the layout picker chose "fill" (a crop that keeps the content).
Never mandatory, and it only acts when the evidence is clear:

* faces in under half the sampled frames  -> no opinion (keep the centre crop)
* the centre crop already holds the face  -> centre crop
* several people too far apart for one 9:16 window, or a subject that moves /
  changes between shots more than one static crop can follow -> blurred fit
* otherwise one static crop centred on the median face position

Static per clip (no continuous tracking yet). Coordinates are SOURCE pixels,
like every other crop (the renderer crops before scaling).
"""

from __future__ import annotations

import logging
import statistics
import subprocess
from typing import Optional, Sequence

import numpy as np

from services.video_rendering_engine.face_detector_helper import (
    MEDIAPIPE_AVAILABLE,
    create_face_detector,
    detect_faces,
)

_log = logging.getLogger(__name__)

MIN_FACE_FRAMES = 0.5   # faces in at least half the frames, or no opinion
MIN_INSIDE = 0.85       # the chosen window must hold the face in this share of face frames
MIN_SCORE = 0.5
# shortcut: inset test calibrated on one lecture (inset y 0.78) vs 3 filmed
# speakers (y 0.35-0.45); recalibrate on more screen recordings with webcams.
INSET_MIN_Y = 0.65      # face centre below this share of the height...
INSET_MAX_H = 0.3       # ...and smaller than this share of it = presenter inset
SAMPLE_FPS = 2.0
MAX_FRAMES = 90
ANALYSIS_WIDTH = 640    # frames are scaled down for detection (speed); boxes are fractions anyway


def decide(frames: Sequence[Sequence[tuple]], src_w: int, src_h: int, target_w: int, target_h: int) -> dict:
    """Decision from per-frame faces.

    frames: one entry per sampled frame, each a list of faces
            ``(cx, cy, w, h, score)`` as fractions of the frame.
    Returns {"mode": None|"centre"|"face"|"fit_blur", "reason", "evidence", "crop"?}.
    """
    n = len(frames)
    crop_w = min(src_w, int(round(src_h * target_w / target_h)))
    crop_w -= crop_w % 2
    window = crop_w / src_w  # crop width as a fraction of the frame
    evidence = {"frames": n, "window": round(window, 3)}
    if n == 0 or window >= 0.999:
        return {"mode": None, "reason": "nothing to crop", "evidence": evidence}

    faces = [[f for f in fr if f[4] >= MIN_SCORE] for fr in frames]
    with_face = [fr for fr in faces if fr]
    rate = len(with_face) / n
    evidence["face_rate"] = round(rate, 2)
    if rate < MIN_FACE_FRAMES:
        return {"mode": None, "reason": f"faces in only {rate:.0%} of frames", "evidence": evidence}

    # Several people: the horizontal extent of all sizeable faces in a frame.
    def extent(fr):
        big = [f for f in fr if f[2] >= 0.5 * max(g[2] for g in fr)]
        return max(f[0] + f[2] / 2 for f in big) - min(f[0] - f[2] / 2 for f in big)

    multi = [fr for fr in with_face if len(fr) >= 2]
    wide = sum(1 for fr in multi if extent(fr) > window)
    evidence["multi_face_frames"] = len(multi)
    if wide >= 0.3 * len(with_face):
        return {"mode": "fit_blur", "reason": f"{wide} frames show people too far apart for one vertical crop",
                "evidence": evidence}

    main = [max(fr, key=lambda f: f[2] * f[3]) for fr in with_face]

    # A small face low in the frame is a presenter inset over slides or a screen
    # (real lecture, cycle 5: face centre at 78% of the height); filmed speakers
    # sit in the upper half. Cropping onto the inset throws the content away.
    low_y, face_h = statistics.median(f[1] for f in main), statistics.median(f[3] for f in main)
    if low_y > INSET_MIN_Y and face_h < INSET_MAX_H:
        evidence.update(face_y=round(low_y, 3), face_h=round(face_h, 3))
        return {"mode": "fit_blur", "reason": "the face is a small inset over other content; keep the whole picture",
                "evidence": evidence}

    def inside(lo, f):
        return lo <= f[0] - f[2] / 2 and f[0] + f[2] / 2 <= lo + window

    centre_lo = 0.5 - window / 2
    centre_share = sum(inside(centre_lo, f) for f in main) / len(main)
    evidence["centre_crop_holds_face"] = round(centre_share, 2)
    if centre_share >= MIN_INSIDE:
        return {"mode": "centre", "reason": "the centre crop already holds the face", "evidence": evidence}

    cx = statistics.median(f[0] for f in main)
    lo = min(max(cx - window / 2, 0.0), 1.0 - window)
    share = sum(inside(lo, f) for f in main) / len(main)
    evidence.update(face_x=round(cx, 3), face_crop_holds_face=round(share, 2),
                    face_x_spread=round(statistics.pstdev(f[0] for f in main), 3))
    if share < MIN_INSIDE:
        return {"mode": "fit_blur", "reason": f"the subject moves; one crop would hold the face in only {share:.0%} of frames",
                "evidence": evidence}
    x = int(round(lo * src_w))
    x -= x % 2
    return {"mode": "face", "reason": f"face kept in frame ({share:.0%} of frames; centre crop: {centre_share:.0%})",
            "evidence": evidence, "crop": {"x": x, "y": 0, "width": crop_w, "height": src_h - src_h % 2}}


def sample_faces(source_path: str, start: float, end: float, src_w: int, src_h: int,
                 ffmpeg_bin: str = "ffmpeg") -> list[list[tuple]]:
    """Faces per sampled frame over [start, end); [] when unavailable or on any error."""
    if not MEDIAPIPE_AVAILABLE or end <= start:
        return []
    duration = end - start
    fps = min(SAMPLE_FPS, MAX_FRAMES / max(duration, 0.1))
    w = ANALYSIS_WIDTH
    h = int(round(src_h * w / src_w / 2)) * 2
    try:
        raw = subprocess.run(
            [ffmpeg_bin, "-v", "error", "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", str(source_path),
             "-vf", f"fps={fps:.4f},scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            capture_output=True, timeout=120, check=True,
        ).stdout
        frames = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
        detector = create_face_detector(min_detection_confidence=MIN_SCORE)
    except Exception as exc:  # no frames or no detector: no opinion
        _log.warning("face sampling unavailable: %s", exc)
        return []
    try:
        out = [_faces(detector, frame, [0]) for frame in frames]
        # The bundled short-range model misses the small faces of a wide two-shot
        # (real podcast, cycle 5: 0 of 15 frames). Look again at three square
        # tiles, where those faces are about twice as large.
        if w > h and sum(1 for f in out if f) < MIN_FACE_FRAMES * len(out):
            out = [_faces(detector, frame, [0, (w - h) // 2, w - h]) for frame in frames]
    finally:
        detector.close()
    return out


def _faces(detector, frame: np.ndarray, xs: list[int]) -> list[tuple]:
    """Faces ``(cx, cy, w, h, score)`` as frame fractions, from square tiles
    starting at ``xs`` ([0] alone means the whole frame); overlap duplicates merged."""
    fh, fw = frame.shape[:2]
    faces: list[tuple] = []
    for x0 in xs:
        tile = frame if xs == [0] else frame[:, x0:x0 + fh]
        for d in detect_faces(detector, np.ascontiguousarray(tile)).detections or []:
            b = d.bounding_box
            f = ((x0 + b.origin_x + b.width / 2) / fw, (b.origin_y + b.height / 2) / fh,
                 b.width / fw, b.height / fh, d.categories[0].score if d.categories else 0.0)
            if not any(abs(f[0] - g[0]) < max(f[2], g[2]) / 2 and abs(f[1] - g[1]) < max(f[3], g[3]) / 2
                       for g in faces):
                faces.append(f)
    return faces


def face_framing(source_path: str, start: float, end: float, src_w: int, src_h: int,
                 target_w: int, target_h: int, ffmpeg_bin: str = "ffmpeg") -> Optional[dict]:
    """The decision for one clip, or None when faces cannot be analysed."""
    frames = sample_faces(source_path, start, end, src_w, src_h, ffmpeg_bin)
    if not frames:
        return None
    return decide(frames, src_w, src_h, target_w, target_h)
