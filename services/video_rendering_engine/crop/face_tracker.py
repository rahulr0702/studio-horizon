"""
Per-frame face tracking with smooth crop path generation.

Pipeline:
  1. Sample frames from source segment at configurable rate
  2. Detect all faces via MediaPipe on each frame
  3. Select primary face (largest) and optional secondary face
  4. Compute desired crop center for each frame
  5. Smooth path with 1€ filter (jitter removal)
  6. Reduce to keyframes where crop changes significantly
  7. Generate FFmpeg crop filter expression string

Graceful degradation: returns None (center crop) if mediapipe unavailable
or no faces detected.
"""

from __future__ import annotations

import logging
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from services.video_rendering_engine.face_detector_helper import (
    FACE_DETECTION_MODEL_PATH,
    create_face_detector,
    detect_faces,
)

HAS_MEDIAPIPE = Path(FACE_DETECTION_MODEL_PATH).exists()

_logger: Optional[logging.Logger] = None


def _get_logger() -> logging.Logger:
    global _logger
    if _logger is None:
        _logger = logging.getLogger("face_tracker")
    return _logger


@dataclass
class TrackedFace:
    """A single face detection result in source-pixel coordinates."""
    cx: float      # center x in source pixels
    cy: float      # center y in source pixels
    width: float   # face width in source pixels
    height: float  # face height in source pixels
    confidence: float


@dataclass
class TrackedFrame:
    """Detection results for one sampled frame."""
    timestamp: float          # seconds from clip start
    faces: list[TrackedFace]


@dataclass
class CropKeyframe:
    """A crop path keyframe in scaled-output coordinates."""
    time: float        # seconds from clip start
    x: int             # crop x (top-left corner in scaled space)
    y: int             # crop y
    w: int             # crop width (always = target width)
    h: int             # crop height (always = target height)


class FaceTracker:
    """
    Per-frame face tracker that generates a smooth, jitter-free
    crop path for the entire clip duration.

    Thread‑safe: each call spawns its own ffmpeg subprocess.
    """

    def __init__(
        self,
        sample_rate_hz: float = 2.0,
        min_detection_confidence: float = 0.5,
        smoothing_cutoff: float = 4.0,
        smoothing_beta: float = 0.7,
        keyframe_min_delta_px: float = 10.0,
        multi_face_padding: float = 0.15,
    ) -> None:
        self.sample_rate_hz = sample_rate_hz
        self.min_detection_confidence = min_detection_confidence
        self.smoothing_cutoff = smoothing_cutoff          # 1€ filter cutoff freq
        self.smoothing_beta = smoothing_beta              # 1€ filter beta (velocity)
        self.keyframe_min_delta_px = keyframe_min_delta_px
        self.multi_face_padding = multi_face_padding      # extra margin when framing multiple faces

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def track_path(
        self,
        source_path: str | Path,
        start_time: float,
        end_time: float,
        target_width: int = 1080,
        target_height: int = 1920,
        speaker_timeline: Optional[list[tuple[float, str]]] = None,
    ) -> Optional[tuple[str, str]]:
        """
        Track faces through the clip and return FFmpeg crop expressions
        ``(expr_x, expr_y)`` for use in ``crop=W:H:expr_x:expr_y``.

        When ``speaker_timeline`` is provided, the active speaker's face
        takes priority in multi-face framing decisions (podcast/interview mode).

        Args:
            source_path: Path to source video.
            start_time: Clip start in source seconds.
            end_time: Clip end in source seconds.
            target_width: Output crop width.
            target_height: Output crop height.
            speaker_timeline: List of ``(timestamp, speaker_id)`` pairs
                indicating who is speaking when.

        Returns ``None`` if tracking is unavailable or no faces found
        (caller should fall back to center crop).
        """
        if not HAS_MEDIAPIPE:
            return None

        duration = end_time - start_time
        if duration <= 0:
            return None

        src_w, src_h = self._get_source_dimensions(source_path)
        if not src_w or not src_h:
            return None

        raw_frames = self._sample_frames(source_path, start_time, duration, src_w, src_h)
        if not raw_frames:
            return None

        tracked = self._detect_all_faces(raw_frames, start_time)
        if not tracked:
            return None

        # Compute desired crop center for each frame (speaker-aware)
        centers = self._compute_crop_centers(tracked, src_w, src_h, speaker_timeline)

        # Smooth with 1€ filter
        smoothed = self._smooth_path(centers)

        # Map to scaled-output coordinate space
        crop_timeline = self._to_crop_keyframes(
            smoothed, src_w, src_h, target_width, target_height, start_time,
        )

        if not crop_timeline:
            return None

        # Reduce to keyframes
        keyframes = self._reduce_keyframes(crop_timeline)

        # Generate FFmpeg expressions
        return self._build_ffmpeg_expressions(keyframes, start_time)

    # ------------------------------------------------------------------
    # Source probe
    # ------------------------------------------------------------------

    @staticmethod
    def _get_source_dimensions(
        source_path: str | Path,
    ) -> tuple[Optional[int], Optional[int]]:
        try:
            cmd = [
                "ffprobe", "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=width,height",
                "-of", "csv=p=0",
                str(source_path),
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            if result.returncode == 0:
                parts = result.stdout.strip().split(",")
                if len(parts) == 2:
                    return int(parts[0]), int(parts[1])
        except Exception as exc:
            _get_logger().debug("ffprobe failed", extra={"source": str(source_path), "error": str(exc)})
        return None, None

    # ------------------------------------------------------------------
    # Frame sampling
    # ------------------------------------------------------------------

    def _sample_frames(
        self,
        source_path: str | Path,
        start_time: float,
        duration: float,
        width: int,
        height: int,
    ) -> list[np.ndarray]:
        cmd = [
            "ffmpeg",
            "-ss", str(start_time),
            "-i", str(source_path),
            "-t", str(duration),
            "-vf", f"fps={self.sample_rate_hz}",
            "-f", "rawvideo",
            "-pix_fmt", "rgb24",
            "-vcodec", "rawvideo",
            "-an", "-sn",
            "-",
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=120)
        except Exception as exc:
            _get_logger().debug("frame sampling failed", extra={"error": str(exc)})
            return []

        frame_bytes = width * height * 3
        raw = proc.stdout
        frames: list[np.ndarray] = []
        for offset in range(0, len(raw), frame_bytes):
            chunk = raw[offset:offset + frame_bytes]
            if len(chunk) < frame_bytes:
                break
            frame = np.frombuffer(chunk, dtype=np.uint8).reshape((height, width, 3))
            frames.append(frame)
        return frames

    # ------------------------------------------------------------------
    # Face detection
    # ------------------------------------------------------------------

    def _detect_all_faces(
        self, frames: list[np.ndarray], clip_start: float,
    ) -> list[TrackedFrame]:
        if not HAS_MEDIAPIPE:
            return []
        try:
            detector = create_face_detector(
                min_detection_confidence=self.min_detection_confidence,
            )
        except Exception:
            return []

        results: list[TrackedFrame] = []
        try:
            for idx, frame in enumerate(frames):
                timestamp = clip_start + idx / self.sample_rate_hz
                try:
                    mp_result = detect_faces(detector, frame)
                except Exception:
                    continue
                faces: list[TrackedFace] = []
                if mp_result.detections:
                    h, w, _ = frame.shape
                    for d in mp_result.detections:
                        bbox = d.bounding_box
                        # bbox is absolute pixel; convert to normalized [0,1]
                        n_xmin = bbox.origin_x / w
                        n_ymin = bbox.origin_y / h
                        n_w = bbox.width / w
                        n_h = bbox.height / h
                        confidence = d.categories[0].score if d.categories else 0.0
                        faces.append(TrackedFace(
                            cx=(n_xmin + n_w / 2) * w,
                            cy=(n_ymin + n_h / 2) * h,
                            width=n_w * w,
                            height=n_h * h,
                            confidence=confidence,
                        ))
                results.append(TrackedFrame(timestamp=timestamp, faces=faces))
        finally:
            try:
                detector.close()
            except Exception:
                pass

        return results

    # ------------------------------------------------------------------
    # Crop-center computation (multi-face aware)
    # ------------------------------------------------------------------

    @staticmethod
    def _get_active_speaker(
        timestamp: float,
        speaker_timeline: Optional[list[tuple[float, str]]],
    ) -> Optional[str]:
        """Get the active speaker at a given timestamp."""
        if not speaker_timeline:
            return None
        active: Optional[str] = None
        for t, sid in speaker_timeline:
            if t <= timestamp:
                active = sid
            else:
                break
        return active

    @staticmethod
    def _find_face_by_speaker(
        faces: list[TrackedFace],
        speaker_id: Optional[str],
        tracked_frames: list[TrackedFrame],
        current_frame_idx: int,
    ) -> Optional[TrackedFace]:
        """
        Find a face whose position is consistent with the active speaker.

        Uses temporal consistency: looks at the current frame and
        previous frame to find a face that moves smoothly (indicating
        it's the same person).
        """
        if not speaker_id or len(faces) <= 1:
            return None
        if current_frame_idx == 0:
            return max(faces, key=lambda f: f.width * f.height)
        prev_faces = tracked_frames[current_frame_idx - 1].faces
        if not prev_faces:
            return None
        # Find the face closest to the largest previous face
        prev_best = max(prev_faces, key=lambda f: f.width * f.height)
        return min(faces, key=lambda f: abs(f.cx - prev_best.cx) + abs(f.cy - prev_best.cy))

    @staticmethod
    def _compute_crop_centers(
        tracked: list[TrackedFrame],
        src_w: int,
        src_h: int,
        speaker_timeline: Optional[list[tuple[float, str]]] = None,
    ) -> list[tuple[float, float, float, float]]:
        """
        For each tracked frame, compute the desired crop region
        ``(cx, cy, crop_w, crop_h)`` in source pixel space.

        Multi-face: if two faces are similarly large, frame to include both.
        If speaker data is available, the active speaker's face takes priority.
        Single face: center on the face.
        No face: use last known position with drift toward frame center.
        """
        results: list[tuple[float, float, float, float]] = []
        last_cx: Optional[float] = None
        last_cy: Optional[float] = None
        last_w: Optional[float] = None

        frame_center_x = src_w / 2.0
        frame_center_y = src_h / 2.0

        for idx, tf in enumerate(tracked):
            active_speaker = FaceTracker._get_active_speaker(tf.timestamp, speaker_timeline)

            if not tf.faces:
                if last_cx is not None:
                    decay = 0.85
                    cx = last_cx * decay + frame_center_x * (1 - decay)
                    cy = last_cy * decay + frame_center_y * (1 - decay)
                    w = last_w if last_w else src_w
                else:
                    cx, cy, w = frame_center_x, frame_center_y, src_w
            elif len(tf.faces) == 1:
                f = tf.faces[0]
                cx, cy, w = f.cx, f.cy, f.width * 3.0
            else:
                # Find the active speaker's face if available
                speaker_face = FaceTracker._find_face_by_speaker(
                    tf.faces, active_speaker, tracked, idx,
                )

                sorted_faces = sorted(tf.faces, key=lambda f: f.width * f.height, reverse=True)
                primary = sorted_faces[0]

                # If speaker's face is identified, prioritize it
                if speaker_face and len(tf.faces) >= 2:
                    # Check if the second face is worth including
                    other_faces = [f for f in sorted_faces if f is not speaker_face]
                    if other_faces:
                        secondary = other_faces[0]
                        if secondary.width * secondary.height >= 0.4 * primary.width * primary.height:
                            min_cx = min(speaker_face.cx, secondary.cx)
                            max_cx = max(speaker_face.cx, secondary.cx)
                            min_cy = min(speaker_face.cy, secondary.cy)
                            max_cy = max(speaker_face.cy, secondary.cy)
                            cx = (min_cx + max_cx) / 2.0
                            cy = (min_cy + max_cy) / 2.0
                            w = max(max_cx - min_cx, speaker_face.width * 2.0) * 1.3
                        else:
                            cx, cy, w = speaker_face.cx, speaker_face.cy, speaker_face.width * 3.0
                    else:
                        cx, cy, w = speaker_face.cx, speaker_face.cy, speaker_face.width * 3.0
                else:
                    secondary = sorted_faces[1] if len(sorted_faces) > 1 else None
                    if secondary and secondary.width * secondary.height >= 0.4 * primary.width * primary.height:
                        min_cx = min(f.cx for f in sorted_faces[:2])
                        max_cx = max(f.cx for f in sorted_faces[:2])
                        min_cy = min(f.cy for f in sorted_faces[:2])
                        max_cy = max(f.cy for f in sorted_faces[:2])
                        cx = (min_cx + max_cx) / 2.0
                        cy = (min_cy + max_cy) / 2.0
                        w = max(max_cx - min_cx, primary.width * 2.0) * 1.3
                    else:
                        cx, cy, w = primary.cx, primary.cy, primary.width * 3.0

            results.append((cx, cy, w, frame_center_y if w > src_w * 0.8 else cy))
            last_cx, last_cy, last_w = cx, cy, w

        return results

    # ------------------------------------------------------------------
    # 1€ filter smoothing
    # ------------------------------------------------------------------

    @staticmethod
    def _smooth_path(
        raw: list[tuple[float, float, float, float]],
        cutoff: float = 4.0,
        beta: float = 0.7,
        dcoef: float = 0.1,
    ) -> list[tuple[float, float]]:
        """
        1€ filter (low-pass with velocity-adjustable cutoff) on
        the (cx, cy) signal. Returns ``[(cx, cy), ...]``.
        """
        if len(raw) <= 2:
            return [(c[0], c[1]) for c in raw]

        cx_hat = float(raw[0][0])
        cy_hat = float(raw[0][1])
        dx: float = 0.0
        dy: float = 0.0

        smoothed: list[tuple[float, float]] = [(cx_hat, cy_hat)]

        for i in range(1, len(raw)):
            cx, cy = float(raw[i][0]), float(raw[i][1])
            prev_cx, prev_cy = float(raw[i-1][0]), float(raw[i-1][1])

            # Velocity estimation
            dx = dx * (1 - dcoef) + (cx - prev_cx) * dcoef
            dy = dy * (1 - dcoef) + (cy - prev_cy) * dcoef

            # Adaptive cutoff: higher velocity → higher cutoff (less smoothing)
            vel = math.sqrt(dx * dx + dy * dy)
            adaptive_cutoff = cutoff + beta * vel

            # Low-pass: alpha = 1 / (1 + dt * cutoff)
            dt = 1.0  # fixed sample interval
            alpha = 1.0 / (1.0 + dt * adaptive_cutoff)
            alpha = max(0.0, min(1.0, alpha))

            cx_hat = cx_hat + alpha * (cx - cx_hat)
            cy_hat = cy_hat + alpha * (cy - cy_hat)

            smoothed.append((cx_hat, cy_hat))

        return smoothed

    # ------------------------------------------------------------------
    # Coordinate mapping
    # ------------------------------------------------------------------

    @staticmethod
    def _to_crop_keyframes(
        smoothed_centers: list[tuple[float, float]],
        src_w: int,
        src_h: int,
        target_w: int,
        target_h: int,
        clip_start_time: float = 0.0,
    ) -> list[CropKeyframe]:
        """
        Map smoothed face centers to crop rectangles in
        scaled-output coordinate space.
        """
        if not smoothed_centers:
            return []

        scale = max(target_w / src_w, target_h / src_h)
        scaled_w = int(src_w * scale)
        scaled_h = int(src_h * scale)

        keyframes: list[CropKeyframe] = []
        for idx, (cx, cy) in enumerate(smoothed_centers):
            # Time in source video absolute seconds
            sample_interval = 1.0 / max(len(smoothed_centers) - 1, 1)
            abs_time = clip_start_time + idx * 0.5  # 0.5s = 1/2fps sampling interval

            face_x_s = cx * scale
            face_y_s = cy * scale

            crop_x = int(max(0, min(face_x_s - target_w / 2, scaled_w - target_w)))
            crop_y = int(max(0, min(face_y_s - target_h / 2, scaled_h - target_h)))

            keyframes.append(CropKeyframe(
                time=abs_time, x=crop_x, y=crop_y, w=target_w, h=target_h,
            ))

        return keyframes

    # ------------------------------------------------------------------
    # Keyframe reduction (Douglas-Peucker-like)
    # ------------------------------------------------------------------

    def _reduce_keyframes(
        self, keyframes: list[CropKeyframe],
    ) -> list[CropKeyframe]:
        """
        Remove keyframes where the crop position changes by less than
        ``keyframe_min_delta_px`` from the previous kept keyframe.

        This significantly reduces the FFmpeg expression length
        while preserving tracking fidelity.
        """
        if not keyframes:
            return []

        reduced = [keyframes[0]]
        for kf in keyframes[1:]:
            prev = reduced[-1]
            dx = abs(kf.x - prev.x)
            dy = abs(kf.y - prev.y)
            if dx > self.keyframe_min_delta_px or dy > self.keyframe_min_delta_px:
                reduced.append(kf)

        if len(reduced) == 1 and len(keyframes) > 1:
            reduced.append(keyframes[-1])

        return reduced

    # ------------------------------------------------------------------
    # FFmpeg expression generation
    # ------------------------------------------------------------------

    @staticmethod
    def _build_ffmpeg_expressions(
        keyframes: list[CropKeyframe],
        clip_start_time: float = 0.0,
    ) -> tuple[str, str]:
        """
        Build FFmpeg filter expressions for ``crop=W:H:expr_x:expr_y``
        using piecewise-linear ``if(gte(t, T), VALUE, ...)`` terms.

        ``t`` is FFmpeg's time variable in seconds. Each keyframe at
        ``time=T`` applies its value for all ``t >= T``. Since the
        expression is built from *newest to oldest*, the first matching
        condition wins — this effectively creates a step function that
        changes at each keyframe timestamp.
        """
        if not keyframes:
            return ("(iw-1080)/2", "(ih-1920)/2")

        if len(keyframes) == 1:
            kf = keyframes[0]
            return (str(kf.x), str(kf.y))

        def _series(attr: str) -> str:
            expr = str(getattr(keyframes[-1], attr))
            for kf in reversed(keyframes[:-1]):
                val = getattr(kf, attr)
                t_abs = kf.time
                expr = f"if(gte(t,{t_abs:.3f}),{val},{expr})"
            return expr

        expr_x = _series("x")
        expr_y = _series("y")

        return (expr_x, expr_y)

    # ------------------------------------------------------------------
    # Convenience: single call to get crop dict
    # ------------------------------------------------------------------

    def get_crop_params(
        self,
        source_path: str | Path,
        start_time: float,
        end_time: float,
        target_width: int = 1080,
        target_height: int = 1920,
        speaker_timeline: Optional[list[tuple[float, str]]] = None,
    ) -> Optional[dict[str, int | str]]:
        """
        High-level API: returns a crop params dict suitable for
        ``RenderCommandBuilder.for_clip(crop_params=...)``.

        The dict contains ``x`` and ``y`` as FFmpeg filter expressions
        (strings) when tracking succeeds, or static integer coordinates
        (or None) as before.

        When ``speaker_timeline`` is provided, active speaker priority
        is applied during multi-face framing.
        """
        duration = end_time - start_time
        if duration <= 0:
            return None

        result = self.track_path(
            source_path, start_time, end_time,
            target_width, target_height,
            speaker_timeline=speaker_timeline,
        )

        if result is None:
            return None

        expr_x, expr_y = result
        return {
            "x": expr_x,
            "y": expr_y,
            "width": target_width,
            "height": target_height,
        }
