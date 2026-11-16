"""
Face detection for smart cropping.

Samples frames from a video segment via fast ffmpeg pipe, detects
faces via MediaPipe BlazeFace, and computes an optimal static crop
position that keeps the primary face centered in the output frame.

Graceful degradation: if mediapipe is not installed, returns None
(triggers center-crop fallback in the command builder).
"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np

from services.video_rendering_engine.face_detector_helper import (
    FACE_DETECTION_MODEL_PATH,
    MEDIAPIPE_AVAILABLE,
    create_face_detector,
    detect_faces,
)

HAS_MEDIAPIPE = MEDIAPIPE_AVAILABLE

_logger: Optional[logging.Logger] = None


def _get_logger() -> logging.Logger:
    global _logger
    if _logger is None:
        _logger = logging.getLogger("face_detector")
    return _logger


class FaceDetector:
    """
    Detect the primary face position in a video segment and return
    optimal crop coordinates to keep the face centered.

    Samples frames at ``sample_rate_hz`` (default 1 fps), runs MediaPipe
    FaceDetection on each, and takes the median face center across all
    samples for robustness.

    Thread‑safe: each call spawns its own ffmpeg subprocess and creates
    a fresh MediaPipe detection graph.
    """

    def __init__(
        self,
        sample_rate_hz: float = 1.0,
        min_detection_confidence: float = 0.5,
    ) -> None:
        self.sample_rate_hz = sample_rate_hz
        self.min_detection_confidence = min_detection_confidence

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_optimal_crop(
        self,
        source_path: str | Path,
        start_time: float,
        end_time: float,
        target_width: int = 1080,
        target_height: int = 1920,
    ) -> Optional[dict[str, int]]:
        """
        Detect the optimal crop position for *source_path*[start_time, end_time).

        Returns ``None`` (meaning "use center-crop fallback") when:
          * mediapipe is not installed
          * no face is detected on any sampled frame
          * the source file cannot be probed or read

        When a face *is* detected the returned dict contains
        ``x, y, width, height`` suitable for :class:`CropFilter`.
        """
        if not HAS_MEDIAPIPE:
            return None

        duration = end_time - start_time
        if duration <= 0:
            return None

        src_w, src_h = self._get_source_dimensions(source_path)
        if not src_w or not src_h:
            return None

        frames = self._sample_frames(source_path, start_time, duration, src_w, src_h)
        if not frames:
            return None

        face_centers = self._detect_faces(frames)
        if not face_centers:
            return None

        return self._compute_crop(
            face_centers, src_w, src_h, target_width, target_height
        )

    # ------------------------------------------------------------------
    # Source probe
    # ------------------------------------------------------------------

    @staticmethod
    def _get_source_dimensions(
        source_path: str | Path,
    ) -> tuple[Optional[int], Optional[int]]:
        """Return ``(width, height)`` via ffprobe, or ``(None, None)`` on failure."""
        try:
            cmd = [
                "ffprobe",
                "-v", "error",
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
            _get_logger().debug(
                "Failed to probe source dimensions",
                extra={"source": str(source_path), "error": str(exc)},
            )
        return None, None

    # ------------------------------------------------------------------
    # Frame extraction
    # ------------------------------------------------------------------

    def _sample_frames(
        self,
        source_path: str | Path,
        start_time: float,
        duration: float,
        width: int,
        height: int,
    ) -> list[np.ndarray]:
        """
        Extract evenly‑sampled frames from the video segment via a
        rawvideo ffmpeg pipe.

        Returns a list of ``(height, width, 3)`` uint8 arrays in RGB
        order (the native format expected by MediaPipe).
        """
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
            _get_logger().debug(
                "Frame sampling failed",
                extra={"source": str(source_path), "error": str(exc)},
            )
            return []

        frame_bytes = width * height * 3
        raw = proc.stdout
        frames: list[np.ndarray] = []
        for offset in range(0, len(raw), frame_bytes):
            chunk = raw[offset : offset + frame_bytes]
            if len(chunk) < frame_bytes:
                break
            frame = np.frombuffer(chunk, dtype=np.uint8).reshape((height, width, 3))
            frames.append(frame)
        return frames

    # ------------------------------------------------------------------
    # Face detection
    # ------------------------------------------------------------------

    def _detect_faces(
        self, frames: list[np.ndarray]
    ) -> list[tuple[float, float]]:
        """
        Run MediaPipe FaceDetection on *frames*.
        """
        if not HAS_MEDIAPIPE:
            return []

        try:
            detector = create_face_detector(
                min_detection_confidence=self.min_detection_confidence,
            )
        except Exception as exc:
            _get_logger().debug("mediapipe init failed", extra={"error": str(exc)})
            return []

        centers: list[tuple[float, float]] = []
        try:
            for frame in frames:
                try:
                    result = detect_faces(detector, frame)
                except Exception as exc:
                    _get_logger().debug("mediapipe process failed", extra={"error": str(exc)})
                    continue
                if not result.detections:
                    continue
                best = max(
                    result.detections,
                    key=lambda d: (
                        d.bounding_box.width
                        * d.bounding_box.height
                    ),
                )
                bbox = best.bounding_box
                # bbox is absolute pixel; convert to normalized [0,1]
                h, w, _ = frame.shape
                cx = (bbox.origin_x + bbox.width / 2) / w
                cy = (bbox.origin_y + bbox.height / 2) / h
                centers.append((cx, cy))
        finally:
            try:
                detector.close()
            except Exception:
                pass

        return centers

    # ------------------------------------------------------------------
    # Coordinate mapping
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_crop(
        face_centers: list[tuple[float, float]],
        src_w: int,
        src_h: int,
        target_w: int,
        target_h: int,
    ) -> dict[str, int]:
        """
        Map the median face centre to a crop in SOURCE pixels (the renderer
        applies crops before scaling): the largest box with the target aspect
        that fits the source, centred on the face, clamped to the frame.
        """
        cx_norm = float(np.median([c[0] for c in face_centers]))
        cy_norm = float(np.median([c[1] for c in face_centers]))

        width = min(src_w, int(round(src_h * target_w / target_h)))
        height = min(src_h, int(round(src_w * target_h / target_w)))
        width -= width % 2  # H.264 needs even sizes
        height -= height % 2

        x = int(round(max(0, min(cx_norm * src_w - width / 2, src_w - width))))
        y = int(round(max(0, min(cy_norm * src_h - height / 2, src_h - height))))

        return {"x": x, "y": y, "width": width, "height": height}
