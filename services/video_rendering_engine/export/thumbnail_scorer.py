"""
Thumbnail scorer — frame selection for best clip thumbnail.

Scoring dimensions:
  1. Face visibility   (0-40): face present, centered, reasonably sized
  2. Sharpness         (0-40): Laplacian variance for focus quality
  3. Brightness        (0-20): penalty for over/under-exposed frames

Total score 0-100. Pick the highest-scoring frame from evenly sampled
candidates across the clip duration.

Graceful degradation: if mediapipe unavailable, face score returns 30
(default neutral) and only sharpness + brightness are used.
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
    bbox_to_normalized,
    create_face_detector,
    detect_faces,
)

HAS_MEDIAPIPE = MEDIAPIPE_AVAILABLE

_logger: Optional[logging.Logger] = None


def _get_logger() -> logging.Logger:
    global _logger
    if _logger is None:
        _logger = logging.getLogger("thumbnail_scorer")
    return _logger


class ThumbnailScorer:
    """
    Frame-level thumbnail quality scorer.

    Usage:
        scorer = ThumbnailScorer()
        best_frame_data, score = scorer.select_best_frame(
            source_path="video.mp4",
            start_time=10.0,
            end_time=20.0,
        )
        scorer.extract_frame(source_path, 15.0, "thumb.jpg")
    """

    def __init__(
        self,
        sample_count: int = 10,
        sharpness_threshold: float = 100.0,
    ) -> None:
        self.sample_count = sample_count
        self.sharpness_threshold = sharpness_threshold

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def select_best_frame(
        self,
        source_path: str | Path,
        start_time: float,
        end_time: float,
    ) -> tuple[Optional[np.ndarray], float, float]:
        """
        Sample frames across the clip duration and return the
        highest-scoring ``(frame_bgr, score, timestamp)`` tuple.

        Returns ``(None, 0.0, 0.0)`` if sampling fails.
        """
        duration = end_time - start_time
        if duration <= 0:
            return None, 0.0, 0.0

        frames_ts = self._sample_frames_with_timestamps(source_path, start_time, duration)

        if not frames_ts:
            return None, 0.0, 0.0

        best_frame = None
        best_score = -1.0
        best_ts = 0.0

        for ts, frame in frames_ts:
            score = self._score_frame(frame)
            if score > best_score:
                best_score = score
                best_frame = frame
                best_ts = ts

        return best_frame, best_score, best_ts

    def extract_frame(
        self,
        source_path: str | Path,
        output_path: str | Path,
        timestamp: float,
        width: int = 1080,
        height: int = 1920,
    ) -> bool:
        """
        Extract a single frame as a JPEG thumbnail.
        """
        cmd = [
            "ffmpeg", "-y",
            "-ss", str(timestamp),
            "-i", str(source_path),
            "-vframes", "1",
            "-vf", f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height}",
            "-q:v", "2",
            str(output_path),
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, timeout=30)
            return result.returncode == 0 and Path(str(output_path)).exists()
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Frame sampling
    # ------------------------------------------------------------------

    def _sample_frames(
        self,
        source_path: str | Path,
        start_time: float,
        duration: float,
    ) -> list[np.ndarray]:
        """Sample evenly-spaced frames across the clip duration."""
        return [f for _, f in self._sample_frames_with_timestamps(source_path, start_time, duration)]

    def _sample_frames_with_timestamps(
        self,
        source_path: str | Path,
        start_time: float,
        duration: float,
    ) -> list[tuple[float, np.ndarray]]:
        """Sample frames with their absolute timestamps."""
        if duration <= 0 or self.sample_count <= 0:
            return []

        intervals = max(self.sample_count, 2)
        ts_list = [
            start_time + duration * i / (intervals - 1)
            for i in range(intervals)
        ]

        results: list[tuple[float, np.ndarray]] = []
        for ts in ts_list:
            frame = self._extract_single_frame(source_path, ts)
            if frame is not None:
                results.append((ts, frame))

        return results

    @staticmethod
    def _extract_single_frame(
        source_path: str | Path,
        timestamp: float,
    ) -> Optional[np.ndarray]:
        """Extract one raw RGB frame at the given timestamp."""
        cmd = [
            "ffmpeg", "-y",
            "-ss", str(timestamp),
            "-i", str(source_path),
            "-vframes", "1",
            "-f", "rawvideo",
            "-pix_fmt", "rgb24",
            "-",
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=15)
            if proc.returncode != 0 or not proc.stdout:
                return None

            # Determine dimensions from ffprobe
            dims = _get_frame_dimensions(source_path)
            if not dims:
                return None

            w, h = dims
            expected = w * h * 3
            raw = proc.stdout[:expected]
            if len(raw) < expected:
                return None

            return np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3))
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def _score_frame(self, frame: np.ndarray) -> float:
        """Composite score 0-100."""
        face_score = self._score_face(frame) if HAS_MEDIAPIPE else 30.0
        sharpness = self._score_sharpness(frame)
        brightness = self._score_brightness(frame)
        return face_score + sharpness + brightness

    @staticmethod
    def _score_face(frame: np.ndarray) -> float:
        """
        Score 0-40 based on face presence and composition.

        Tries the MediaPipe Tasks face detector. Returns a neutral score of
        30.0 if the detector is unavailable, the model path is missing, or
        any MediaPipe-related exception occurs.  When the detector works
        normally the existing area‑ratio / position penalties are applied
        exactly as before.

        The ``HAS_MEDIAPIPE`` flag (set from the model‑file presence) is
        respected at the call site (``_score_frame``), but this method
        guards against all runtime exceptions so that the exporter never
        crashes because of a MediaPipe failure.
        """
        h, w, _ = frame.shape
        detector = None
        try:
            detector = create_face_detector(min_detection_confidence=0.5)
            try:
                result = detect_faces(detector, frame)
                if not result.detections:
                    return 0.0
                det = result.detections[0]  # primary face
                bbox = bbox_to_normalized(det.bounding_box, w, h)
                fw = bbox["width"] * w
                fh = bbox["height"] * h
                fc_x = (bbox["xmin"] + bbox["width"] / 2) * w
                fc_y = (bbox["ymin"] + bbox["height"] / 2) * h

                area_ratio = (fw * fh) / (w * h)
                dx = abs(fc_x - w / 2) / (w / 2)
                dy = abs(fc_y - h / 2) / (h / 2)

                score = 30.0
                if area_ratio < 0.03:
                    score -= 15
                elif area_ratio < 0.08:
                    score -= 5
                elif area_ratio > 0.5:
                    score -= 10

                score -= dx * 10
                score -= dy * 5
                return max(0.0, min(40.0, score))
            finally:
                if detector is not None:
                    detector.close()
        except Exception:
            # Catches any MediaPipe‑related exception (model missing,
            # incompatible frame, etc.) and falls back to the neutral score.
            return 30.0

    @staticmethod
    def _score_sharpness(frame: np.ndarray) -> float:
        """
        Score 0-40 based on Laplacian variance (focus sharpness).

        > 500: very sharp (40)
        > 200: sharp (30)
        > 100: acceptable (20)
        <= 100: blurry (0-10)
        """
        gray = np.mean(frame, axis=2).astype(np.float32)
        laplacian = np.array([
            [0, 1, 0],
            [1, -4, 1],
            [0, 1, 0],
        ], dtype=np.float32)

        pad = 1
        h, w = gray.shape
        padded = np.pad(gray, pad, mode="reflect")
        lap = np.zeros_like(gray)
        for i in range(h):
            for j in range(w):
                lap[i, j] = np.sum(padded[i:i+3, j:j+3] * laplacian)

        variance = float(np.var(lap))

        if variance > 500:
            return 40.0
        if variance > 200:
            return 30.0
        if variance > 100:
            return 20.0
        if variance > 50:
            return 10.0
        return max(0.0, variance / 5.0)

    @staticmethod
    def _score_brightness(frame: np.ndarray) -> float:
        """
        Score 0-20 based on exposure quality.

        Penalty for mean brightness below 40 or above 220 (0-255 range).
        """
        mean_brightness = float(np.mean(frame))
        if 80 <= mean_brightness <= 200:
            return 20.0
        if 40 <= mean_brightness <= 220:
            distance = min(abs(mean_brightness - 140), abs(mean_brightness - 140))
            return max(5.0, 20.0 - distance / 10.0)
        return 5.0


def _get_frame_dimensions(source_path: str | Path) -> Optional[tuple[int, int]]:
    """Get video frame width and height via ffprobe."""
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
    except Exception:
        pass
    return None
