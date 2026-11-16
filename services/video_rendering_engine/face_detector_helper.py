"""
Face detection helper — MediaPipe Tasks API wrapper.

MediaPipe 0.10.x+ removed the legacy ``mp.solutions`` API.
This module wraps the new ``mp.tasks.vision.FaceDetector`` with a
compatible interface for the rendering pipeline.

Model asset: blaze_face_short_range.tflite (downloaded at build time).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np

try:  # optional dependency: without it, callers fall back to the centre crop
    import mediapipe as mp
    from mediapipe.tasks.python.core.base_options import BaseOptions
    from mediapipe.tasks.python.vision import (
        FaceDetector,
        FaceDetectorOptions,
        RunningMode,
    )
except ImportError:
    mp = None

_MODEL_DIR = Path(__file__).resolve().parent / "models"
FACE_DETECTION_MODEL_PATH = str(_MODEL_DIR / "blaze_face_short_range.tflite")
# Detection needs both the package and the model file.
MEDIAPIPE_AVAILABLE = mp is not None and Path(FACE_DETECTION_MODEL_PATH).exists()


def create_face_detector(
    min_detection_confidence: float = 0.5,
    model_path: Optional[str] = None,
) -> FaceDetector:
    """Create a MediaPipe FaceDetector using the Tasks API.

    Args:
        min_detection_confidence: Minimum confidence for face detection.
        model_path: Path to the .tflite model (default: bundled model).

    Returns:
        A configured FaceDetector instance.
    """
    options = FaceDetectorOptions(
        base_options=BaseOptions(
            model_asset_path=model_path or FACE_DETECTION_MODEL_PATH,
        ),
        running_mode=RunningMode.IMAGE,
        min_detection_confidence=min_detection_confidence,
    )
    return FaceDetector.create_from_options(options)


def detect_faces(
    detector: FaceDetector,
    frame_rgb: np.ndarray,
) -> Any:
    """Run face detection on a single RGB frame.

    Args:
        detector: A FaceDetector instance.
        frame_rgb: RGB numpy array (height, width, 3).

    Returns:
        DetectionResult with .detections list.
    """
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    return detector.detect(image)


# ── Bounding box conversion ──────────────────────────────────────────────
# The Tasks API returns absolute pixel bounding boxes:
#   BoundingBox(origin_x, origin_y, width, height)
# The legacy solutions API returned normalized relative bounding boxes:
#   RelativeBoundingBox(xmin, ymin, width, height)  — values in [0, 1]
#
# We provide converters for both styles below.

def bbox_to_absolute(bbox: Any) -> dict[str, int]:
    """Convert a Tasks API BoundingBox to absolute pixel values.

    Returns dict with keys: xmin, ymin, width, height (all ints).
    """
    return {
        "xmin": bbox.origin_x,
        "ymin": bbox.origin_y,
        "width": bbox.width,
        "height": bbox.height,
    }


def bbox_to_normalized(bbox: Any, frame_width: int, frame_height: int) -> dict[str, float]:
    """Convert a Tasks API BoundingBox to normalized [0, 1] values.

    Returns dict with keys: xmin, ymin, width, height (all floats).
    """
    return {
        "xmin": bbox.origin_x / frame_width,
        "ymin": bbox.origin_y / frame_height,
        "width": bbox.width / frame_width,
        "height": bbox.height / frame_height,
    }
