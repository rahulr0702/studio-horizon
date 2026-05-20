"""
Smart framing abstraction layer.

Provides a future-compatible interface for intelligent crop window
selection. Currently implements center-framing as baseline; architected
for future face tracking, speaker tracking, and dynamic reframing.

Future:
  - Face detection integration (MediaPipe, OpenCV)
  - Speaker-aware framing (who is talking determines crop position)
  - Dynamic crop window animation (smooth pan-and-scan)
  - Saliency-based framing (focus on most interesting region)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from services.video_rendering_engine.crop.strategy import (
    CropStrategy,
    CenterCropStrategy,
)


@dataclass
class CropWindow:
    """
    A crop window at a specific point in time.

    Future: smooth interpolation between crop windows for
    dynamic pan-and-scan effects.
    """

    timestamp: float
    x: int
    y: int
    width: int
    height: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
        }


@dataclass
class FramingDecision:
    """
    Complete framing decision for a clip.

    Contains the static or dynamic crop window, plus metadata
    about which strategy and analysis were used.
    """

    strategy_name: str
    crop_window: CropWindow
    dynamic: bool = False
    face_detected: bool = False
    confidence: float = 1.0
    analysis_data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy_name": self.strategy_name,
            "crop_window": self.crop_window.to_dict(),
            "dynamic": self.dynamic,
            "face_detected": self.face_detected,
            "confidence": self.confidence,
        }


class SmartFramer:
    """
    Smart framing orchestrator.

    Selects the appropriate crop strategy and computes the
    crop window for a given source → target transformation.

    Future: frame-by-frame analysis for dynamic reframing.
    """

    def __init__(self, strategy: Optional[CropStrategy] = None) -> None:
        self._strategy = strategy or CenterCropStrategy()

    def set_strategy(self, strategy: CropStrategy) -> None:
        self._strategy = strategy

    def frame(
        self,
        source_width: int,
        source_height: int,
        target_width: int,
        target_height: int,
        timestamp: float = 0.0,
    ) -> FramingDecision:
        """
        Compute the optimal framing for given source/target dimensions.

        Returns:
            FramingDecision with crop parameters and metadata.
        """
        crop = self._strategy.compute(source_width, source_height, target_width, target_height)

        return FramingDecision(
            strategy_name=self._strategy.name,
            crop_window=CropWindow(
                timestamp=timestamp,
                x=crop["x"],
                y=crop["y"],
                width=crop["width"],
                height=crop["height"],
            ),
            dynamic=False,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self._strategy.to_dict(),
        }
