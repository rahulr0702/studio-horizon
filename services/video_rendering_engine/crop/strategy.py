"""
Crop strategies for vertical video conversion.

Defines a strategy pattern for converting 16:9 source to 9:16 vertical.
Each strategy computes a crop region from source dimensions.

Future:
  - Face-tracking crop strategy
  - Speaker-tracking crop strategy
  - Content-aware crop strategy (saliency-based)
  - Dynamic crop window (pan-and-scan over time)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional


class CropStrategy(ABC):
    """
    Abstract base for all crop strategies.

    Each strategy computes a crop window (x, y, width, height)
    from source and target dimensions.
    """

    name: str = "base"

    @abstractmethod
    def compute(
        self,
        source_width: int,
        source_height: int,
        target_width: int,
        target_height: int,
    ) -> dict[str, int]:
        """
        Compute the crop region.

        Returns:
            dict with keys: x, y, width, height (pixel coordinates)
        """

    @abstractmethod
    def to_dict(self) -> dict[str, Any]:
        """Return strategy metadata for serialization."""


class CenterCropStrategy(CropStrategy):
    """
    Center crop — takes the center region of the source.

    Standard approach for converting 16:9 to 9:16:
    Crop a vertical strip from the center of the frame.
    """

    name = "center"

    def compute(
        self,
        source_width: int,
        source_height: int,
        target_width: int,
        target_height: int,
    ) -> dict[str, int]:
        # For vertical output from horizontal source:
        # target aspect = target_width / target_height
        # We scale so height fills the target, then crop width from center
        target_aspect = target_width / target_height
        source_aspect = source_width / source_height

        if source_aspect > target_aspect:
            # Source is wider — crop width from center
            crop_height = source_height
            crop_width = int(crop_height * target_aspect)
            x = (source_width - crop_width) // 2
            y = 0
        else:
            # Source is taller — crop height from center
            crop_width = source_width
            crop_height = int(crop_width / target_aspect)
            x = 0
            y = (source_height - crop_height) // 2

        return {"x": max(0, x), "y": max(0, y), "width": crop_width, "height": crop_height}

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "type": "center"}


class TopThirdCropStrategy(CropStrategy):
    """
    Top-third crop — favors the upper portion of the frame.

    Useful when the main subject or focal point is in the upper
    portion of the frame (common in vlogs, talking heads).
    """

    name = "top_third"

    def compute(
        self,
        source_width: int,
        source_height: int,
        target_width: int,
        target_height: int,
    ) -> dict[str, int]:
        target_aspect = target_width / target_height
        crop_height = source_height
        crop_width = int(crop_height * target_aspect)

        if crop_width > source_width:
            crop_width = source_width
            crop_height = int(crop_width / target_aspect)

        x = 0  # left-aligned
        y = 0  # top-aligned
        return {"x": x, "y": y, "width": crop_width, "height": crop_height}

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "type": "top_third"}


class BottomThirdCropStrategy(CropStrategy):
    """
    Bottom-third crop — favors the lower portion of the frame.

    Useful when the subject is in the lower portion or for
    presentation-style content with lower-third graphics.
    """

    name = "bottom_third"

    def compute(
        self,
        source_width: int,
        source_height: int,
        target_width: int,
        target_height: int,
    ) -> dict[str, int]:
        target_aspect = target_width / target_height
        crop_height = source_height
        crop_width = int(crop_height * target_aspect)

        if crop_width > source_width:
            crop_width = source_width
            crop_height = int(crop_width / target_aspect)

        x = 0
        y = source_height - crop_height  # bottom-aligned
        return {"x": x, "y": max(0, y), "width": crop_width, "height": crop_height}

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "type": "bottom_third"}


class SmartCropStrategy(CropStrategy):
    """
    Smart framing placeholder — currently uses center crop.

    Future: AI-based framing that considers:
      - Face detection and tracking
      - Speaker location
      - Saliency maps
      - Motion vectors
      - Composition rules (rule of thirds, leading lines)

    The interface is designed so that the compute() method can
    accept additional context (frame analysis results) without
    breaking the API contract.
    """

    name = "smart"

    def __init__(self, fallback_strategy: Optional[CropStrategy] = None) -> None:
        self._fallback = fallback_strategy or CenterCropStrategy()

    def compute(
        self,
        source_width: int,
        source_height: int,
        target_width: int,
        target_height: int,
    ) -> dict[str, int]:
        # Future: run AI analysis here, return dynamic crop window
        # For now, delegate to fallback
        return self._fallback.compute(source_width, source_height, target_width, target_height)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "type": "smart",
            "fallback": self._fallback.to_dict(),
        }


# ── Strategy registry ─────────────────────────────────────────────────────

_strategy_registry: dict[str, CropStrategy] = {
    "center": CenterCropStrategy(),
    "top_third": TopThirdCropStrategy(),
    "bottom_third": BottomThirdCropStrategy(),
    "smart": SmartCropStrategy(),
}


def get_crop_strategy(name: str) -> Optional[CropStrategy]:
    """Look up a crop strategy by name."""
    return _strategy_registry.get(name)


def register_crop_strategy(name: str, strategy: CropStrategy) -> None:
    """Register a custom crop strategy."""
    _strategy_registry[name] = strategy
