"""
Subtitle positioning system — vertical/horizontal alignment and safe zones.

Provides semantic positioning abstractions that translate to
ASS alignment values and pixel margins.

Future:
  - Speaker-aware positioning (left for speaker A, right for speaker B)
  - Dynamic position based on video content (face detection avoidance)
  - Safe-zone aware positioning for different platforms
"""

from __future__ import annotations

from enum import Enum
from typing import Any


class VerticalPosition(str, Enum):
    """Vertical subtitle position relative to frame."""

    TOP = "top"
    TOP_THIRD = "top_third"
    CENTER = "center"
    BOTTOM_THIRD = "bottom_third"
    BOTTOM = "bottom"


class HorizontalAlignment(str, Enum):
    """Horizontal subtitle alignment."""

    LEFT = "left"
    CENTER = "center"
    RIGHT = "right"


class SubtitlePositioner:
    """
    Translates semantic positions to ASS alignment values and margins.

    Usage:
        pos = SubtitlePositioner(
            resolution_x=1080,
            resolution_y=1920,
            vertical=VerticalPosition.BOTTOM_THIRD,
            horizontal=HorizontalAlignment.CENTER,
        )
        alignment = pos.alignment   # 2 (bottom center)
        margin_v = pos.margin_v     # computed pixel offset
    """

    # ASS alignment values:
    #   1=bottom-left, 2=bottom-center, 3=bottom-right
    #   4=mid-left,    5=mid-center,    6=mid-right
    #   7=top-left,    8=top-center,    9=top-right

    ALIGNMENT_MAP: dict[tuple[VerticalPosition, HorizontalAlignment], int] = {
        (VerticalPosition.BOTTOM, HorizontalAlignment.LEFT): 1,
        (VerticalPosition.BOTTOM, HorizontalAlignment.CENTER): 2,
        (VerticalPosition.BOTTOM, HorizontalAlignment.RIGHT): 3,
        (VerticalPosition.BOTTOM_THIRD, HorizontalAlignment.LEFT): 1,
        (VerticalPosition.BOTTOM_THIRD, HorizontalAlignment.CENTER): 2,
        (VerticalPosition.BOTTOM_THIRD, HorizontalAlignment.RIGHT): 3,
        (VerticalPosition.CENTER, HorizontalAlignment.LEFT): 4,
        (VerticalPosition.CENTER, HorizontalAlignment.CENTER): 5,
        (VerticalPosition.CENTER, HorizontalAlignment.RIGHT): 6,
        (VerticalPosition.TOP_THIRD, HorizontalAlignment.LEFT): 7,
        (VerticalPosition.TOP_THIRD, HorizontalAlignment.CENTER): 8,
        (VerticalPosition.TOP_THIRD, HorizontalAlignment.RIGHT): 9,
        (VerticalPosition.TOP, HorizontalAlignment.LEFT): 7,
        (VerticalPosition.TOP, HorizontalAlignment.CENTER): 8,
        (VerticalPosition.TOP, HorizontalAlignment.RIGHT): 9,
    }

    def __init__(
        self,
        resolution_x: int = 1920,
        resolution_y: int = 1080,
        vertical: VerticalPosition = VerticalPosition.BOTTOM_THIRD,
        horizontal: HorizontalAlignment = HorizontalAlignment.CENTER,
        safe_zone_percent: float = 5.0,
    ) -> None:
        self.resolution_x = resolution_x
        self.resolution_y = resolution_y
        self.vertical = vertical
        self.horizontal = horizontal
        self.safe_zone_percent = safe_zone_percent

    @property
    def alignment(self) -> int:
        """ASS alignment value for current position."""
        return self.ALIGNMENT_MAP.get(
            (self.vertical, self.horizontal), 2,
        )

    @property
    def margin_v(self) -> int:
        """Vertical margin in pixels based on safe zone."""
        safe_pixels = int(self.resolution_y * self.safe_zone_percent / 100)

        if self.vertical in (VerticalPosition.BOTTOM, VerticalPosition.BOTTOM_THIRD):
            return safe_pixels
        elif self.vertical in (VerticalPosition.TOP, VerticalPosition.TOP_THIRD):
            return safe_pixels
        return 0

    @property
    def margin_l(self) -> int:
        """Left margin in pixels."""
        return int(self.resolution_x * self.safe_zone_percent / 100)

    @property
    def margin_r(self) -> int:
        """Right margin in pixels."""
        return int(self.resolution_x * self.safe_zone_percent / 100)

    def to_dict(self) -> dict[str, Any]:
        return {
            "alignment": self.alignment,
            "margin_v": self.margin_v,
            "margin_l": self.margin_l,
            "margin_r": self.margin_r,
            "vertical": self.vertical.value,
            "horizontal": self.horizontal.value,
        }
