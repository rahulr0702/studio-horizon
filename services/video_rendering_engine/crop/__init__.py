"""
Crop strategies and smart framing abstraction.

Provides vertical video cropping strategies and a smart framing
abstraction layer for future face-tracking and AI reframing.
"""

from services.video_rendering_engine.crop.strategy import (
    CropStrategy,
    CenterCropStrategy,
    TopThirdCropStrategy,
    BottomThirdCropStrategy,
    SmartCropStrategy,
    get_crop_strategy,
    register_crop_strategy,
)
from services.video_rendering_engine.crop.framer import (
    SmartFramer,
    CropWindow,
    FramingDecision,
)

__all__ = [
    "CropStrategy",
    "CenterCropStrategy",
    "TopThirdCropStrategy",
    "BottomThirdCropStrategy",
    "SmartCropStrategy",
    "get_crop_strategy",
    "register_crop_strategy",
    "SmartFramer",
    "CropWindow",
    "FramingDecision",
]
