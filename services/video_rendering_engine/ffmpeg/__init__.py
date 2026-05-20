"""
FFmpeg orchestration abstraction — composable filter graphs, command builder, presets.
"""

from services.video_rendering_engine.ffmpeg.filter_graph import (
    FilterNode,
    FilterGraph,
    ScaleFilter,
    CropFilter,
    SubtitlesFilter,
    DrawtextFilter,
    ConcatFilter,
    OverlayFilter,
    ColorFilter,
    NullFilter,
)
from services.video_rendering_engine.ffmpeg.command_builder import (
    RenderCommandBuilder,
    EncoderSettings,
    SubtitleBurnMode,
)
from services.video_rendering_engine.ffmpeg.presets import (
    RenderPreset,
    VerticalClipPreset,
    HorizontalClipPreset,
    render_presets,
    get_preset,
    register_preset,
)

__all__ = [
    "FilterNode",
    "FilterGraph",
    "ScaleFilter",
    "CropFilter",
    "SubtitlesFilter",
    "DrawtextFilter",
    "ConcatFilter",
    "OverlayFilter",
    "ColorFilter",
    "NullFilter",
    "RenderCommandBuilder",
    "EncoderSettings",
    "SubtitleBurnMode",
    "RenderPreset",
    "VerticalClipPreset",
    "HorizontalClipPreset",
    "render_presets",
    "get_preset",
    "register_preset",
]
