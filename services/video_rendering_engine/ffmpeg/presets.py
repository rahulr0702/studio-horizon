"""
Render pipeline presets — reusable clip rendering configurations.

Each preset defines the complete rendering pipeline for a clip:
source handling, filter graph template, encoder defaults, and
subtitle configuration.

Future:
  - GPU-accelerated preset variants
  - Distributed rendering presets (segment + concat)
  - Live-editing optimized presets (lower quality, faster encode)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from services.video_rendering_engine.contracts.export_profile import (
    ExportProfile,
    MASTER_PROFILE,
    TIKTOK_PROFILE,
    YOUTUBE_SHORTS_PROFILE,
    INSTAGRAM_REELS_PROFILE,
)
from services.video_rendering_engine.ffmpeg.command_builder import (
    RenderCommandBuilder,
    EncoderSettings,
    SubtitleBurnMode,
)
from services.video_rendering_engine.ffmpeg.filter_graph import (
    FilterGraph,
    ScaleFilter,
    CropFilter,
    SubtitlesFilter,
    NullFilter,
)


@dataclass
class RenderPreset:
    """
    Named rendering preset with default pipeline configuration.

    A preset provides sensible defaults for a class of clips,
    while allowing per-clip overrides.
    """

    name: str
    description: str = ""
    default_export_profile: ExportProfile = field(default_factory=lambda: MASTER_PROFILE)
    subtitle_burn_mode: SubtitleBurnMode = SubtitleBurnMode.FILTER
    default_encoder_preset: str = "fast"
    prefer_software_encoder: bool = True

    def build_pipeline(
        self,
        source_path: str,
        output_path: str,
        start_time: float,
        end_time: float,
        subtitle_path: Optional[str] = None,
        crop_params: Optional[dict[str, int]] = None,
        encoder_settings: Optional[EncoderSettings] = None,
        export_profile: Optional[ExportProfile] = None,
    ) -> RenderCommandBuilder:
        """
        Build a complete RenderCommandBuilder for this preset.

        Override export_profile per-call to use a different profile
        while keeping all other preset defaults.
        """
        profile = export_profile or self.default_export_profile
        builder = RenderCommandBuilder.for_clip(
            source_path=source_path,
            output_path=output_path,
            start_time=start_time,
            end_time=end_time,
            profile=profile,
            subtitle_path=subtitle_path,
            crop_params=crop_params,
        )
        return builder

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "default_export_profile": self.default_export_profile.name,
            "subtitle_burn_mode": self.subtitle_burn_mode.value,
            "default_encoder_preset": self.default_encoder_preset,
            "prefer_software_encoder": self.prefer_software_encoder,
        }


# ── Built-in presets ──────────────────────────────────────────────────────

VerticalClipPreset = RenderPreset(
    name="vertical_clip",
    description="Standard vertical clip (9:16) for short-form platforms",
    default_export_profile=TIKTOK_PROFILE,
    subtitle_burn_mode=SubtitleBurnMode.FILTER,
)

HorizontalClipPreset = RenderPreset(
    name="horizontal_clip",
    description="Standard horizontal clip (16:9) for master export",
    default_export_profile=MASTER_PROFILE,
    subtitle_burn_mode=SubtitleBurnMode.FILTER,
)

# ── Registry ───────────────────────────────────────────────────────────────

render_presets: dict[str, RenderPreset] = {
    "vertical_clip": VerticalClipPreset,
    "horizontal_clip": HorizontalClipPreset,
}


def get_preset(name: str) -> Optional[RenderPreset]:
    """Look up a render preset by name."""
    return render_presets.get(name)


def register_preset(name: str, preset: RenderPreset) -> None:
    """Register a custom render preset."""
    render_presets[name] = preset
