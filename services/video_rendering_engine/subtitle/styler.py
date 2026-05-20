"""
Subtitle styling system — themes, style definitions, and style registry.

Provides a library of named subtitle themes for different platforms
and visual aesthetics. Each theme controls fonts, colors, positioning,
and visual effects.

Future:
  - Custom creator-branded themes
  - Animated subtitle styles (fade, slide, typewriter)
  - Per-word highlight styles for karaoke
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from services.video_rendering_engine.subtitle.ass_composer import ASSStyle


@dataclass
class SubtitleStyle:
    """
    Named subtitle style with platform-appropriate defaults.

    Extends ASSStyle with higher-level semantic properties.
    """

    name: str
    font_name: str
    font_size: int
    primary_color: str  # ASS color format: &H00RRGGBB
    outline_color: str
    outline_width: float
    shadow_width: float
    background_opacity: float  # 0.0-1.0 for opaque box
    alignment: int  # ASS alignment (2=bottom center, 7=top center, etc.)
    margin_vertical: int
    bold: bool = False
    italic: bool = False
    word_timing: bool = False  # Enable per-word timing rendering
    karaoke: bool = False  # Enable karaoke-style highlighting

    def to_ass_style(self) -> ASSStyle:
        """Convert to raw ASSStyle for document generation."""
        border_style = 3 if self.background_opacity > 0 else 1
        back_color = _make_ass_alpha_color("000000", self.background_opacity)
        return ASSStyle(
            name=self.name,
            font_name=self.font_name,
            font_size=self.font_size,
            primary_color=self.primary_color,
            outline_color=self.outline_color,
            back_color=back_color,
            bold=self.bold,
            italic=self.italic,
            border_style=border_style,
            outline=self.outline_width,
            shadow=self.shadow_width,
            alignment=self.alignment,
            margin_v=self.margin_vertical,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "font_name": self.font_name,
            "font_size": self.font_size,
            "primary_color": self.primary_color,
            "outline_color": self.outline_color,
            "outline_width": self.outline_width,
            "background_opacity": self.background_opacity,
            "alignment": self.alignment,
            "bold": self.bold,
            "italic": self.italic,
            "word_timing": self.word_timing,
            "karaoke": self.karaoke,
        }


@dataclass
class SubtitleTheme:
    """
    A complete subtitle theme with multiple style variants.

    Each theme contains a main style plus optional variants
    for different visual contexts (e.g., speaker labels, emphasis).
    """

    name: str
    description: str = ""
    default_style: SubtitleStyle = field(default_factory=lambda: _make_default_style())
    highlight_style: Optional[SubtitleStyle] = None
    speaker_label_style: Optional[SubtitleStyle] = None

    def get_all_styles(self) -> list[SubtitleStyle]:
        """Return all defined styles in this theme."""
        styles = [self.default_style]
        if self.highlight_style:
            styles.append(self.highlight_style)
        if self.speaker_label_style:
            styles.append(self.speaker_label_style)
        return styles

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "default_style": self.default_style.to_dict(),
        }


def _make_default_style() -> SubtitleStyle:
    return SubtitleStyle(
        name="Default",
        font_name="Arial",
        font_size=48,
        primary_color="&H00FFFFFF",
        outline_color="&H00000000",
        outline_width=2.0,
        shadow_width=1.0,
        background_opacity=0.0,
        alignment=2,
        margin_vertical=60,
    )


# ── Built-in themes ───────────────────────────────────────────────────────

default_theme = SubtitleTheme(
    name="default",
    description="Clean white text with dark outline, bottom-center",
    default_style=SubtitleStyle(
        name="Default",
        font_name="Arial",
        font_size=48,
        primary_color="&H00FFFFFF",
        outline_color="&H00000000",
        outline_width=2.5,
        shadow_width=1.0,
        background_opacity=0.0,
        alignment=2,
        margin_vertical=60,
    ),
)

tiktok_theme = SubtitleTheme(
    name="tiktok",
    description="Bold, larger text optimized for mobile vertical video",
    default_style=SubtitleStyle(
        name="Default",
        font_name="Impact",
        font_size=56,
        primary_color="&H00FFFFFF",
        outline_color="&H00000000",
        outline_width=3.0,
        shadow_width=1.5,
        background_opacity=0.0,
        alignment=2,
        margin_vertical=80,
        bold=True,
    ),
)

youtube_short_theme = SubtitleTheme(
    name="youtube_shorts",
    description="Clean, professional style for YouTube Shorts",
    default_style=SubtitleStyle(
        name="Default",
        font_name="Arial",
        font_size=52,
        primary_color="&H00FFFFFF",
        outline_color="&H00000000",
        outline_width=2.5,
        shadow_width=1.0,
        background_opacity=0.15,
        alignment=2,
        margin_vertical=70,
    ),
)

instagram_theme = SubtitleTheme(
    name="instagram",
    description="Stylized theme for Instagram Reels with minimal background",
    default_style=SubtitleStyle(
        name="Default",
        font_name="Helvetica",
        font_size=50,
        primary_color="&H00FFFFFF",
        outline_color="&H00000000",
        outline_width=2.0,
        shadow_width=1.0,
        background_opacity=0.05,
        alignment=2,
        margin_vertical=65,
    ),
)

# ── Theme registry ────────────────────────────────────────────────────────

theme_registry: dict[str, SubtitleTheme] = {
    "default": default_theme,
    "tiktok": tiktok_theme,
    "youtube_shorts": youtube_short_theme,
    "instagram": instagram_theme,
}


def get_theme(name: str) -> Optional[SubtitleTheme]:
    """Look up a subtitle theme by name."""
    return theme_registry.get(name)


def register_theme(name: str, theme: SubtitleTheme) -> None:
    """Register a custom subtitle theme."""
    theme_registry[name] = theme


def _make_ass_alpha_color(rgb_hex: str, alpha: float) -> str:
    """Convert RGB hex + alpha (0-1) to ASS color with alpha channel."""
    alpha_hex = f"{int((1.0 - alpha) * 255):02X}"
    return f"&H{alpha_hex}{rgb_hex}"
