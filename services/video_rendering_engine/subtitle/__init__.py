"""
Subtitle composition system — ASS generation, styling, positioning, themes.
"""

from services.video_rendering_engine.subtitle.ass_composer import (
    ASSComposer,
    ASSEvent,
    ASSStyle,
    ASSHeader,
    make_ass_document,
)
from services.video_rendering_engine.subtitle.styler import (
    SubtitleTheme,
    SubtitleStyle,
    default_theme,
    tiktok_theme,
    youtube_short_theme,
    instagram_theme,
    get_theme,
    register_theme,
    theme_registry,
)
from services.video_rendering_engine.subtitle.positioner import (
    SubtitlePositioner,
    VerticalPosition,
    HorizontalAlignment,
)

__all__ = [
    "ASSComposer",
    "ASSEvent",
    "ASSStyle",
    "ASSHeader",
    "make_ass_document",
    "SubtitleTheme",
    "SubtitleStyle",
    "default_theme",
    "tiktok_theme",
    "youtube_short_theme",
    "instagram_theme",
    "get_theme",
    "register_theme",
    "theme_registry",
    "SubtitlePositioner",
    "VerticalPosition",
    "HorizontalAlignment",
]
