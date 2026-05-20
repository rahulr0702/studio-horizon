"""
Export profile registry and platform-specific configurations.
"""

from services.video_rendering_engine.profiles.registry import (
    ProfileRegistry,
    default_profile_registry,
    get_profile,
    register_profile,
    list_profiles,
)
from services.video_rendering_engine.contracts.export_profile import (
    ExportProfile,
    PlatformTarget,
    TIKTOK_PROFILE,
    YOUTUBE_SHORTS_PROFILE,
    INSTAGRAM_REELS_PROFILE,
    MASTER_PROFILE,
)

__all__ = [
    "ProfileRegistry",
    "default_profile_registry",
    "get_profile",
    "register_profile",
    "list_profiles",
    "ExportProfile",
    "PlatformTarget",
    "TIKTOK_PROFILE",
    "YOUTUBE_SHORTS_PROFILE",
    "INSTAGRAM_REELS_PROFILE",
    "MASTER_PROFILE",
]
