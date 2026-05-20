"""
Export profile registry.

Manages a registry of named ExportProfiles for different platforms
and use cases. Profiles control resolution, bitrate, codec settings,
subtitle style, and container format.

Future:
  - User-defined custom profiles (CRUD)
  - Profile inheritance (custom extends platform defaults)
  - Profile versioning and migration
"""

from __future__ import annotations

from typing import Any, Optional

from services.video_rendering_engine.contracts.export_profile import (
    ExportProfile,
    TIKTOK_PROFILE,
    YOUTUBE_SHORTS_PROFILE,
    INSTAGRAM_REELS_PROFILE,
    MASTER_PROFILE,
)


class ProfileRegistry:
    """
    Registry of named export profiles.

    Thread-safe (no mutable shared state during reads).

    Usage:
        profile = default_profile_registry.get("tiktok")
        all_profiles = default_profile_registry.list()
    """

    def __init__(self) -> None:
        self._profiles: dict[str, ExportProfile] = {}
        self._register_defaults()

    def _register_defaults(self) -> None:
        for p in [TIKTOK_PROFILE, YOUTUBE_SHORTS_PROFILE, INSTAGRAM_REELS_PROFILE, MASTER_PROFILE]:
            self._profiles[p.name] = p

    def register(self, profile: ExportProfile, overwrite: bool = False) -> None:
        """Register a profile. Raises KeyError if name exists and not overwrite."""
        if profile.name in self._profiles and not overwrite:
            raise KeyError(f"Profile '{profile.name}' already registered")
        self._profiles[profile.name] = profile

    def get(self, name: str) -> Optional[ExportProfile]:
        """Look up a profile by name."""
        return self._profiles.get(name)

    def list(self) -> list[ExportProfile]:
        """Return all registered profiles."""
        return list(self._profiles.values())

    def list_names(self) -> list[str]:
        """Return names of all registered profiles."""
        return list(self._profiles.keys())

    def remove(self, name: str) -> bool:
        """Remove a profile. Returns True if removed, False if not found."""
        if name in self._profiles:
            del self._profiles[name]
            return True
        return False

    def to_dict(self) -> dict[str, Any]:
        return {
            name: profile.to_dict()
            for name, profile in self._profiles.items()
        }


default_profile_registry = ProfileRegistry()


def get_profile(name: str) -> Optional[ExportProfile]:
    """Convenience: look up a profile by name."""
    return default_profile_registry.get(name)


def register_profile(profile: ExportProfile, overwrite: bool = False) -> None:
    """Convenience: register a profile."""
    default_profile_registry.register(profile, overwrite=overwrite)


def list_profiles() -> list[ExportProfile]:
    """Convenience: list all registered profiles."""
    return default_profile_registry.list()
