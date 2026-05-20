"""
Tests for the export profile registry.
"""

from __future__ import annotations

import pytest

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
)


class TestProfileRegistry:
    def test_default_registry_has_builtins(self):
        names = default_profile_registry.list_names()
        assert "tiktok" in names
        assert "youtube_shorts" in names
        assert "instagram_reels" in names
        assert "master" in names

    def test_get_builtin(self):
        p = default_profile_registry.get("tiktok")
        assert p is not None
        assert p.name == "tiktok"
        assert p.platform == PlatformTarget.TIKTOK

    def test_get_unknown(self):
        assert default_profile_registry.get("nonexistent") is None

    def test_register_new(self):
        registry = ProfileRegistry()
        p = ExportProfile(name="test_custom")
        registry.register(p)
        assert registry.get("test_custom") is p

    def test_register_duplicate_raises(self):
        registry = ProfileRegistry()
        p1 = ExportProfile(name="dup")
        p2 = ExportProfile(name="dup")
        registry.register(p1)
        with pytest.raises(KeyError, match="already registered"):
            registry.register(p2)

    def test_register_overwrite(self):
        registry = ProfileRegistry()
        p1 = ExportProfile(name="overwrite", width=1920)
        p2 = ExportProfile(name="overwrite", width=3840)
        registry.register(p1)
        registry.register(p2, overwrite=True)
        assert registry.get("overwrite").width == 3840

    def test_remove(self):
        registry = ProfileRegistry()
        p = ExportProfile(name="remove_me")
        registry.register(p)
        assert registry.remove("remove_me") is True
        assert registry.get("remove_me") is None

    def test_remove_nonexistent(self):
        registry = ProfileRegistry()
        assert registry.remove("nothing") is False

    def test_list(self):
        registry = ProfileRegistry()
        profiles = registry.list()
        assert len(profiles) >= 4

    def test_register_updates_list(self):
        registry = ProfileRegistry()
        count_before = len(registry.list())
        registry.register(ExportProfile(name="extra"))
        assert len(registry.list()) == count_before + 1

    def test_to_dict(self):
        registry = ProfileRegistry()
        d = registry.to_dict()
        assert "tiktok" in d
        assert "master" in d


class TestConvenienceFunctions:
    def test_get_profile(self):
        p = get_profile("tiktok")
        assert p is not None
        assert p.name == "tiktok"

    def test_get_profile_unknown(self):
        assert get_profile("nope") is None

    def test_register_profile(self):
        p = ExportProfile(name="convenience_test")
        register_profile(p)
        assert get_profile("convenience_test") is p

    def test_list_profiles(self):
        profiles = list_profiles()
        assert len(profiles) >= 4
