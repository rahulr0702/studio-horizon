"""
Tests for render storage integration.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from services.video_rendering_engine.storage.integration import (
    RenderStorage,
    default_render_storage,
)


class TestRenderStorage:
    def test_get_clip_output_path(self):
        storage = RenderStorage()
        path = storage.get_clip_output_path(
            clip_id="clip_001",
            profile_name="tiktok",
        )
        assert "clip_001_tiktok.mp4" in str(path)
        assert path.name == "clip_001_tiktok.mp4"

    def test_get_subtitle_path(self):
        storage = RenderStorage()
        path = storage.get_subtitle_path(
            clip_id="clip_001",
            profile_name="tiktok",
        )
        assert "clip_001_tiktok.ass" in str(path)

    def test_get_thumbnail_path(self):
        storage = RenderStorage()
        path = storage.get_thumbnail_path(
            clip_id="clip_001",
            profile_name="tiktok",
        )
        assert "clip_001_tiktok.jpg" in str(path)

    def test_ensure_dirs_creates_directories(self, tmp_path: Path):
        storage = RenderStorage()
        # Override dirs to use tmp_path
        from infrastructure.config import default_infra_config as cfg
        original_rendered = cfg.RENDERED_DIR
        cfg.RENDERED_DIR = tmp_path / "rendered"
        cfg.EXPORT_DIR = tmp_path / "exports"

        try:
            storage._rendered_dir = tmp_path / "rendered"
            storage._export_dir = tmp_path / "exports"
            storage._subtitle_dir = tmp_path / "rendered" / "subtitles"
            storage._thumbnail_dir = tmp_path / "rendered" / "thumbnails"

            storage.ensure_dirs()
            assert (tmp_path / "rendered").exists()
            assert (tmp_path / "exports").exists()
            assert (tmp_path / "rendered" / "subtitles").exists()
            assert (tmp_path / "rendered" / "thumbnails").exists()
        finally:
            cfg.RENDERED_DIR = original_rendered

    def test_to_dict(self):
        storage = RenderStorage()
        d = storage.to_dict()
        assert "rendered_dir" in d
        assert "export_dir" in d

    def test_register_output_no_ffmpeg(self):
        # Just testing the method doesn't crash when output doesn't exist
        storage = RenderStorage()
        result = storage.register_output(
            video_id="v1",
            clip_id="c1",
            file_path="/nonexistent/output.mp4",
            profile_name="tiktok",
        )
        # Will likely fail since no DB, but shouldn't crash
        assert isinstance(result, bool)


class TestDefaultRenderStorage:
    def test_default_exists(self):
        assert default_render_storage is not None
        assert isinstance(default_render_storage, RenderStorage)
