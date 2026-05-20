"""
Tests for EditableClip contracts and serialization.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from services.video_rendering_engine.contracts.editable_clip import (
    EditableClip,
    CropOverride,
    SubtitleOverride,
    ExportOverride,
    ClipEditMetadata,
)


class TestEditableClip:
    def test_create_from_params(self):
        clip = EditableClip(
            clip_id="clip_test_001",
            video_id="vid_abc123",
            start_time=10.0,
            end_time=20.0,
            transcript_excerpt="Hello world",
        )
        assert clip.clip_id == "clip_test_001"
        assert clip.video_id == "vid_abc123"
        assert clip.start_time == 10.0
        assert clip.end_time == 20.0
        assert clip.duration == 10.0
        assert clip.transcript_excerpt == "Hello world"

    def test_end_must_exceed_start(self):
        with pytest.raises(ValidationError):
            EditableClip(
                clip_id="bad",
                video_id="v",
                start_time=20.0,
                end_time=10.0,
            )

    def test_from_clip_candidate_factory(self):
        clip = EditableClip.from_clip_candidate(
            clip_id="cc_001",
            video_id="vid_xyz",
            start_time=5.0,
            end_time=15.0,
            transcript_excerpt="Some text",
            engagement_score=0.85,
            reasons=["high_energy", "hook"],
            rank=1,
        )
        assert clip.clip_id == "cc_001"
        assert clip.original_start_time == 5.0
        assert clip.original_end_time == 15.0
        assert clip.original_engagement_score == 0.85
        assert clip.reasons == ["high_energy", "hook"]
        assert clip.rank == 1
        assert clip.source_clip_id == "cc_001"
        assert clip.is_ai_generated

    def test_has_edits_returns_false_for_unmodified(self):
        clip = EditableClip.from_clip_candidate(
            clip_id="cc_002", video_id="v", start_time=0.0, end_time=5.0,
        )
        assert not clip.has_edits

    def test_apply_crop_marks_edited(self):
        clip = EditableClip.from_clip_candidate(
            clip_id="cc_003", video_id="v", start_time=0.0, end_time=5.0,
        )
        crop = CropOverride(x=10, y=20, width=500, height=800)
        clip.apply_crop(crop)
        assert clip.has_edits
        assert clip.edit_metadata.manually_edited
        assert clip.edit_metadata.edit_count == 1
        assert clip.crop_overrides == crop

    def test_apply_subtitle_override(self):
        clip = EditableClip.from_clip_candidate(
            clip_id="cc_004", video_id="v", start_time=0.0, end_time=5.0,
        )
        sub = SubtitleOverride(text="Custom text", font_size_override=64)
        clip.apply_subtitle(sub)
        assert clip.subtitle_overrides == sub
        assert clip.edit_metadata.edit_count == 1

    def test_adjust_timing(self):
        clip = EditableClip.from_clip_candidate(
            clip_id="cc_005", video_id="v", start_time=0.0, end_time=5.0,
        )
        clip.adjust_timing(2.0, 4.0)
        assert clip.start_time == 2.0
        assert clip.end_time == 4.0
        assert clip.edit_metadata.edit_count == 1

    def test_mark_rendered(self):
        clip = EditableClip.from_clip_candidate(
            clip_id="cc_006", video_id="v", start_time=0.0, end_time=5.0,
        )
        clip.mark_rendered()
        assert clip.edit_metadata.render_count == 1
        assert clip.edit_metadata.last_rendered_at is not None

    def test_to_dict_serializable(self):
        clip = EditableClip.from_clip_candidate(
            clip_id="cc_007", video_id="v", start_time=0.0, end_time=5.0,
        )
        d = clip.to_dict()
        assert d["clip_id"] == "cc_007"
        assert d["video_id"] == "v"
        assert d["start_time"] == 0.0
        assert d["end_time"] == 5.0
        assert "render_settings" in d
        assert "edit_metadata" in d


class TestCropOverride:
    def test_valid_crop(self):
        crop = CropOverride(x=100, y=50, width=720, height=1280)
        assert crop.to_ffmpeg_crop() == "crop=720:1280:100:50"

    def test_invalid_dimensions(self):
        with pytest.raises(ValidationError):
            CropOverride(x=0, y=0, width=0, height=1280)


class TestSubtitleOverride:
    def test_defaults(self):
        sub = SubtitleOverride()
        assert sub.text is None
        assert sub.style_name is None
        assert sub.vertical_offset == 0

    def test_with_values(self):
        sub = SubtitleOverride(
            text="Override", style_name="tiktok",
            vertical_offset=-20, font_size_override=56,
        )
        assert sub.text == "Override"
        assert sub.font_size_override == 56


class TestExportOverride:
    def test_defaults(self):
        eo = ExportOverride()
        assert eo.profile_name is None

    def test_with_values(self):
        eo = ExportOverride(
            profile_name="tiktok",
            resolution_override="1080x1920",
            bitrate_override="6M",
        )
        assert eo.profile_name == "tiktok"
        assert eo.bitrate_override == "6M"


class TestClipEditMetadata:
    def test_defaults(self):
        m = ClipEditMetadata()
        assert m.created_from_detection
        assert not m.manually_edited
        assert m.edit_count == 0
        assert m.version == 1

    def test_mark_edited(self):
        m = ClipEditMetadata()
        m.mark_edited()
        assert m.manually_edited
        assert m.edit_count == 1
        assert m.version == 2
