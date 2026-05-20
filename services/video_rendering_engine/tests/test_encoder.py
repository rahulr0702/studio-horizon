"""
Tests for encoder abstraction and selection.
"""

from __future__ import annotations

from services.video_rendering_engine.rendering.encoder import (
    EncoderAbstraction,
    EncoderSelection,
    EncoderCapability,
    RateControl,
    HardwareContext,
    default_encoder,
)
from services.video_rendering_engine.contracts.export_profile import (
    ExportProfile,
    TIKTOK_PROFILE,
)


class TestEncoderCapability:
    def test_enum_values(self):
        assert EncoderCapability.SOFTWARE.value == "software"
        assert EncoderCapability.NVENC.value == "nvenc"
        assert EncoderCapability.CUDA.value == "cuda"


class TestRateControl:
    def test_crf_mode(self):
        rc = RateControl(mode="crf", crf=18)
        args = rc.to_ffmpeg_args()
        assert "-crf" in args
        assert "18" in args

    def test_cbr_mode(self):
        rc = RateControl(mode="cbr", bitrate="6M")
        args = rc.to_ffmpeg_args()
        assert "-b:v" in args
        assert "-minrate" in args
        assert "-bufsize" in args

    def test_vbr_mode(self):
        rc = RateControl(mode="vbr", bitrate="8M", max_bitrate="12M")
        args = rc.to_ffmpeg_args()
        assert "-b:v" in args
        assert "-maxrate" in args


class TestHardwareContext:
    def test_disabled(self):
        hw = HardwareContext()
        assert hw.to_ffmpeg_args() == []

    def test_enabled(self):
        hw = HardwareContext(
            enabled=True, hwaccel="cuda",
            hwaccel_output_format="cuda",
        )
        args = hw.to_ffmpeg_args()
        assert "-hwaccel" in args
        assert "cuda" in args


class TestEncoderSelection:
    def test_software_defaults(self):
        sel = EncoderSelection()
        assert sel.capability == EncoderCapability.SOFTWARE
        assert sel.video_codec == "libx264"

    def test_to_ffmpeg_args(self):
        sel = EncoderSelection(
            video_codec="libx264",
            rate_control=RateControl(crf=18, mode="crf"),
        )
        args = sel.to_ffmpeg_args()
        assert "-c:v" in args
        assert "libx264" in args
        assert "-preset" in args
        assert "-crf" in args

    def test_nvenc_selection(self):
        sel = EncoderSelection(
            capability=EncoderCapability.NVENC,
            video_codec="h264_nvenc",
            rate_control=RateControl(bitrate="8M", mode="vbr"),
        )
        args = sel.to_ffmpeg_args()
        assert "h264_nvenc" in args

    def test_to_dict(self):
        sel = EncoderSelection()
        d = sel.to_dict()
        assert d["capability"] == "software"
        assert "video_codec" in d


class TestEncoderAbstraction:
    def test_create_software_h264(self):
        enc = EncoderAbstraction()
        sel = enc.create_encoder(
            capability=EncoderCapability.SOFTWARE,
            h264=True,
            crf=18,
        )
        assert sel.video_codec == "libx264"
        assert sel.rate_control.crf == 18

    def test_create_software_h265(self):
        enc = EncoderAbstraction()
        sel = enc.create_encoder(
            capability=EncoderCapability.SOFTWARE,
            h264=False,
            bitrate="8M",
        )
        assert sel.video_codec == "libx265"
        assert sel.rate_control.bitrate == "8M"

    def test_create_nvenc(self):
        enc = EncoderAbstraction()
        sel = enc.create_encoder(capability=EncoderCapability.NVENC)
        assert sel.video_codec == "h264_nvenc"

    def test_from_profile(self):
        enc = EncoderAbstraction()
        sel = enc.from_profile(TIKTOK_PROFILE)
        assert sel.video_codec == "libx264"
        assert sel.rate_control.bitrate == "6M"
        assert sel.pixel_format == "yuv420p"

    def test_probe_capabilities_returns_dict(self):
        enc = EncoderAbstraction()
        caps = enc.probe_capabilities()
        assert isinstance(caps, dict)
        assert "software" in caps


class TestDefaultEncoder:
    def test_default_encoder_exists(self):
        assert default_encoder is not None
        assert isinstance(default_encoder, EncoderAbstraction)
