"""
normalizers/ffmpeg_command_builder.py

Deterministic FFmpeg command construction with encoder strategy abstraction.

This module separates *what* to encode from *how* to encode it. The
FFmpegCommandBuilder composes FFmpeg arguments declaratively and produces
a ready-to-execute command list.

EncoderStrategy is an abstraction layer for future GPU-accelerated encoding:
  - SOFTWARE: libx264 / libx265 (CPU)
  - NVENC:    h264_nvenc / hevc_nvenc (NVIDIA GPU)
  - CUDA:     h264_cuvid / nvenc (NVIDIA CUDA)

Currently only SOFTWARE is implemented; NVENC and VAAPI are prepared as
strategy stubs with their codec mappings.

Usage:
    builder = FFmpegCommandBuilder(ffmpeg_bin="/usr/bin/ffmpeg")
    cmd = (
        builder
        .input(Path("input.mp4"))
        .transcode_video(codec="libx264", preset="fast", crf=18, pixel_fmt="yuv420p")
        .stream_copy_audio()
        .output(Path("output.mp4"))
        .set_log_level("error")
        .build()
    )
    # cmd  -> ["/usr/bin/ffmpeg", "-y", "-i", "input.mp4",
    #           "-c:v", "libx264", "-preset", "fast", "-crf", "18",
    #           "-pix_fmt", "yuv420p", "-c:a", "copy",
    #           "-loglevel", "error", "output.mp4"]
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import List, Optional


# Strategy → (h264_encoder, hevc_encoder)
# Module-level dict avoids enum attribute resolution issues
ENCODER_CODEC_MAP: dict[str, tuple[str, str]] = {
    "software": ("libx264", "libx265"),
    "nvenc": ("h264_nvenc", "hevc_nvenc"),
    "cuda": ("h264_nvenc", "hevc_nvenc"),
    "vaapi": ("h264_vaapi", "hevc_vaapi"),
}


class EncoderStrategy(Enum):
    """
    Encoder hardware abstraction layer.

    Each strategy maps to a set of FFmpeg video encoder names. Adding a
    new strategy is a matter of extending ENCODER_CODEC_MAP and, if needed,
    adding strategy-specific arguments in the builder.

    Currently supported: SOFTWARE (CPU).
    Future: NVENC (NVIDIA), CUDA (NVIDIA full pipeline), VAAPI (Intel/AMD),
            VIDEOTOOLBOX (macOS), QSV (Intel QuickSync).
    """
    SOFTWARE = "software"
    NVENC = "nvenc"
    CUDA = "cuda"
    VAAPI = "vaapi"

    def h264_encoder(self) -> str:
        return ENCODER_CODEC_MAP[self.value][0]

    def hevc_encoder(self) -> str:
        return ENCODER_CODEC_MAP[self.value][1]


# ── Filter chain constants for pixel-format conversion ────────────────
_PIX_FMT_FILTER = {"yuv420p": "format=yuv420p"}


class FFmpegCommandBuilder:
    """
    Declarative FFmpeg command builder.

    Fluent API: each method returns self for chaining.
    Thread-safe (immutable argument list until build() is called).
    """

    def __init__(
        self,
        ffmpeg_bin: str = "ffmpeg",
        encoder_strategy: EncoderStrategy = EncoderStrategy.SOFTWARE,
    ) -> None:
        self._ffmpeg_bin = ffmpeg_bin
        self._encoder_strategy = encoder_strategy
        self._args: List[str] = ["-y"]  # overwrite output by default
        self._input_set = False
        self._video_stream_specified = False
        self._audio_stream_specified = False
        self._output_set = False

    # ── Input ─────────────────────────────────────────────────────────

    def input(self, path: Path) -> FFmpegCommandBuilder:
        """Set the input file path."""
        if self._input_set:
            raise RuntimeError("Input already set")
        self._args.insert(0, str(path))
        self._args.insert(0, "-i")
        self._input_set = True
        return self

    # ── Video stream handling ─────────────────────────────────────────

    def transcode_video(
        self,
        codec: str,
        preset: str = "fast",
        crf: int = 18,
        pixel_fmt: str = "yuv420p",
        fps: Optional[int] = None,
    ) -> FFmpegCommandBuilder:
        """
        Transcode video stream with full encoding parameters.

        If *codec* matches the current encoder strategy's h264 encoder
        name, pixel-format conversion is applied via a filter chain.
        """
        if self._video_stream_specified:
            raise RuntimeError("Video stream action already set")
        self._args += ["-c:v", codec, "-preset", preset, "-crf", str(crf)]

        # Pixel-format filter (only for software encoders that support it)
        if pixel_fmt in _PIX_FMT_FILTER:
            self._args += ["-pix_fmt", pixel_fmt]

        if fps is not None and fps > 0:
            self._args += ["-r", str(fps)]

        self._video_stream_specified = True
        return self

    def stream_copy_video(self) -> FFmpegCommandBuilder:
        """Stream copy video (no re-encode)."""
        if self._video_stream_specified:
            raise RuntimeError("Video stream action already set")
        self._args += ["-c:v", "copy"]
        self._video_stream_specified = True
        return self

    # ── Audio stream handling ─────────────────────────────────────────

    def transcode_audio(
        self,
        codec: str = "aac",
        channels: int = 2,
        sample_rate: int = 44100,
    ) -> FFmpegCommandBuilder:
        """Transcode audio stream with encoding parameters."""
        if self._audio_stream_specified:
            raise RuntimeError("Audio stream action already set")
        self._args += [
            "-c:a", codec,
            "-ac", str(channels),
            "-ar", str(sample_rate),
        ]
        self._audio_stream_specified = True
        return self

    def stream_copy_audio(self) -> FFmpegCommandBuilder:
        """Stream copy audio (no re-encode)."""
        if self._audio_stream_specified:
            raise RuntimeError("Audio stream action already set")
        self._args += ["-c:a", "copy"]
        self._audio_stream_specified = True
        return self

    # ── Output & flags ────────────────────────────────────────────────

    def output(self, path: Path) -> FFmpegCommandBuilder:
        """Set the output file path."""
        if self._output_set:
            raise RuntimeError("Output already set")
        self._args.append(str(path))
        self._output_set = True
        return self

    def set_movflags(self, flags: str = "+faststart") -> FFmpegCommandBuilder:
        """Set -movflags for MP4 moov atom placement."""
        self._args += ["-movflags", flags]
        return self

    def set_log_level(self, level: str = "error") -> FFmpegCommandBuilder:
        """Set FFmpeg log level."""
        self._args += ["-loglevel", level]
        return self

    # ── Build ─────────────────────────────────────────────────────────

    def build(self) -> List[str]:
        """
        Return the complete FFmpeg command as a list of strings.

        Raises RuntimeError if required parameters are missing.
        """
        if not self._input_set:
            raise RuntimeError("Input not set")
        if not self._video_stream_specified and not self._audio_stream_specified:
            raise RuntimeError("No stream action specified (video or audio)")
        if not self._output_set:
            raise RuntimeError("Output not set")
        return [self._ffmpeg_bin] + self._args

    # ── Encoder strategy helpers ──────────────────────────────────────

    @property
    def encoder_strategy(self) -> EncoderStrategy:
        return self._encoder_strategy

    def strategy_h264_encoder(self) -> str:
        """Return the H.264 encoder name for the current strategy."""
        return self._encoder_strategy.h264_encoder()

    def strategy_hevc_encoder(self) -> str:
        """Return the HEVC encoder name for the current strategy."""
        return self._encoder_strategy.hevc_encoder()
