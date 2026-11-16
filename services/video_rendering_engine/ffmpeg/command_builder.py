"""
Production-grade FFmpeg command builder for clip rendering.

Extends the patterns from video_acquisition's FFmpegCommandBuilder
with render-specific capabilities: filter_complex graphs, subtitle
burning, multi-stream handling, and encoder abstraction.

Future:
  - GPU encoder strategy (NVENC, VAAPI, CUDA)
  - Distributed rendering support (segment + concat)
  - Hardware pixel format negotiation
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any, Optional

from services.video_rendering_engine.contracts.export_profile import (
    ExportProfile,
)
from services.video_rendering_engine.ffmpeg.filter_graph import (
    FilterGraph,
    ScaleFilter,
    CropFilter,
    RawFilter,
    SubtitlesFilter,
    NullFilter,
)


class SubtitleBurnMode(str, Enum):
    """How subtitles are burned into the output."""

    FILTER = "filter"  # via filter_complex subtitles filter
    COPY = "copy"  # copy subtitle stream (client-side rendering)
    NONE = "none"  # no subtitles


class EncoderSettings:
    """
    Encoder configuration with GPU compatibility preparation.

    Currently supports software encoding (libx264/libx265).
    Future: NVENC, VAAPI, CUDA encoder strategies.

    Architecture:
      - EncoderSelection: (codec, preset, pixel_format, profile, level)
      - RateControl: (mode=cbr/vbr/crf, bitrate, max_bitrate, crf_value)
      - HardwareContext: (device, hwupload/hwdownload, hwaccel)
    """

    def __init__(
        self,
        video_codec: str = "libx264",
        audio_codec: str = "aac",
        preset: str = "fast",
        pixel_format: str = "yuv420p",
        crf: Optional[int] = None,
        video_bitrate: Optional[str] = None,
        max_video_bitrate: Optional[str] = None,
        audio_bitrate: str = "128k",
        audio_sample_rate: int = 44100,
        audio_channels: int = 2,
        profile: Optional[str] = None,
        level: Optional[str] = None,
        hwaccel: Optional[str] = None,
        hwaccel_device: Optional[str] = None,
    ) -> None:
        self.video_codec = video_codec
        self.audio_codec = audio_codec
        self.preset = preset
        self.pixel_format = pixel_format
        self.crf = crf
        self.video_bitrate = video_bitrate
        self.max_video_bitrate = max_video_bitrate
        self.audio_bitrate = audio_bitrate
        self.audio_sample_rate = audio_sample_rate
        self.audio_channels = audio_channels
        self.profile = profile
        self.level = level
        self.hwaccel = hwaccel
        self.hwaccel_device = hwaccel_device

    def to_output_args(self) -> list[str]:
        """Build encoder output argument list."""
        args: list[str] = []
        args.extend(["-c:v", self.video_codec])
        args.extend(["-preset", self.preset])
        if self.crf is not None:
            args.extend(["-crf", str(self.crf)])
        if self.video_bitrate:
            args.extend(["-b:v", self.video_bitrate])
        if self.max_video_bitrate:
            args.extend(["-maxrate", self.max_video_bitrate])
        if self.profile:
            args.extend(["-profile:v", self.profile])
        if self.level:
            args.extend(["-level:v", self.level])
        args.extend(["-pix_fmt", self.pixel_format])
        args.extend(["-c:a", self.audio_codec])
        args.extend(["-b:a", self.audio_bitrate])
        args.extend(["-ar", str(self.audio_sample_rate)])
        args.extend(["-ac", str(self.audio_channels)])
        return args

    @classmethod
    def from_profile(cls, profile: ExportProfile) -> EncoderSettings:
        """Create encoder settings from an export profile."""
        return cls(
            video_codec=profile.codec_settings.video_codec,
            audio_codec=profile.codec_settings.audio_codec,
            preset=profile.codec_settings.preset,
            pixel_format=profile.codec_settings.pixel_format,
            crf=profile.codec_settings.crf,
            video_bitrate=profile.codec_settings.video_bitrate,
            max_video_bitrate=profile.codec_settings.max_video_bitrate,
            audio_bitrate=profile.codec_settings.audio_bitrate,
            audio_sample_rate=profile.codec_settings.audio_sample_rate,
            audio_channels=profile.codec_settings.audio_channels,
            profile=profile.codec_settings.profile,
            level=profile.codec_settings.level,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "video_codec": self.video_codec,
            "audio_codec": self.audio_codec,
            "preset": self.preset,
            "pixel_format": self.pixel_format,
            "crf": self.crf,
            "video_bitrate": self.video_bitrate,
            "max_video_bitrate": self.max_video_bitrate,
            "audio_bitrate": self.audio_bitrate,
            "audio_sample_rate": self.audio_sample_rate,
            "audio_channels": self.audio_channels,
            "profile": self.profile,
            "level": self.level,
            "hwaccel": self.hwaccel,
            "hwaccel_device": self.hwaccel_device,
        }


class RenderCommandBuilder:
    """
    Fluent builder for FFmpeg render commands.

    Combines input selection, filter graphs, encoder settings,
    and output configuration into a complete FFmpeg argument list.

    Usage:
        cmd = (RenderCommandBuilder()
               .input("source.mp4")
               .filter_complex(graph)
               .start_end(10.0, 20.0)
               .fps(30)
               .encoder(encoder_settings)
               .output("clip.mp4")
               .build())
    """

    def __init__(self, ffmpeg_bin: str = "ffmpeg") -> None:
        self._ffmpeg_bin = ffmpeg_bin
        self._args: list[str] = ["-y"]
        self._input_path: Optional[str] = None
        self._output_path: Optional[str] = None
        self._filter_complex: Optional[str] = None
        self._has_filter_complex = False
        self._ss: Optional[float] = None
        self._to: Optional[float] = None
        self._t: Optional[float] = None
        self._fps: Optional[float] = None
        self._no_audio = False
        self._no_video = False
        self._movflags: Optional[str] = None
        self._log_level: Optional[str] = "error"
        self._metadata: dict[str, str] = {}
        self._output_args: list[str] = []
        self._map_args: list[str] = []

    def input(self, path: str | Path) -> RenderCommandBuilder:
        self._input_path = str(path)
        return self

    def start_end(self, start: float, end: float) -> RenderCommandBuilder:
        """
        Set trim start (-ss) and duration (-t).

        FFmpeg orders: -ss <start> -i <input> -t <duration>.
        Uses duration derived from end - start for deterministic seeks.
        """
        self._ss = start
        self._to = end
        self._t = end - start
        return self

    def duration(self, seconds: float) -> RenderCommandBuilder:
        self._t = seconds
        return self

    def seek(self, seconds: float) -> RenderCommandBuilder:
        self._ss = seconds
        return self

    def fps(self, value: float) -> RenderCommandBuilder:
        self._fps = value
        return self

    def filter_complex(self, graph: FilterGraph | str) -> RenderCommandBuilder:
        """
        Set a filter_complex graph.

        Accepts a FilterGraph object or a raw filter string.
        """
        if isinstance(graph, FilterGraph):
            self._filter_complex = graph.build()
        else:
            self._filter_complex = graph
        self._has_filter_complex = True
        return self

    def encoder(self, settings: EncoderSettings | ExportProfile) -> RenderCommandBuilder:
        """
        Set encoder settings from EncoderSettings or ExportProfile.
        """
        if isinstance(settings, ExportProfile):
            encoder = EncoderSettings.from_profile(settings)
        else:
            encoder = settings
        self._output_args = encoder.to_output_args()
        return self

    def output_args(self, args: list[str]) -> RenderCommandBuilder:
        """Add extra output arguments."""
        self._output_args.extend(args)
        return self

    def no_audio(self) -> RenderCommandBuilder:
        self._no_audio = True
        return self

    def no_video(self) -> RenderCommandBuilder:
        self._no_video = True
        return self

    def movflags(self, flags: str = "+faststart") -> RenderCommandBuilder:
        self._movflags = flags
        return self

    def log_level(self, level: str = "error") -> RenderCommandBuilder:
        self._log_level = level
        return self

    def add_metadata(self, key: str, value: str) -> RenderCommandBuilder:
        self._metadata[key] = value
        return self

    def add_map(self, map_spec: str) -> RenderCommandBuilder:
        self._map_args.extend(["-map", map_spec])
        return self

    def output(self, path: str | Path) -> RenderCommandBuilder:
        self._output_path = str(path)
        return self

    def build(self) -> list[str]:
        """
        Build the complete FFmpeg command as a list of arguments.

        Raises RuntimeError if input or output is missing.
        """
        if not self._input_path:
            raise RuntimeError("Input path not set")
        if not self._output_path:
            raise RuntimeError("Output path not set")

        cmd: list[str] = [self._ffmpeg_bin]
        cmd.extend(self._args)  # -y etc

        # Log level right after binary
        if self._log_level:
            cmd.extend(["-loglevel", self._log_level])

        # Seek before input for fast seeking
        if self._ss is not None:
            cmd.extend(["-ss", str(self._ss)])

        # Input
        cmd.extend(["-i", self._input_path])

        # Duration
        if self._t is not None:
            cmd.extend(["-t", str(self._t)])

        # Filter complex
        if self._filter_complex:
            cmd.extend(["-filter_complex", self._filter_complex])

        # Stream maps (default: none = auto-select)
        cmd.extend(self._map_args)

        # No audio / no video
        if self._no_audio:
            cmd.extend(["-an"])
        if self._no_video:
            cmd.extend(["-vn"])

        # FPS via -r before output
        if self._fps is not None:
            cmd.extend(["-r", str(self._fps)])

        # Encoder / output args
        cmd.extend(self._output_args)

        # Metadata
        for k, v in self._metadata.items():
            cmd.extend(["-metadata", f"{k}={v}"])

        # movflags
        if self._movflags:
            cmd.extend(["-movflags", self._movflags])

        # Output
        cmd.append(self._output_path)

        return cmd

    @classmethod
    def for_clip(
        cls,
        source_path: str,
        output_path: str,
        start_time: float,
        end_time: float,
        profile: ExportProfile,
        subtitle_path: Optional[str] = None,
        crop_params: Optional[dict[str, int]] = None,
        ffmpeg_bin: str = "ffmpeg",
        layout: str = "fill",
    ) -> RenderCommandBuilder:
        """
        Convenience factory: build a RenderCommandBuilder for a single clip.

        This is the primary entry point for clip rendering.

        Args:
            source_path: Path to source video.
            output_path: Desired output path.
            start_time: Clip start in seconds.
            end_time: Clip end in seconds.
            profile: Target export profile.
            subtitle_path: Optional ASS/SRT subtitle file path.
            crop_params: Optional crop dict with x, y, width, height.
            ffmpeg_bin: FFmpeg binary path.
            layout: "fill" (aspect-fill crop) or "fit_blur" (whole frame
                over a blurred copy of itself). A crop override always fills.

        Returns:
            Configured RenderCommandBuilder.
        """
        builder = cls(ffmpeg_bin=ffmpeg_bin)

        builder.input(source_path)
        builder.start_end(start_time, end_time)
        builder.encoder(profile)
        builder.fps(profile.fps)

        # Build filter graph. Crop overrides are expressed in source pixels,
        # so they must be applied before scaling to the target frame.
        graph = FilterGraph()

        current_in = ""
        if crop_params:
            cw = max(2, int(crop_params.get("width", profile.width)))
            ch = max(2, int(crop_params.get("height", profile.height)))
            # H.264 requires even dimensions.
            cw -= cw % 2
            ch -= ch % 2
            cx = max(0, int(crop_params.get("x", 0)))
            cy = max(0, int(crop_params.get("y", 0)))
            graph.add_node(
                CropFilter(
                    width=cw, height=ch, x=cx, y=cy,
                ).set_output("source_crop"),
            )
            current_in = "source_crop"

        if layout == "fit_blur" and not crop_params:
            w, h = profile.width, profile.height
            graph.add_node(RawFilter(
                f"split=2[bgsrc][fgsrc];"
                f"[bgsrc]scale={w}:{h}:force_original_aspect_ratio=increase,"
                f"crop={w}:{h},boxblur=20:2[bg];"
                f"[fgsrc]scale={w}:{h}:force_original_aspect_ratio=decrease[fg];"
                f"[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1[centered]"
            ))
            current_in = "centered"
            return cls._finish_clip(builder, graph, current_in, subtitle_path, profile, output_path)

        # Aspect-fill: scale up so both dimensions cover the target, then
        # centre-crop the overflow. This never leaves letterbox bars and
        # never crops beyond the available frame.
        scaled_label = "scaled"
        scale_node = ScaleFilter(
            width=profile.width,
            height=profile.height,
            force_aspect="increase",
        ).set_output(scaled_label)
        if current_in:
            scale_node.set_input(current_in)
        graph.add_node(scale_node)

        crop_out = "centered"
        graph.add_node(
            CropFilter(
                width=profile.width,
                height=profile.height,
                # Offsets are (input - output) / 2. The previous
                # "(output - input) / 2" was negative, FFmpeg clamped it to 0,
                # and every vertical clip showed the LEFT edge of the frame.
                x="(iw-ow)/2",
                y="(ih-oh)/2",
            ).set_input(scaled_label).set_output(crop_out),
        )
        current_in = crop_out
        return cls._finish_clip(builder, graph, current_in, subtitle_path, profile, output_path)

    @staticmethod
    def _finish_clip(
        builder: "RenderCommandBuilder",
        graph: FilterGraph,
        current_in: str,
        subtitle_path: Optional[str],
        profile: ExportProfile,
        output_path: str,
    ) -> "RenderCommandBuilder":
        """Burn subtitles, map video and audio, set the output."""
        if subtitle_path:
            sub_out = "subs"
            graph.add_node(
                SubtitlesFilter(
                    subtitle_path=subtitle_path,
                    original_size=f"{profile.width}x{profile.height}",
                ).set_input(current_in).set_output(sub_out),
            )
            current_in = sub_out

        graph.add_node(NullFilter().set_input(current_in).set_output("v0"))

        builder.filter_complex(graph)
        builder.add_map("[v0]")
        builder.add_map("0:a?")  # best audio stream, if any
        builder.movflags("+faststart")
        builder.output(output_path)

        return builder
