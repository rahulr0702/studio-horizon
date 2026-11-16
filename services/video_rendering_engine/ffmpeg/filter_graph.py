"""
Composable FFmpeg filter graph system.

Provides a typed, composable abstraction over FFmpeg's filter_complex
syntax. Each filter is a FilterNode with typed parameters; a FilterGraph
compiles to a valid filter_complex string.

Future:
  - Named node outputs for multi-stage graphs
  - Conditional filter branches
  - GPU filter support (hwupload, hwdownload)
"""

from __future__ import annotations

from pathlib import Path

from abc import ABC, abstractmethod
from typing import Any, Optional


class FilterNode(ABC):
    """
    Base class for all filter graph nodes.

    Each node represents one FFmpeg filter with:
      - A filter name (e.g. "scale", "crop", "subtitles")
      - Named parameters
      - Input labels (for chaining)
      - An output label (for referencing)

    Future: GPU filter variants (scale_cuda, yadif_cuda, etc.)
    """

    def __init__(self, name: str, **params: Any) -> None:
        self.name = name
        self.params: dict[str, Any] = {}
        for k, v in params.items():
            if v is not None:
                self.params[k] = v
        self.input_label: Optional[str] = None
        self.output_label: Optional[str] = None

    @abstractmethod
    def to_ffmpeg_string(self) -> str:
        """
        Return the FFmpeg filter string for this node.

        E.g. "scale=1080:1920:force_original_aspect_ratio=decrease"
        """

    def set_input(self, label: str) -> FilterNode:
        self.input_label = label
        return self

    def set_output(self, label: str) -> FilterNode:
        self.output_label = label
        return self

    @property
    def filter_ref(self) -> str:
        """Full filter reference for filter_complex: [in]filter[out]"""
        inp = f"[{self.input_label}]" if self.input_label else ""
        outp = f"[{self.output_label}]" if self.output_label else ""
        return f"{inp}{self.to_ffmpeg_string()}{outp}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": type(self).__name__,
            "filter": self.name,
            "params": dict(self.params),
            "input_label": self.input_label,
            "output_label": self.output_label,
        }


class ScaleFilter(FilterNode):
    """
    Scale video to target dimensions.

    Supports width/height, with optional aspect-ratio preservation.
    """

    def __init__(
        self,
        width: int | str = -1,
        height: int | str = -1,
        force_aspect: Optional[str] = "decrease",
        flags: Optional[str] = None,
    ) -> None:
        params: dict[str, Any] = {}
        params["width"] = str(width) if isinstance(width, int) else (width if width else "-1")
        params["height"] = str(height) if isinstance(height, int) else (height if height else "-1")
        if force_aspect:
            params["force_original_aspect_ratio"] = force_aspect
        if flags:
            params["flags"] = flags
        super().__init__("scale", **params)

    def to_ffmpeg_string(self) -> str:
        parts = [self.name]
        parts.append(f"={self.params['width']}:{self.params['height']}")
        if "force_original_aspect_ratio" in self.params:
            parts.append(f":force_original_aspect_ratio={self.params['force_original_aspect_ratio']}")
        if "flags" in self.params:
            parts.append(f":flags={self.params['flags']}")
        return "".join(parts)


class CropFilter(FilterNode):
    """
    Crop a region from the input video.
    """

    def __init__(
        self,
        width: int,
        height: int,
        x: int = 0,
        y: int = 0,
    ) -> None:
        super().__init__("crop", width=width, height=height, x=x, y=y)

    def to_ffmpeg_string(self) -> str:
        return (
            f"crop={self.params['width']}:"
            f"{self.params['height']}:"
            f"{self.params['x']}:"
            f"{self.params['y']}"
        )


# The same OFL font files the browser preview loads (assets/fonts).
BUNDLED_FONTS_DIR = Path(__file__).resolve().parents[3] / "assets" / "fonts"


class SubtitlesFilter(FilterNode):
    """
    Burn subtitles into the video stream.

    Supports ASS subtitle files (best quality, full styling).
    Also supports SRT for basic subtitle burning.

    FFmpeg's filter parser uses ``:`` and ``\\`` as syntax. Subtitle files
    frequently live on Windows paths (``C:\\...``), so the path is normalised
    to forward slashes and filter-special characters are escaped.
    """

    def __init__(
        self,
        subtitle_path: str,
        original_size: Optional[str] = None,
        force_style: Optional[str] = None,
        fontsdir: Optional[str] = str(BUNDLED_FONTS_DIR),
    ) -> None:
        params: dict[str, Any] = {}
        if fontsdir:
            params["fontsdir"] = fontsdir
        params["f"] = "subtitles"
        params["filename"] = subtitle_path
        if original_size:
            params["original_size"] = original_size
        if force_style:
            params["force_style"] = force_style
        super().__init__("subtitles", **params)

    def to_ffmpeg_string(self) -> str:
        parts = [f"subtitles={_format_filter_path(self.params['filename'])}"]
        if "original_size" in self.params:
            parts.append(f":original_size={self.params['original_size']}")
        if "force_style" in self.params:
            parts.append(f":force_style='{self.params['force_style']}'")
        if "fontsdir" in self.params:
            parts.append(f":fontsdir={_format_filter_path(self.params['fontsdir'])}")
        return "".join(parts)


class DrawtextFilter(FilterNode):
    """
    Draw text overlay using FFmpeg drawtext filter.

    Useful for simple text overlays (watermarks, labels).
    For full subtitle support, use SubtitlesFilter with ASS.
    """

    def __init__(
        self,
        text: str,
        font_file: Optional[str] = None,
        font_size: int = 24,
        font_color: str = "white",
        x: str = "(w-text_w)/2",
        y: str = "h-th-20",
        box: bool = False,
        box_color: str = "black@0.5",
        enable: Optional[str] = None,
    ) -> None:
        params: dict[str, Any] = {
            "text": text,
            "font_size": font_size,
            "font_color": font_color,
            "x": x,
            "y": y,
        }
        if font_file:
            params["font_file"] = font_file
        if box:
            params["box"] = 1
            params["box_color"] = box_color
        if enable:
            params["enable"] = enable
        super().__init__("drawtext", **params)

    def to_ffmpeg_string(self) -> str:
        parts = ["drawtext=text='{}'".format(self.params["text"].replace(":", "\\:"))]
        if "font_file" in self.params:
            parts.append(f":font_file={self.params['font_file']}")
        parts.append(f":font_size={self.params['font_size']}")
        parts.append(f":font_color={self.params['font_color']}")
        parts.append(f":x={self.params['x']}")
        parts.append(f":y={self.params['y']}")
        if "box" in self.params:
            parts.append(f":box={self.params['box']}")
            parts.append(f":box_color={self.params['box_color']}")
        if "enable" in self.params:
            parts.append(f":enable='{self.params['enable']}'")
        return "".join(parts)


class ConcatFilter(FilterNode):
    """
    Concatenate multiple video segments.

    Requires n=segment_count and v=1,a=1 for single video+audio.
    """

    def __init__(self, segment_count: int, video_streams: int = 1, audio_streams: int = 1) -> None:
        super().__init__(
            "concat",
            n=segment_count,
            v=video_streams,
            a=audio_streams,
        )

    def to_ffmpeg_string(self) -> str:
        return (
            f"concat=n={self.params['n']}:"
            f"v={self.params['v']}:"
            f"a={self.params['a']}"
        )


class OverlayFilter(FilterNode):
    """
    Overlay one video on top of another.

    Used for watermarking, picture-in-picture, etc.
    """

    def __init__(
        self,
        x: str = "0",
        y: str = "0",
        enable: Optional[str] = None,
    ) -> None:
        params: dict[str, Any] = {"x": x, "y": y}
        if enable:
            params["enable"] = enable
        super().__init__("overlay", **params)

    def to_ffmpeg_string(self) -> str:
        parts = [f"overlay={self.params['x']}:{self.params['y']}"]
        if "enable" in self.params:
            parts.append(f":enable='{self.params['enable']}'")
        return "".join(parts)


class ColorFilter(FilterNode):
    """
    Generate a solid-color frame.

    Useful for background fills, lower-thirds, etc.
    """

    def __init__(
        self,
        color: str = "black",
        size: str = "1920x1080",
        duration: Optional[float] = None,
        rate: float = 30.0,
    ) -> None:
        params: dict[str, Any] = {"color": color, "size": size, "rate": rate}
        if duration is not None:
            params["duration"] = duration
        super().__init__("color", **params)

    def to_ffmpeg_string(self) -> str:
        parts = [f"color=c={self.params['color']}:s={self.params['size']}:r={self.params['rate']}"]
        if "duration" in self.params:
            parts.append(f":d={self.params['duration']}")
        return "".join(parts)


class NullFilter(FilterNode):
    """
    Pass-through node. Does nothing but link inputs/outputs.

    Useful as a no-op in filter graphs for conditional branching.
    """

    def __init__(self) -> None:
        super().__init__("null")

    def to_ffmpeg_string(self) -> str:
        return "null"


def _format_filter_path(path: str) -> str:
    """Format a filesystem path for FFmpeg's filter option parser.

    Simple relative filenames (``subs.ass``) are emitted verbatim so they stay
    readable and match FFmpeg's usual examples. Paths containing spaces,
    drive letters, separators, or other filter-special characters are
    normalised to forward slashes, escaped, and single-quoted.
    """
    raw = str(path)
    normalised = raw.replace("\\", "/")
    needs_quoting = any(
        char in raw for char in ("\\", ":", "'", ",", "[", "]", ";", " ")
    )
    if not needs_quoting:
        return normalised
    for char in (":", "'", ",", "[", "]", ";"):
        normalised = normalised.replace(char, "\\" + char)
    return f"'{normalised}'"


class RawFilter(FilterNode):
    """A literal filter chain with its own [labels] (e.g. split/overlay)."""

    def __init__(self, chain: str) -> None:
        super().__init__("raw")
        self.chain = chain

    def to_ffmpeg_string(self) -> str:
        return self.chain

    @property
    def filter_ref(self) -> str:
        return self.chain


class FilterGraph:
    """
    Composable filter graph that compiles to an FFmpeg filter_complex string.

    Manages a sequence of FilterNode instances and their interconnections
    via labelled inputs and outputs.

    Usage:
        graph = FilterGraph()
        graph.add_node(ScaleFilter(1080, 1920, output_label="scaled"))
        graph.add_node(CropFilter(720, 1280, 0, 0, input_label="scaled"))
        filter_string = graph.build()  # "[scaled]scale=1080:1920[scaled];[scaled]crop=720:1280:0:0"
    """

    def __init__(self) -> None:
        self.nodes: list[FilterNode] = []

    def add_node(self, node: FilterNode) -> FilterNode:
        self.nodes.append(node)
        return node

    def build(self) -> str:
        """
        Compile all nodes into a filter_complex string.

        Each node's filter_ref is joined with ';'.
        Empty string if no nodes.
        """
        if not self.nodes:
            return ""
        return ";".join(node.filter_ref for node in self.nodes)

    def to_dict(self) -> list[dict[str, Any]]:
        return [node.to_dict() for node in self.nodes]

    @classmethod
    def vertical_clip_pipeline(
        cls,
        target_width: int = 1080,
        target_height: int = 1920,
        subtitle_path: Optional[str] = None,
    ) -> FilterGraph:
        """
        Build a standard vertical clip pipeline.

        Pipeline:
          1. Scale to fit within target dimensions (preserving aspect)
          2. Center crop to exact target dimensions
          3. (Optional) Burn subtitles
        """
        graph = cls()

        scale_out = "scaled"
        graph.add_node(
            ScaleFilter(
                width=target_width,
                height=target_height,
                force_aspect="increase",
            ).set_output(scale_out),
        )

        crop_out = "cropped"
        graph.add_node(
            CropFilter(
                width=target_width,
                height=target_height,
                x="(iw-ow)/2",  # centred: (input - output) / 2
                y="(ih-oh)/2",
            ).set_input(scale_out).set_output(crop_out),
        )

        if subtitle_path:
            graph.add_node(
                SubtitlesFilter(
                    subtitle_path=subtitle_path,
                    original_size=f"{target_width}x{target_height}",
                ).set_input(crop_out).set_output("subs"),
            )

        return graph

    def __len__(self) -> int:
        return len(self.nodes)
