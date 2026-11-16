"""Quality gate for every exported clip.

Hard checks reject the clip with an actionable message; soft checks are
warnings shown to the creator. Measured with FFmpeg/FFprobe on the actual MP4
plus the transcript and caption layout; nothing here is a learned score.
The report is a sidecar file (``<clip>.mp4.quality.json``) so it never races
with caption edits stored on the clip record.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any, Iterable, Optional

AV_TOLERANCE_S = 0.15
DURATION_TOLERANCE_S = 0.5


def sidecar_path(output_path: str | Path) -> Path:
    return Path(f"{output_path}.quality.json")


def read_report(output_path: Optional[str]) -> Optional[dict]:
    if not output_path:
        return None
    try:
        return json.loads(sidecar_path(output_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _probe(path: Path, ffprobe: str) -> dict:
    raw = subprocess.run([ffprobe, "-v", "error", "-show_entries", "stream=codec_type,width,height,duration",
                          "-of", "json", str(path)], capture_output=True, text=True, timeout=60).stdout
    return {s["codec_type"]: s for s in json.loads(raw or "{}").get("streams", [])}


def _detect(path: Path, ffmpeg: str) -> tuple[float, float]:
    """Seconds of black video and of frozen video in the clip."""
    err = subprocess.run([ffmpeg, "-v", "info", "-i", str(path), "-vf",
                          "blackdetect=d=0.5:pix_th=0.10,freezedetect=n=0.003:d=2", "-an", "-f", "null", "-"],
                         capture_output=True, text=True, timeout=300).stderr
    black = sum(float(m) for m in re.findall(r"black_duration:\s*([\d.]+)", err))
    frozen = sum(float(m) for m in re.findall(r"freeze_duration:\s*([\d.]+)", err))
    return black, frozen


def inspect_render(
    output_path: str,
    *,
    width: int,
    height: int,
    clip_start: float,
    clip_end: float,
    words: Iterable[Any] = (),
    captions_expected: bool = False,
    caption_lines_y: Iterable[float] = (),
    safe_bottom: Optional[float] = None,
    layout: Optional[str] = None,
    framing: Optional[dict] = None,
    ffmpeg: str = "ffmpeg",
    ffprobe: str = "ffprobe",
) -> dict:
    path = Path(output_path)
    checks: list[dict] = []

    def check(name: str, ok: bool, severity: str, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "severity": severity, "detail": detail})

    streams = _probe(path, ffprobe)
    video, audio = streams.get("video"), streams.get("audio")
    check("video stream", video is not None, "error", "The MP4 has no video stream; re-render the clip.")
    if video:
        check("aspect ratio", (int(video.get("width", 0)), int(video.get("height", 0))) == (width, height), "error",
              f"Frame is {video.get('width')}x{video.get('height')}, expected {width}x{height}.")
        expected = clip_end - clip_start
        actual = float(video.get("duration") or 0)
        check("duration", abs(actual - expected) <= DURATION_TOLERANCE_S, "error",
              f"Video is {actual:.2f}s; the clip should be {expected:.2f}s.")
    if audio and video:
        gap = abs(float(video.get("duration") or 0) - float(audio.get("duration") or 0))
        check("audio-video sync", gap <= AV_TOLERANCE_S, "error",
              f"Audio and video lengths differ by {gap:.2f}s; re-render to resync.")
    check("audio present", audio is not None, "warning", "No audio track in the export.")

    spoken = [w for w in words if clip_start - 1 <= w.start <= clip_end + 1]
    cut = [w.word for w in spoken if w.start + 0.05 < clip_start < w.end - 0.05 or w.start + 0.05 < clip_end < w.end - 0.05]
    check("natural boundaries", not cut, "warning",
          f"The clip cuts through the word(s) {', '.join(repr(c) for c in cut)}; trim to a word edge." if cut else "Starts and ends between words.")
    if captions_expected:
        inside = [w for w in spoken if clip_start <= w.start < clip_end]
        check("captions present", bool(inside), "warning", "Speech is present but no caption words were found.")
    ys = list(caption_lines_y)
    if ys and safe_bottom is not None:
        check("caption safe zone", max(ys) <= safe_bottom + 1e-6, "warning",
              "Captions sit under the platform's on-screen buttons; move them up.")

    if video:
        black, frozen = _detect(path, ffmpeg)
        duration = max(0.01, float(video.get("duration") or 0.01))
        check("black frames", black / duration < 0.2, "warning", f"{black:.1f}s of black video.")
        check("frozen frames", frozen / duration < 0.5, "warning", f"{frozen:.1f}s of frozen video (static slides are fine).")

    report = {"passed": all(c["ok"] for c in checks if c["severity"] == "error"), "checks": checks, "layout": layout,
              "framing": framing}
    sidecar_path(path).write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def failure_message(report: dict) -> str:
    return "Quality check failed: " + " ".join(c["detail"] for c in report["checks"] if c["severity"] == "error" and not c["ok"])
