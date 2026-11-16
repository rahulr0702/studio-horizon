"""
Delivery packager — per-clip asset generation and packaging.

Produces a complete delivery tree for each rendered clip:

  exports/clips/{video_id}/
    clip_NNN/
      clip_NNN.mp4         (rendered video, copied from output dir)
      clip_NNN.srt          (SubRip subtitle file)
      clip_NNN.vtt          (WebVTT subtitle file)
      clip_NNN.jpg          (best-frame thumbnail)
      metadata.json         (clip metadata for CMS/API ingestion)

This enables creators to:
  - Drag-and-drop individual clips into editing timelines
  - Upload subtitles separately (YT auto-captions, TikTok captions)
  - Use thumbnails for social media cards, story previews
  - Programmatically ingest via the metadata JSON
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Any, Optional

from infrastructure.config import default_infra_config as cfg
from infrastructure.observability.storage_logger import (
    default_storage_logger,
)
from services.video_rendering_engine.export.thumbnail_scorer import (
    ThumbnailScorer,
)


class DeliveryPackager:
    """
    Package a rendered clip with its subtitles, thumbnail, and metadata.
    """

    def __init__(
        self,
        thumbnail_scorer: Optional[ThumbnailScorer] = None,
    ) -> None:
        self._scorer = thumbnail_scorer or ThumbnailScorer()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def package_clip(
        self,
        video_id: str,
        clip_id: str,
        rank: int,
        source_path: str,
        rendered_path: str,
        subtitle_path: Optional[str] = None,
        start_time: float = 0.0,
        end_time: float = 0.0,
        transcript_excerpt: str = "",
        output_dir: Optional[Path] = None,
    ) -> dict[str, Any]:
        """
        Generate the full delivery tree for one clip.

        Returns a manifest dict with paths to all generated assets.
        """
        output_dir = output_dir or (
            cfg.EXPORT_DIR / "clips" / video_id / f"clip_{rank:03d}"
        )
        output_dir.mkdir(parents=True, exist_ok=True)

        manifest: dict[str, Any] = {
            "video_id": video_id,
            "clip_id": clip_id,
            "rank": rank,
            "assets": {},
        }

        # 1. Copy rendered video
        vid_dest = output_dir / f"clip_{rank:03d}.mp4"
        if Path(rendered_path).exists():
            shutil.copy2(rendered_path, str(vid_dest))
            manifest["assets"]["video"] = str(vid_dest)
            manifest["video_size_bytes"] = vid_dest.stat().st_size

        # 2. Convert ASS to SRT + VTT if subtitle exists
        if subtitle_path and Path(subtitle_path).exists():
            srt_path = output_dir / f"clip_{rank:03d}.srt"
            vtt_path = output_dir / f"clip_{rank:03d}.vtt"
            self._convert_ass_to_srt_vtt(subtitle_path, srt_path, vtt_path)
            manifest["assets"]["subtitle_srt"] = str(srt_path) if srt_path.exists() else None
            manifest["assets"]["subtitle_vtt"] = str(vtt_path) if vtt_path.exists() else None

        # 3. Generate thumbnail
        thumb_path = output_dir / f"clip_{rank:03d}.jpg"
        thumb_ok = self._generate_thumbnail(
            source_path=source_path,
            output_path=str(thumb_path),
            start_time=start_time,
            end_time=end_time,
        )
        if thumb_ok:
            manifest["assets"]["thumbnail"] = str(thumb_path)
            manifest["thumbnail_size_bytes"] = thumb_path.stat().st_size

        # 4. Write metadata JSON
        meta = self._build_metadata(
            video_id=video_id,
            clip_id=clip_id,
            rank=rank,
            start_time=start_time,
            end_time=end_time,
            transcript_excerpt=transcript_excerpt,
            manifest=manifest,
        )
        meta_path = output_dir / "metadata.json"
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        manifest["assets"]["metadata"] = str(meta_path)

        default_storage_logger.info(
            "Delivery package created",
            extra={
                "clip_id": clip_id,
                "rank": rank,
                "output_dir": str(output_dir),
                "assets": list(manifest["assets"].keys()),
            },
        )

        return manifest

    # ------------------------------------------------------------------
    # Subtitle conversion
    # ------------------------------------------------------------------

    @staticmethod
    def _convert_ass_to_srt_vtt(
        ass_path: str | Path,
        srt_path: str | Path,
        vtt_path: str | Path,
    ) -> None:
        """
        Convert ASS subtitle file to SRT and VTT using ffmpeg.
        """
        ass_str = str(ass_path)
        for out_path, fmt in [(srt_path, "srt"), (vtt_path, "vtt")]:
            import subprocess as _sp

            try:
                _sp.run(
                    ["ffmpeg", "-y", "-i", ass_str, str(out_path)],
                    capture_output=True, timeout=15,
                )
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Thumbnail generation
    # ------------------------------------------------------------------

    def _generate_thumbnail(
        self,
        source_path: str,
        output_path: str,
        start_time: float,
        end_time: float,
    ) -> bool:
        """Select best frame and extract as JPEG thumbnail."""
        best_frame, best_score, best_ts = self._scorer.select_best_frame(
            source_path, start_time, end_time,
        )

        if best_score <= 0 or best_ts <= 0:
            best_ts = (start_time + end_time) / 2

        return self._scorer.extract_frame(
            source_path, output_path, timestamp=best_ts,
        )

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    @staticmethod
    def _build_metadata(
        video_id: str,
        clip_id: str,
        rank: int,
        start_time: float,
        end_time: float,
        transcript_excerpt: str = "",
        manifest: Optional[dict] = None,
    ) -> dict[str, Any]:
        """Build the metadata JSON dict for a clip."""
        return {
            "schema_version": "1.0",
            "video_id": video_id,
            "clip_id": clip_id,
            "rank": rank,
            "timing": {
                "start_seconds": start_time,
                "end_seconds": end_time,
                "duration_seconds": end_time - start_time,
            },
            "transcript_excerpt": transcript_excerpt[:500] if transcript_excerpt else "",
            "assets": (manifest or {}).get("assets", {}),
            "generated_at": _now_iso(),
        }


def _now_iso() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()
