"""
normalizers/normalization_pipeline.py

Intelligent adaptive normalization orchestration.

Workflow:
  1. detect_profile()  — ffprobe-based media analysis
  2. decide()          — choose stream-copy vs selective-transcode vs full-transcode
  3. build_command()   — deterministic FFmpeg command via FFmpegCommandBuilder
  4. execute()         — subprocess run with timing, error handling, atomic write

This replaces the flat normalise_media() logic with a modular pipeline
that can be extended for distributed workers (each stage is a discrete,
serialisable decision).
"""

from __future__ import annotations

import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from ..config import AcquisitionConfig, default_config
from ..exceptions.acquisition_errors import FFmpegError, NormalizationError
from ..logging_config import get_logger
from .ffmpeg_command_builder import FFmpegCommandBuilder
from .profile_detector import MediaProfile, detect_profile

logger = get_logger("normalizers.pipeline")


# ── Decision model ─────────────────────────────────────────────────────

@dataclass
class NormalizationDecision:
    """
    Structured decision record produced by the pipeline.

    Stored and logged so that operators and telemetry can inspect *why*
    a particular normalization strategy was chosen.
    """
    should_normalize: bool
    video_action: str          # "transcode" | "stream_copy" | "bypass"
    audio_action: str          # "transcode" | "stream_copy" | "bypass"
    needs_remux: bool
    decision_reason: str
    profile: MediaProfile


@dataclass
class PipelineTiming:
    """Per-stage timing measurements."""
    profile_detect_ms: float = 0.0
    command_build_ms: float = 0.0
    ffmpeg_execution_ms: float = 0.0
    file_operations_ms: float = 0.0

    @property
    def total_ms(self) -> float:
        return (
            self.profile_detect_ms
            + self.command_build_ms
            + self.ffmpeg_execution_ms
            + self.file_operations_ms
        )


@dataclass
class PipelineResult:
    """Rich result from the normalization pipeline."""
    was_required: bool
    output_path: Path
    decision: NormalizationDecision
    timing: PipelineTiming
    ffmpeg_command: List[str]
    error: Optional[str] = None


# ── Pipeline ───────────────────────────────────────────────────────────

class NormalizationPipeline:
    """
    Production-grade normalization orchestrator.

    Call run() to process a single media file. Each stage is independently
    measurable for observability.

    Thread-safe: no mutable shared state across invocations.
    """

    def __init__(self, config: AcquisitionConfig = default_config) -> None:
        self._config = config
        self._ffmpeg_bin = config.FFMPEG_BINARY
        self._ffprobe_bin = config.FFPROBE_BINARY

    def run(
        self,
        input_path: Path,
        output_path: Path,
        force: bool = False,
    ) -> PipelineResult:
        """
        Execute the full normalization pipeline.

        Args:
            input_path:  Source media file.
            output_path: Destination for the normalised/processed file.
            force:       If True, always re-encode (skip compliance checks).

        Returns:
            PipelineResult with decision, timing, and output path.
        """
        timing = PipelineTiming()

        # ── Stage 1: Profile Detection ───────────────────────────────
        t0 = time.monotonic()
        profile = detect_profile(input_path, self._config, self._ffprobe_bin)
        timing.profile_detect_ms = (time.monotonic() - t0) * 1000

        # ── Stage 2: Decision ─────────────────────────────────────────
        t0 = time.monotonic()
        decision = self._decide(profile, force)
        timing.command_build_ms = (time.monotonic() - t0) * 1000

        if not decision.should_normalize:
            logger.info(
                f"Normalisation not required, using original: {input_path.name}",
                extra={"stage": "normalise", "decision": decision.decision_reason},
            )
            if input_path.resolve() != output_path.resolve():
                t1 = time.monotonic()
                output_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(str(input_path), str(output_path))
                timing.file_operations_ms = (time.monotonic() - t1) * 1000

            return PipelineResult(
                was_required=False,
                output_path=output_path,
                decision=decision,
                timing=timing,
                ffmpeg_command=[],
            )

        # ── Stage 3: Command Building ────────────────────────────────
        t0 = time.monotonic()
        builder = self._build_command(profile, decision, input_path, output_path)
        cmd = builder.build()
        timing.command_build_ms += (time.monotonic() - t0) * 1000

        # ── Stage 4: Execution ───────────────────────────────────────
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temp_output = output_path.parent / f"{output_path.stem}_temp.mp4"

        # Patch output path into command (builder output path may differ
        # for temp file strategy)
        cmd_with_temp = self._patch_temp_output(cmd, output_path, temp_output)

        t0 = time.monotonic()
        try:
            result = subprocess.run(
                cmd_with_temp,
                capture_output=True,
                text=True,
                timeout=self._config.NORMALIZE_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired as exc:
            _safe_unlink(temp_output)
            raise NormalizationError(
                f"FFmpeg normalisation timed out after "
                f"{self._config.NORMALIZE_TIMEOUT_SECONDS}s: {input_path}"
            ) from exc
        finally:
            timing.ffmpeg_execution_ms = (time.monotonic() - t0) * 1000

        if result.returncode != 0:
            _safe_unlink(temp_output)
            raise FFmpegError(
                f"FFmpeg normalisation failed for {input_path.name}",
                returncode=result.returncode,
                stderr=result.stderr,
            )

        if not temp_output.exists() or temp_output.stat().st_size == 0:
            raise NormalizationError(
                f"FFmpeg produced an empty output file for {input_path.name}"
            )

        # ── Stage 5: Atomic Move ─────────────────────────────────────
        t1 = time.monotonic()
        if output_path.exists():
            output_path.unlink()
        shutil.move(str(temp_output), str(output_path))
        timing.file_operations_ms = (time.monotonic() - t1) * 1000

        self._log_normalization_complete(
            input_path, output_path, decision, timing, profile
        )

        return PipelineResult(
            was_required=True,
            output_path=output_path,
            decision=decision,
            timing=timing,
            ffmpeg_command=cmd_with_temp,
        )

    # ── Internal stages ──────────────────────────────────────────────

    def _decide(
        self,
        profile: MediaProfile,
        force: bool = False,
    ) -> NormalizationDecision:
        """
        Determine what normalization operations are needed based on profile.

        Decision matrix:
          - Fully compliant                 → bypass (copy file)
          - Container non-compliant only    → remux (stream copy both)
          - Video needs transcode           → transcode video + handle audio
          - Audio needs transcode only      → stream copy video + transcode audio
          - Both need transcode             → full transcode
        """
        if force:
            return NormalizationDecision(
                should_normalize=True,
                video_action="transcode",
                audio_action="transcode",
                needs_remux=False,
                decision_reason="force=True — full transcode requested",
                profile=profile,
            )

        if profile.is_fully_compliant:
            return NormalizationDecision(
                should_normalize=False,
                video_action="bypass",
                audio_action="bypass",
                needs_remux=False,
                decision_reason="fully compliant — no normalisation needed",
                profile=profile,
            )

        # Determine video action
        if profile.needs_video_transcode:
            video_action = "transcode"
        else:
            video_action = "stream_copy"

        # Determine audio action
        if profile.needs_audio_transcode and profile.has_audio:
            audio_action = "transcode"
        elif profile.has_audio:
            audio_action = "stream_copy"
        else:
            audio_action = "bypass"

        # Remux needed if container non-compliant but codecs OK
        needs_remux = (
            not profile.is_container_compliant
            and not profile.needs_video_transcode
            and not profile.needs_audio_transcode
        )

        reason_parts = []
        if not profile.is_container_compliant:
            reason_parts.append(f"container={profile.container} != mp4")
        if profile.needs_video_transcode:
            issues = []
            if not profile.is_video_codec_compliant:
                issues.append(f"codec={profile.video_codec}")
            if not profile.is_pixel_format_compliant:
                issues.append(f"pix_fmt={profile.pixel_format}")
            if not profile.is_fps_compliant:
                issues.append(f"fps={profile.fps:.2f}")
            reason_parts.append(f"video ({', '.join(issues)})")
        if profile.needs_audio_transcode:
            issues = []
            if not profile.is_audio_codec_compliant:
                issues.append(f"codec={profile.audio_codec}")
            if not profile.is_audio_channels_compliant:
                issues.append(f"ch={profile.audio_channels}")
            if not profile.is_audio_sample_rate_compliant:
                issues.append(f"hz={profile.audio_sample_rate}")
            reason_parts.append(f"audio ({', '.join(issues)})")

        reason = " | ".join(reason_parts)
        logger.info(
            f"Normalisation decision for profile: {reason}",
            extra={
                "stage": "normalise",
                "video_action": video_action,
                "audio_action": audio_action,
                "needs_remux": needs_remux,
            },
        )

        return NormalizationDecision(
            should_normalize=True,
            video_action=video_action,
            audio_action=audio_action,
            needs_remux=needs_remux,
            decision_reason=reason,
            profile=profile,
        )

    def _build_command(
        self,
        profile: MediaProfile,
        decision: NormalizationDecision,
        input_path: Path,
        output_path: Path,
    ) -> FFmpegCommandBuilder:
        """Build the FFmpeg command based on the decision."""
        builder = FFmpegCommandBuilder(
            ffmpeg_bin=self._ffmpeg_bin,
        )

        builder.input(input_path)

        if decision.video_action == "transcode":
            video_codec = self._config.NORMALIZE_VIDEO_CODEC
            preset = self._config.NORMALIZE_VIDEO_PRESET
            crf = self._config.NORMALIZE_VIDEO_CRF
            pixel_fmt = self._config.NORMALIZE_PIXEL_FORMAT
            fps = self._config.NORMALIZE_TARGET_FPS

            kwargs = {}
            if fps > 0:
                kwargs["fps"] = fps

            builder.transcode_video(
                codec=video_codec,
                preset=preset,
                crf=crf,
                pixel_fmt=pixel_fmt,
                **kwargs,
            )
        elif decision.video_action == "stream_copy":
            builder.stream_copy_video()

        if decision.audio_action == "transcode":
            builder.transcode_audio(
                codec=self._config.NORMALIZE_AUDIO_CODEC,
                channels=self._config.NORMALIZE_TARGET_AUDIO_CHANNELS,
                sample_rate=self._config.NORMALIZE_TARGET_AUDIO_SAMPLE_RATE,
            )
        elif decision.audio_action == "stream_copy":
            builder.stream_copy_audio()

        builder.set_movflags("+faststart")
        builder.set_log_level(self._config.FFMPEG_LOG_LEVEL)
        builder.output(output_path)

        return builder

    @staticmethod
    def _patch_temp_output(
        cmd: List[str],
        original_output: Path,
        temp_output: Path,
    ) -> List[str]:
        """
        Replace the original output path with the temp output path in the
        command list so that FFmpeg writes to a temp file for atomic rename.
        """
        return [
            str(temp_output) if p == str(original_output) else p
            for p in cmd
        ]

    def _log_normalization_complete(
        self,
        input_path: Path,
        output_path: Path,
        decision: NormalizationDecision,
        timing: PipelineTiming,
        profile: MediaProfile,
    ) -> None:
        input_size_mb = (
            input_path.stat().st_size / (1024 * 1024)
            if input_path.exists()
            else 0.0
        )
        output_size_mb = (
            output_path.stat().st_size / (1024 * 1024)
            if output_path.exists()
            else 0.0
        )

        logger.info(
            f"Normalisation complete: {output_path.name} "
            f"({input_size_mb:.1f}MB → {output_size_mb:.1f}MB, "
            f"{timing.total_ms:.0f}ms, "
            f"video={decision.video_action}, audio={decision.audio_action})",
            extra={
                "stage": "normalise",
                "video_action": decision.video_action,
                "audio_action": decision.audio_action,
                "profile_detect_ms": round(timing.profile_detect_ms, 1),
                "ffmpeg_execution_ms": round(timing.ffmpeg_execution_ms, 1),
                "file_ops_ms": round(timing.file_operations_ms, 1),
                "total_ms": round(timing.total_ms, 1),
                "input_size_mb": round(input_size_mb, 1),
                "output_size_mb": round(output_size_mb, 1),
                "decision_reason": decision.decision_reason,
            },
        )


# ── Helper ─────────────────────────────────────────────────────────────

def _safe_unlink(path: Path) -> None:
    try:
        if path.exists():
            path.unlink()
    except Exception:
        pass
