"""
run_pipeline.py

Studio Horizon — End-to-end pipeline orchestrator.

Integrates:
  - video_acquisition (media ingestion + normalization)
  - transcription_engine (speech-to-text)
  - clip_detection_engine (engagement-based clipping)
  - infrastructure layer (job tracking, artifact management, caching)

Usage:
    python run_pipeline.py
"""

from __future__ import annotations

import time
from pathlib import Path

from infrastructure.config import default_infra_config as cfg
from infrastructure.fingerprint.media_fingerprinter import default_fingerprinter
from infrastructure.lifecycle.job_tracker import default_job_tracker
from infrastructure.storage.artifact_manager import default_artifact_manager
from services.video_acquisition.entrypoint import acquire_from_youtube
from services.transcription_engine.entrypoint import transcribe
from services.clip_detection_engine.entrypoint import detect_clips

YOUTUBE_URL = "https://youtu.be/y6gN_eqOf2g?si=Vw4q3rECxXgcSOh8"

print("\n═══════════════════════════════════════════════")
print("   Studio Horizon — Production Pipeline")
print("═══════════════════════════════════════════════\n")

# ── Initialize infrastructure ──────────────────────────────────────────
cfg.ensure_directories()

# Generate deterministic video_id from URL
canonical_url = default_fingerprinter.normalize_url(YOUTUBE_URL)
print(f"Canonical URL: {canonical_url}")

video_id = default_fingerprinter.canonical_video_id(YOUTUBE_URL)
print(f"Video ID:      {video_id[:16]}... (deterministic from URL)\n")

# Create job
job = default_job_tracker.create(
    video_id=video_id,
    source_type="youtube",
    source_url=canonical_url,
)
print(f"Job status: {job.status}\n")

pipeline_start = time.monotonic()

# ── STEP 1 — Acquire media ─────────────────────────────────────────────
default_job_tracker.transition(video_id, "downloading")
media = acquire_from_youtube(YOUTUBE_URL)

print(f"\nMedia Status: {media.status}")

if media.status == "ready":
    default_job_tracker.transition(video_id, "normalizing")

    # Register normalized video artifact
    video_path = Path(media.local_video_path)
    default_job_tracker.register_artifact(
        video_id=video_id,
        artifact_type="normalized_video",
        file_path=str(video_path),
        file_size_bytes=video_path.stat().st_size,
        mime_type="video/mp4",
    )

    # Register audio artifact if available
    if media.local_audio_path:
        audio_path = Path(media.local_audio_path)
        default_job_tracker.register_artifact(
            video_id=video_id,
            artifact_type="audio",
            file_path=str(audio_path),
            file_size_bytes=audio_path.stat().st_size,
            mime_type="audio/wav",
        )

    # Register thumbnail
    if media.thumbnail_path:
        thumb_path = Path(media.thumbnail_path)
        default_job_tracker.register_artifact(
            video_id=video_id,
            artifact_type="thumbnail",
            file_path=str(thumb_path),
            file_size_bytes=thumb_path.stat().st_size,
            mime_type="image/jpeg",
        )

    # ── STEP 2 — Transcribe ────────────────────────────────────────────
    default_job_tracker.transition(video_id, "transcribing")

    print("\nStarting transcription...\n")
    result = transcribe(media)

    if result.success:
        transcript = result.result

        print("\nTranscription completed.\n")

        for segment in transcript.segments[:5]:
            print(f"[{segment.start:.2f} - {segment.end:.2f}]")
            print(segment.text)
            print()

        # ── STEP 3 — Detect clips ──────────────────────────────────────
        default_job_tracker.transition(video_id, "clip_detecting")

        print("\nStarting clip detection...\n")
        clip_result = detect_clips(media, transcript)

        if clip_result.success:
            collection = clip_result.result

            # Save clip candidates to database
            clip_dicts = []
            for clip in collection.clips:
                clip_dicts.append({
                    "clip_id": clip.clip_id,
                    "rank": clip.rank,
                    "start_time": clip.start_time,
                    "end_time": clip.end_time,
                    "engagement_score": clip.engagement_score,
                    "transcript_excerpt": clip.transcript_excerpt,
                    "reasons": clip.reasons,
                    "segment_indices": clip.segment_indices,
                    "ranking_metadata": clip.ranking_metadata,
                })

            saved = default_job_tracker.save_clip_candidates(
                video_id=video_id,
                clips=clip_dicts,
            )
            print(f"Persisted {saved} clip candidates to database.\n")

            # Complete the job
            pipeline_duration = (time.monotonic() - pipeline_start) * 1000
            default_job_tracker.complete(
                video_id=video_id,
                duration_seconds=media.duration_seconds,
                pipeline_duration_ms=pipeline_duration,
                was_normalized=media.was_normalized,
                file_size_bytes=video_path.stat().st_size,
            )

            print(f"\nClip detection completed: {collection.total_clips} clips found\n")

            for clip in collection.top_clips(5):
                timestamp_url = f"{YOUTUBE_URL}&t={int(clip.start_time)}s"

                print(
                    f"#{clip.rank:2d}  "
                    f"[{clip.start_time:7.1f}s - {clip.end_time:7.1f}s]  "
                    f"score={clip.engagement_score:.3f}  "
                    f"duration={clip.duration:.1f}s"
                )

                print(f"       watch: {timestamp_url}")
                print(f"       reasons: {', '.join(clip.reasons)}")
                print(f"       excerpt: {clip.transcript_excerpt[:100]}...")
                print()

        else:
            default_job_tracker.fail(video_id, f"Clip detection failed: {clip_result.error}")
            print(f"\nClip detection failed: {clip_result.error}")

    else:
        default_job_tracker.fail(video_id, f"Transcription failed: {result.error}")
        print("\nTranscription failed.")
        print(result.error)

else:
    default_job_tracker.fail(video_id, f"Media acquisition failed: {media.error_message}")
    print("\nMedia acquisition failed.")

print("\n═══════════════════════════════════════════════")
job_final = default_job_tracker.get(video_id)
print(f"   Final job status: {job_final.status if job_final else 'unknown'}")
print(f"   Video ID: {video_id[:16]}...")
print("═══════════════════════════════════════════════\n")
