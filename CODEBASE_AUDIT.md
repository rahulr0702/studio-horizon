# Studio Horizon Codebase Audit

## Repository Confirmation
**Path:** `C:\Users\rahul\Downloads\STUDIO-Horizon`
**Status:** Confirmed as the Studio Horizon repository — a Python-based video-processing pipeline with Celary orchestration, FFmpeg-based rendering, and AI-powered clip detection.

---

## 1. Video Acquisition and Ingestion

| Component | File(s) | Key Functions |
|---|---|---|
| **Public API** | `services/video_acquisition/entrypoint.py` | `acquire_from_youtube()`, `acquire_from_local()` |
| **Config** | `services/video_acquisition/config.py` | `AcquisitionConfig` — env-backed (download, normalize, thumbnail) |
| **YouTube Downloader** | `services/video_acquisition/downloader/youtube_downloader.py` | `download_youtube_video()` — yt-dlp based |
| **URL Validation** | `services/video_acquisition/validators/url_validator.py` | `classify_url()` — URL classification & normalization |
| **Media Validation** | `services/video_acquisition/validators/media_validator.py` | `validate_media_file()` — ffprobe-based integrity check |
| **Metadata Extraction** | `services/video_acquisition/metadata/extractor.py` | `probe_media()`, `extract_video_info()`, `extract_audio_info()`, `extract_duration()`, `extract_title_from_probe()` |
| **Thumbnail Generation** | `services/video_acquisition/metadata/thumbnail_handler.py` | `extract_thumbnail()` — ffmpeg thumbnail extraction |
| **Media Normalisation** | `services/video_acquisition/normalizers/media_normalizer.py` | `normalise_media()` — ffmpeg-based normalization |
| **FFmpeg Command Builder** | `services/video_acquisition/normalizers/ffmpeg_command_builder.py` | Builds ffmpeg commands for normalization |
| **Temp File Management** | `services/video_acquisition/temp_manager/file_tracker.py` | `TempFileTracker`, `purge_stale_temp_dirs()` |
| **Models/Contracts** | `media_contracts.py` | `MediaObject`, `VideoInfo`, `AudioInfo`, `MediaStatus`, `Resolution`, `SourceType` |

**Pipeline stages (acquire_from_youtube):**
1. URL validation → 2. Download (with retries) → 3. Media integrity validation → 4. Metadata extraction (ffprobe) → 5. Media normalisation → 6. Audio track extraction → 7. Thumbnail generation → 8. MediaObject assembly

---

## 2. Transcription and Word-Level Timestamps

| Component | File(s) | Key Functions |
|---|---|---|
| **Public API** | `services/transcription_engine/entrypoint.py` | `transcribe()` — main entry point |
| **Whisper Model Singleton** | `services/transcription_engine/models/whisper_loader.py` | `WhisperModelRegistry`, `get_model()` — lazy, thread-safe loading |
| **Transcriber** | `services/transcription_engine/transcription/transcriber.py` | `Transcriber.transcribe()` — core transcription logic |
| **SRT Generator** | `services/transcription_engine/formatting/srt_generator.py` | `generate_srt()`, `segment_to_srt_cue()` — SRT output |
| **VTT Generator** | `services/transcription_engine/formatting/vtt_generator.py` | `generate_vtt()`, `segment_to_vtt_cue()` — WebVTT output |
| **JSON Transcript** | `services/transcription_engine/formatting/transcript_formatter.py` | `to_json_string()`, `save_json()`, `load_json()` |
| **Config** | `services/transcription_engine/config.py` | `TranscriptionConfig` — model name, device, compute type |
| **Contracts** | `services/transcription_engine/contracts/transcript_contracts.py` | `TranscriptResult`, `TranscriptSegment` — canonical transcript data |

**Transcription pipeline:**
- Build lightweight MediaObject from video/audio paths
- Check cache (idempotent reuse of existing transcript artifact)
- Run faster-whisper transcription
- Write `.json`, `.srt`, `.vtt` outputs to TRANSCRIPT_DIR
- Propagate segment-level word timestamps for downstream clip detection

---

## 3. Clip Detection and Candidate Scoring

| Component | File(s) | Key Functions |
|---|---|---|
| **Public API** | `services/clip_detection_engine/entrypoint.py` | `detect_clips()` — main entry point |
| **ClipGenerator** | `services/clip_detection_engine/segmentation/clip_generator.py` | `generate()` — full candidate generation pipeline |
| **ClipRanker** | `services/clip_detection_engine/ranking/clip_ranker.py` | `rank()` — viral boost + diversity filter + cap |
| **ViralScoreCalculator** | `services/clip_detection_engine/ranking/viral_score.py` | `compute_for_clip()`, `compute_all()` — viral potential scoring |
| **EngagementScorer** | `services/clip_detection_engine/scoring/engagement_scorer.py` | `score_segments()`, `score_segments_with_metadata()` — weighted aggregation |
| **Sub-scoring Analyzers** | `scoring/density_analyzer.py`, `energy_analyzer.py`, `keyword_scorer.py`, `pacing_analyzer.py`, `silence_detector.py`, `surprise_detector.py`, `rhetorical_analyzer.py` | Per-segment score computation |
| **Contracts** | `services/clip_detection_engine/contracts/clip_contracts.py` | `ClipCandidate`, `RankingMetadata`, `RankedClipCollection`, `make_clip_id()` |

**Scoring pipeline (per segment):**
1. **Silence detector** — penalizes segments surrounded by dead air (threshold: 1.5s heavy = 4.0s)
2. **Density analyzer** — speech density (wps) near ideal 2.5 wps scores 1.0
3. **Keyword scorer** — hook phrase matching (configurable list, bonus 0.12 per match, cap 0.8)
4. **Pacing analyzer** — variance in words/sec; dynamic speech scores higher
5. **Energy analyzer** — composite: density × keyword × pacing boosts
6. **Surprise detector** — pacing spikes, duration anomalies, emphasis markers
7. **Rhetorical analyzer** — punchlines, pivots, curiosity gaps, escalation, contrast

**Engagement score formula:**
```
weighted sum (density×0.20 + pacing×0.10 + keyword×0.20 + surprise×0.15 + rhetorical×0.15 + energy×0.10)
→ amplified by SCORE_AMPLIFICATION (1.8× deviation from mean) → SCORE_FLOOR (0.02)
```

**Clip generation pipeline:**
1. Score all segments → 2. Merge high-scoring segments via TimestampMerger → 3. Generate primary clips (one per cluster, trimmed to MAX_CLIP_DURATION=45s) → 4. Generate multi-duration clips (15s, 20s, 30s, 45s) via sliding windows → 5. Resolve overlaps via OverlapResolver → 6. Return diverse candidate list

**Key config values:**
- `MIN_CLIP_DURATION=5.0`, `MAX_CLIP_DURATION=45.0`, `TARGET_CLIP_DURATION=30.0`
- `CLIP_DURATIONS=(15.0, 20.0, 30.0, 45.0)`
- `SLIDING_WINDOW_OVERLAP=0.3`
- Weight sum validation ensures DENSITY+PACING+KEYWORD+SURPRISE+RHETORICAL+ENERGY+VIRAL ≈ 1.0

---

## 4. AI-Assisted Clip Selection

The AI-assisted selection is embedded in the **EngagementScorer** which combines 7 analytic signals with configurable weights. Key features:

- **Hook phrase detection** via KeywordScorer (configurable HOOK_PHRASES list via env)
- **Viral potential** via ViralScoreCalculator (hook presence, pacing variance, density peaks, silence profile)
- **Score amplification** spreads distribution (mean + deviation × 1.8)
- **Diversity re-ranking** in ClipRanker (_apply_diversity_bonus) — clips covering novel time ranges get +0.05 bonus
- **Per-segment RankingMetadata** captures all component scores for audit/analytics

The `detect_clips()` entrypoint orchestrates: `ClipGenerator.generate()` → `ClipRanker.rank()` → `RankedClipCollection`.

---

## 5. Vertical Reframing and Subject Tracking

| Component | File(s) | Key Functions |
|---|---|---|
| **Render Orchestrator** | `services/video_rendering_engine/rendering/orchestrator.py` | `RenderOrchestrator.render_clip()` — primary render entry point |
| **Filter Graph (Vertical Pipeline)** | `services/video_rendering_engine/ffmpeg/filter_graph.py` | `FilterGraph.vertical_clip_pipeline()` — scale + center-crop + optional subtitles |
| **Command Builder** | `services/video_rendering_engine/ffmpeg/command_builder.py` | `RenderCommandBuilder.for_clip()` — fluent FFmpeg command building |
| **Render Presets** | `services/video_rendering_engine/ffmpeg/presets.py` | `VerticalClipPreset` (9:16/1080×1920), `HorizontalClipPreset`, platform profiles |
| **Export Profiles** | `services/video_rendering_engine/contracts/export_profile.py` | `TIKTOK_PROFILE`, `YOUTUBE_SHORTS_PROFILE`, `INSTAGGR_REELS_PROFILE`, `MASTER_PROFILE` |
| **Crop Strategies** | `services/video_rendering_engine/crop/strategy.py` | `CenterCropStrategy`, `TopThirdCropStrategy`, `BottomThirdCropStrategy`, `SmartCropStrategy` |
| **Face Detection** | `services/video_rendering_engine/crop/face_detector.py` | `FaceDetector.get_optimal_crop()` — MediaPipe BlazeFace, returns crop dict or None |
| **Face Tracking** | `services/video_rendering_engine/crop/face_tracker.py` | `FaceTracker.track_path()` — per-frame tracking, 1€ smoothing, keyframe reduction, FFmpeg expressions |
| **SmartFramer** | `services/video_rendering_engine/crop/framer.py` | `SmartFramer.frame()` — framing decision with strategy pattern |
| **Subtitle System** | `services/video_rendering_engine/subtitle/` | `make_ass_document()`, ASS composition, burning via SubtitlesFilter |
| **EditableClip** | `services/video_rendering_engine/contracts/editable_clip.py` | `EditableClip` with `crop_overrides`, `subtitle_overrides`, `export_overrides`; `from_clip_candidate()` factory |

**Vertical clip pipeline (9:16):**
1. Scale source to fit within 1080×1920 (preserving aspect, `force_aspect=decrease`)
2. Center crop to exact 1080×1920
3. (Optional) Burn ASS subtitles via filter_complex
4. Encode with libx264 (or selected codec)

**Face tracking pipeline:**
1. Sample frames at 2 fps from clip segment
2. Detect all faces via MediaPipe BlazeFace per frame
3. Select primary face (largest); optional secondary face inclusion
4. Compute desired crop center per frame (speaker-aware priority)
5. Smooth with 1€ filter (velocity-adaptive cutoff)
6. Reduce to keyframes (Δpx threshold)
7. Generate FFmpeg `crop=W:H:expr_x:expr_y` with `if(gte(t,T),V,...)` step functions

**Crop strategy decisions:**
- `CenterCrop` — center region (baseline)
- `TopThird` — upper portion (vlogs, talking heads)
- `BottomThird` — lower portion (presentation graphics)
- `Smart` — placeholder for AI-based framing (currently falls back to center)

---

## 6. Captions and Rendering

| Component | File(s) | Key Functions |
|---|---|---|
| **ASS Composer** | `services/video_rendering_engine/subtitle/ass_composer.py` | `make_ass_document()` — ASS document from segments + style |
| **Subtitle Styler** | `services/video_rendering_engine/subtitle/styler.py` | `get_theme()` — named subtitle themes (font, color, outline, background) |
| **Subtitle Positioner** | `services/video_rendering_engine/subtitle/positioner.py` | Vertical position percentage (default 85% from top) |
| **Render Orchestrator Subtitle Prep** | `services/video_rendering_engine/rendering/orchestrator.py` | `_prepare_subtitles()` — ASS generation with style overrides |
| **SubtitleBurnMode** | `services/video_rendering_engine/ffmpeg/command_builder.py` | `SubtitleBurnMode.FILTER` (filter_complex), `COPY`, `NONE` |
| **Encoder Abstraction** | `services/video_rendering_engine/rendering/encoder.py` | `EncoderAbstraction`, `EncoderSelection`, `RateControl`, `HardwareContext` — codec/preset/pixel_format config |
| **Filter Graph Nodes** | `services/video_rendering_engine/ffmpeg/filter_graph.py` | `ScaleFilter`, `CropFilter`, `SubtitlesFilter`, `OverlayFilter`, `ConcatFilter`, `DrawtextFilter` |

**Rendering flow (RenderOrchestrator.render_clip):**
1. Validate inputs (source exists, profile registered)
2. Prepare subtitles (ASS composition if enabled)
3. Determine crop parameters (overrides or profile default)
4. Build FFmpeg command via `RenderCommandBuilder.for_clip()` — includes filter_complex with scale → crop → subtitles
5. Execute FFmpeg with timeout + retry
6. Atomic move from temp to final path
7. Register artifact in database
8. Collect metrics (duration, size, observability logging)

**Export Profiles:**
- `TIKTOK_PROFILE`: 1080×1920, 30fps, 6M video bitrate
- `YOUTUBE_SHORTS_PROFILE`: 1080×1920, 30fps, 8M video bitrate
- `INSTAGRAM_REELS_PROFILE`: 1080×1920, 30fps, 5M video bitrate
- `MASTER_PROFILE`: 1920×1080, 30fps, libx264, CRF 18, 192k audio

---

## 7. Export and Metadata Generation

| Component | File(s) | Key Functions |
|---|---|---|
| **Export Task** | `orchestration/tasks/export.py` | `export_clips()` — final deliverable packaging |
| **Export Manifest** | `_build_export_manifest()`, `_persist_export_manifest()` | JSON manifest with clip entries, file paths, sizes, profiles |
| **Render Storage** | `services/video_rendering_engine/storage/integration.py` | `default_render_storage` — clip output path resolution |
| **Job Tracker** | `infrastructure/lifecycle/job_tracker.py` | `default_job_tracker` — stage transitions, artifact registration |
| **Artifact Manager** | `infrastructure/storage/artifact_manager.py` | `default_artifact_manager` — artifact CRUD |
| **Path Resolver** | `infrastructure/storage/path_resolver.py` | `default_resolver` — resolves artifact paths by type/video_id |
| **Repository** | `infrastructure/database/repository.py` | `default_repository` — DB operations (jobs, clips, artifacts) |

**Export pipeline:**
1. Rendered clips already on disk from rendering task
2. This task verifies outputs exist in export directory
3. Finds `*_{profile_name}.mp4` files
4. Builds export manifest with all clip references
5. Persists manifest as `export_manifest.json`
6. Registers each clip + manifest as persistent artifacts
7. Transitions job to `completed` state

**Job stage lifecycle:** queued → processing → (downloading → normalizing → transcribing → clip_detecting → intelligence → clip_detecting → rendering → exporting → completed)

---

## 8. API Endpoints, Job Orchestration, Storage and Database Models

| Component | File(s) | Key Functions |
|---|---|---|
| **API App** | `api/app.py` | `create_app()` — FastAPI factory with routers, middleware, lifecycle |
| **Job Router** | `api/routers/jobs.py` | `POST /jobs`, `GET /jobs`, `GET /jobs/{id}`, `DELETE /jobs/{id}` |
| **Clips Router** | `api/routers/clips.py` | `GET /jobs/{video_id}/clips` — list clip candidates |
| **Schemas** | `api/schemas/jobs.py`, `api/schemas/clips.py` | Pydantic models for requests/responses |
| **Dependency Injection** | `api/dependencies/config.py`, `repository.py`, `pagination.py`, `fingerprint.py`, `config.py` | `get_config()`, `get_db_engine()`, per-resource dependencies |
| **Job State Enum** | `api/schemas/jobs.py` | `JobState` — QUEUED, PROCESSING, DOWNLOADING, NORMALIZING, TRANSCRIBING, CLIP_DETECTING, RENDERING, EXPORTING, COMPLETED, FAILED, CANCELLED, RETRYING |
| **Job Tracker** | `infrastructure/lifecycle/job_tracker.py` | `default_job_tracker` — transition/complete/fail job stages, idempotent |
| **Database Models** | `infrastructure/database/models.py` | Engine creation, table initialization |
| **Observability** | `infrastructure/observability/` | Metrics registry, storage logger, task completion/failure logging |
| **Queue/Telemetry** | `orchestration/queue/queues.py`, `celery_app.py` | Celery app configuration, task queues |
| **Recovery** | `orchestration/recovery/` | `retry.py`, `idempotency.py`, `artifact_reuse.py` — retry logic, idempotency keys |

**API Endpoints:**
- `POST /api/v1/jobs` — Submit new processing job (YouTube URL or local file)
- `GET /api/v1/jobs` — List jobs with filters (status, source_type, pagination)
- `GET /api/v1/jobs/{video_id}` — Get full job status
- `DELETE /api/v1/jobs/{video_id}` — Cancel queued/processing job
- `GET /api/v1/jobs/{video_id}/clips` — List clip candidates for a job
- `GET /api/v1/health` — Health check

---

## Missing Feature List

Based on the audit and comparison with publicly documented OpusClip workflows, the following features are either absent or limited in the current codebase:

1. **Advanced face/tracking during clip generation** — Current clip detection uses engagement scoring without explicit facial prominence modeling. Face tracking is only available at render time.

2. **Multi-language transcription** — Transcription engine defaults to English; no language detection or multilingual model routing.

3. **Dynamic/reflective croping** — Crop strategies are static (center/top/bottom third). No frame-by-frame adaptive reframing based on content analysis.

4. **Audio-driven clip scoring** — Current engagement scoring is text/transcript-dependent. No prosody or energy analysis from raw audio.

5. **Real-time preview/generation** — No fast preview pipeline for clip candidates; full FFmpeg render required for every clip.

6. **User collaborative editing** — `EditableClip` model exists but no collaborative workflow (locks, comments, version history).

7. **Platform-optimized clip auto-sizing** — Clip durations fixed at generation (15/20/30/45s). No platform-specific duration auto-trimming (TikTok ≤1min, Reels ≤90s, Shorts ≤60s).

8. **AI thumbnail selection** — Thumbnail generation is basic (single timestamp). No AI-based keyframe selection for maximized click-through.

9. **Clustering by topic/semantic similarity** — Clip generation uses temporal clustering only. No semantic deduplication beyond overlap resolution.

10. **Progressive/cancelable rendering** — Render tasks run to completion; no per-clip cancellation support mid-render.

11. **Caption style customization per-platform** — Subtitle styles are profile-driven but not easily customizable per-clip without code changes.

12. **Storage tiering / cost optimization** — No automatic optimization for cloud storage (e.g., transitioning rendered clips to cold storage after export).

13. **Clip-level analytics** — Engagement scores at detection time, but no post-export view metrics (watch duration, completion rate).

14. **Video metadata extraction beyond basics** — Codec, resolution, duration only. No scene detection, color grading stats, or audio level analysis.

15. **Web-based editor integration** — No API for external editor (Premiere, DaVinci) to consume and override clips.

---

## Risks and Mitigation

| Risk | Impact | Likelihood | Mitigation |
|---|---|---|---|
| **FFmpeg dependency** — All rendering relies on external ffmpeg binary being available and functional. | High — Render tasks will fail without ffmpeg. | Ensure ffmpeg is packaged in Docker images; add probe/health check at startup; graceful fallback to center crop if ffmpeg missing. |
| **MediaPipe face detection availability** — Face tracking requires mediapipe model file. | Medium — Silent degradation to center-crop, but users expecting face tracking may be surprised. | Add clear logging when face detection is disabled; document model path requirement; provide UI flag to enable/disable. |
| **Whisper model size** — Large models consume significant RAM/GPU memory. | High — Workers may OOM with concurrent transcriptions. | Enforce model singleton pattern (already implemented); limit concurrent workers; provide env to select smaller models for short clips. |
| **Clip detection determinism** — Scoring uses configurable weights; different env configs produce different results. | Medium — Reproducibility across environments. | Pin default weights in code; document all env variables; add integration tests with fixed seeds. |
| **YouTube URL changes** — yt-dlp may need updates if YouTube changes their URL format or anti-bot measures. | Medium — Downloads fail until downloader updated. | yt-dlp is actively maintained; pin version in requirements; add URL classification fallback paths. |
| **Concurrent rendering conflicts** — Multiple render tasks may write to same output directories. | Medium — File collisions, race conditions. | Atomic move pattern already in place (`temp` → `final`); directory per video_id; locking if needed. |
| **Database schema drift** — Pydantic model changes may not align with DB columns. | Low — Models defined with version-awareness; migration path exists. | Add schema version field; add migration tests; use pydantic's `validate_default`. |
| **Transcription cache invalidation** — Cached transcripts may become stale if source media changes. | Low — Idempotent reuse checks content hash; add manual invalidate API. | Add video hash/ fingerprint to cache key; provide admin endpoint to clear transcript cache. |
| **Memory pressure from clip candidate lists** — Large videos with many segments generate many candidates (cap at 25). | Medium — Task runtime slowdown. | MAX_CLIPS_TO_KEEP=25 already configured; further limit if needed; pipeline already handles empty results gracefully. |

---

## Phased Implementation Plan

### Phase 1: Foundation & Pipeline Stability (Weeks 1-2)
**Goal:** Ensure all existing components work reliably end-to-end.

- [x] **Already done:** Audit completed, all modules identified
- [ ] Run full pipeline end-to-end with sample video: acquire → transcribe → detect clips → render → export
- [ ] Verify ffmpeg availability in Docker environment
- [ ] Test transcription with various audio qualities
- [ ] Confirm clip detection produces reasonable candidates
- [ ] Validate vertical render pipeline produces correct 9:16 output
- [ ] Fix any import/path issues discovered in audit
- [ ] Add integration tests for full pipeline

**Deliverables:**
- Working end-to-end test suite
- Documentation of environment requirements
- Fixed any broken imports or config issues

---

### Phase 2: Vertical Reframing Enhancement (Weeks 3-4)
**Goal:** Improve subject tracking and crop intelligence.

- [ ] Integrate `FaceDetector` into render pipeline as optional crop strategy
- [ ] Expose `FaceTracker.track_path()` via API for per-clip crop expression generation
- [ ] Add `SmartCropStrategy` fallback chain: face-detected → top-third → center
- [ ] Add env variable `HORIZON_CROP_STRATEGY` (center/top_third/bottom_third/smart)
- [ ] Implement per-clip crop override in `EditableClip` → render pipeline
- [ ] Add unit tests for crop strategies with various source/target aspect ratios

**Deliverables:**
- Optional face-based cropping that gracefully falls back to center
- Configurable crop strategy via environment
- Test coverage for all crop strategies

---

### Phase 3: Clip Scoring Intelligence (Weeks 5-6)
**Goal:** Enhance AI-assisted clip selection quality.

- [ ] Add audio-level analysis (energy, silence) as fallback when transcript unavailable
- [ ] Implement language detection for multilingual transcription
- [ ] Add semantic clustering to reduce candidate duplication
- [ ] Implement progressive clip generation (generate top N first, more on demand)
- [ ] Add clip candidate caching (persist scores, recompute only on config change)
- [ ] Tune engagement weight defaults based on observed data

**Deliverables:**
- Audio fallback scoring path
- Language auto-detection
- Reduced candidate set with equivalent quality
- Configurable weight tuning interface

---

### Phase 4: Platform Optimization (Weeks 7-8)
**Goal:** Auto-optimize for target platforms.

- [ ] Add platform-specific duration trimming (TikTok ≤60s, Reels ≤90s, Shorts ≤60s)
- [ ] Implement aspect-ratio auto-detection and profile selection
- [ ] Add platform-optimized thumbnail generation
- [ ] Create platform-specific export presets with optimized bitrates/resolutions
- [ ] Add caption timing optimization per platform (SRT line limits, VTT styling)

**Deliverables:**
- Platform auto-detection and profile selection
- Duration auto-trimming
- Optimized presets

---

### Phase 5: Collaborative & Post-Processing (Weeks 9-10)
**Goal:** Enable editing workflow and analytics.

- [ ] Enhance `EditableClip` with collaborative editing features (locks, comments)
- [ ] Add clip-level analytics tracking (selection → render → export metrics)
- [ ] Implement progressive download/artifact staging (intermediate file states)
- [ ] Add web export format (WebM/VP9 for web playback)
- [ ] Add JSON sidecar metadata export for external tools

**Deliverables:**
- Enhanced editable clip model
- Analytics dashboard hooks
- Export format flexibility

---

### Phase 6: Production Hardening (Weeks 11-12)
**Goal:** Reliability, monitoring, and scaling.

- [ ] Add circuit breakers for FFmpeg failures
- [ ] Implement per-worker model lifecycle management (avoid OOM)
- [ ] Add comprehensive observability (Prometheus metrics for each stage)
- [ ] Add job cancellation support mid-render
- [ ] Write disaster recovery / data-loss prevention docs
- [ ] Performance benchmarking and optimization

**Deliverables:**
- Production-ready monitoring
- Graceful failure modes
- Scaling guidelines

---

## Summary

The Studio Horizon codebase provides a **comprehensive foundation** for a video-processing pipeline with:

- ✅ **Full acquisition pipeline** (YouTube + local files)
- ✅ **Whisper-based transcription** with word-level timestamps
- ✅ **Engagement-scored clip detection** with 7 analytic signals
- ✅ **Vertical reframing** with center/top/bottom crop strategies
- ✅ **Face tracking** for subject-aware cropping (MediaPipe-based)
- ✅ **Platform export profiles** (TikTok, YouTube Shorts, Instagram Reels, Master)
- ✅ **Job orchestration** with Celery and state tracking
- ✅ **API layer** for job submission and clip listing
- ✅ **Artifact and metadata management**

**Key gaps for OpusClip-inspired product:**
- Dynamic, AI-driven subject tracking during clip generation (currently render-time only)
- Multi-language and audio-only processing
- Platform-optimized clip auto-sizing and thumbnail generation
- Collaborative editing workflow
- Progressive/cancelable rendering

The codebase is well-structured, heavily modular, and follows clean patterns (dependency injection, strategy pattern for cropping, pipeline task separation). Reuse of existing components is highly recommended rather than building duplicate pipelines.