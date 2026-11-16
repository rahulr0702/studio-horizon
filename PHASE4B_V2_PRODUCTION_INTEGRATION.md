# Phase 4B — V2 Production Integration Report

**Date:** 2026-10-30  
**Status:** Technical integration and real-media execution passed. Human relevance review is still pending. V2 remains opt-in and is **not** claimed production-ready.

## 1. Objective

Integrate the existing V2 candidate-generation, evaluation, ranking, portfolio-selection, and boundary-refinement engines into the real local production pipeline, and prove that V2 decisions control actual production clip records with traceability and an observable legacy fallback.

The legacy detector was not removed. V2 selection is disabled by default (`HORIZON_V2_SELECTION_ENABLED=false`). The legacy fallback is enabled by default.

## 2. Guardrails observed

- No destructive Git operations, database resets, or broad cleanup.
- No writes to the production database or production media directories during verification.
- Real verification used isolated `HORIZON_STORAGE_BASE` directories and isolated SQLite databases.
- No dependencies or models were installed or downloaded.
- Local-mode verification is separate from Celery/Compose. Docker/Celery remains unverified.
- No claim that V2 is better or production-ready from tests alone.
- No commit was made.

## 3. Actual production call graph

```text
LocalPipelineCoordinator._run_job
  -> orchestration.tasks.clip_detection.detect_clips_task
     -> VideoIntelligenceGraphService.clear_production_decision_layers
     -> ProductionSelectionPolicy.from_job_config
     -> VideoIntelligenceGraphService.load_all
     -> orchestration.v2_production.run_v2_selection
        -> CandidateGenerationEngine.generate
        -> CandidateEvaluationEngine.evaluate
        -> CandidateRankingEngine.rank
        -> PortfolioSelectionEngine.select
        -> BoundaryRefinementEngine.refine
        -> _finalize_refinement
        -> _persist_decision_layers
           -> VideoIntelligenceGraphService.save_candidate_generation
           -> VideoIntelligenceGraphService.save_candidate_evaluation
           -> VideoIntelligenceGraphService.save_candidate_ranking
           -> VideoIntelligenceGraphService.save_portfolio_selection
           -> VideoIntelligenceGraphService.save_boundary_refinement
        -> _map_to_production_clips
        -> _validate_production_clips
     -> Repository.replace_clip_candidates
     -> orchestration.v2_production.persist_decision_trace
        -> VideoIntelligenceGraphService.save_decision_trace
     -> orchestration.tasks.rendering.render_clips
        -> _persist_rendering_evidence
           -> VideoIntelligenceGraphService.save_rendering
           -> VideoIntelligenceGraphService.load_decision_trace
           -> apply_rendering_to_trace
           -> VideoIntelligenceGraphService.save_decision_trace
     -> orchestration.tasks.export.export_clips
```

Fallback path:

```text
V2SelectionError
  -> detect_clips_task._legacy_fallback
     -> clear_production_decision_layers
     -> _legacy_collection (real legacy detector)
     -> replace_clip_candidates
     -> render/export
```

The fallback records `selection_source=legacy_fallback`, `v2_status=fallback`, and a structured `v2_failure` object in the job config, and emits a warning log with the failure code and stage.

## 4. Tests

### Focused V2 production integration

Command:

```powershell
python -m pytest -q orchestration/tests/test_v2_production.py --disable-warnings
```

Result: `10 passed in 4.81s`.

Coverage includes legacy baseline, V2 success and traceability, no candidates, missing layer, engine exception, layer persistence failure, trace persistence failure, fallback disabled, impossible policy, real `LocalPipelineCoordinator` call graph, renderer receiving V2 ranges, and atomic clip replacement.

### Full suite

Command:

```powershell
python -m pytest -q --disable-warnings --maxfail=10
```

Result: `1726 passed, 14 warnings in 47.86s`.

No test failures.

## 5. Real-media fixture

- File: `C:\Users\rahul\AppData\Local\Temp\opencode\horizon-real-fixture\ac88_first60s.mp4`
- Size: 39,066,006 bytes (approximately 37.3 MiB)
- Duration: 60.066667s
- Video: 1920x1080 H.264, 30 fps
- Audio: AAC, 2 channels, 44.1 kHz
- Transcription: 10 segments, 144 words
- Intelligence: 10 story beats, 3 topics, 10 scenes, 0 speakers, 0 emotions

The fixture was copied/ingested into isolated storage for each run.

## 6. Real pipeline commands

### Legacy baseline

```powershell
python C:\Users\rahul\AppData\Local\Temp\opencode\run_phase4b_real.py `
  --mode legacy `
  --base C:\Users\rahul\AppData\Local\Temp\opencode\phase4b-real-legacy-20261029-1 `
  --video-id p4b_legacy_8f3a1c2d `
  --clip-count 3
```

### V2 success

```powershell
python C:\Users\rahul\AppData\Local\Temp\opencode\run_phase4b_real.py `
  --mode v2 `
  --base C:\Users\rahul\AppData\Local\Temp\opencode\phase4b-real-v2-20261029-1 `
  --video-id p4b_v2_7c1d2e3f `
  --clip-count 3
```

### Real legacy fallback

The fallback was forced by making the V2 candidate pool smaller than the effective requested count:

```powershell
$env:HORIZON_V2_MAX_CANDIDATES_TOTAL='1'
python C:\Users\rahul\AppData\Local\Temp\opencode\run_phase4b_real.py `
  --mode v2 `
  --base C:\Users\rahul\AppData\Local\Temp\opencode\phase4b-real-fallback-20261030-1 `
  --video-id p4b_fb_9a2b3c4d `
  --clip-count 3
```

The runner sets isolated storage/database environment variables before importing the pipeline. It invokes the real `LocalPipelineCoordinator._run_job` path, not a mock.

## 7. Real results

### 7.1 Legacy baseline

- Job status: `completed`
- Wall time: 108.6s
- Selection source: `legacy`
- V2 status: `disabled`
- Clips: 3
- Durations: 15.0s, 15.0s, 20.0s
- Maximum overlap ratio: 0.8667
- Duplicate ranges: 0
- Rendered: 3
- Exported: 3
- `decision_trace` layer: absent
- `rendering` layer: present

Legacy clip records:

| Rank | Clip ID | Range | Duration | Score |
|---|---|---|---|---|
| 1 | `7fb69ff35aa5067c` | 0.24–15.24 | 15.00s | 0.5075 |
| 2 | `bce248f5d0b9a305` | 37.08–52.08 | 15.00s | 0.3694 |
| 3 | `ce484be6e019f194` | 30.08–50.08 | 20.00s | 0.2702 |

The legacy result is retained as the baseline; the legacy detector still works and produces renderable clips.

### 7.2 V2 success

- Job status: `completed`
- Wall time: 94.6s
- Selection source: `v2`
- V2 status: `success`
- Requested / selected / refined: 3 / 3 / 3
- Candidate generation / evaluation / ranking: 6 / 6 / 6
- Trace count: 3
- Trace saved: true
- Fallback used: false
- V2 warnings: none
- Stale V2 layers cleared: 0 (fresh job)

V2 production clip records:

| Rank | Clip ID | Refined range | Duration | Score |
|---|---|---|---|---|
| 1 | `p4b_v2_7c1d2e3f_cg_topic_change_1` | 25.01–36.00 | 10.99s | 0.416371 |
| 2 | `p4b_v2_7c1d2e3f_cg_scene_visual_change_2` | 6.62–16.50 | 9.88s | 0.378081 |
| 3 | `p4b_v2_7c1d2e3f_cg_story_resolution_1` | 47.67–52.89 | 5.22s | 0.341606 |

Metrics:

- Maximum overlap ratio: 0.0
- Duplicate ranges: 0
- Unique clip IDs: 3
- Total duration: 26.09s
- Rendered: 3
- Exported: 3

V2 selected one candidate ranked fourth (`story_resolution_1`) instead of the third-ranked candidate, based on portfolio diversity and story coverage. This is V2 portfolio behavior, not a re-sort by legacy score. The trace records the selection reason and constraints.

The story-phase diversity constraint was exercised: for `scene_visual_change_2`, the trace reports one existing selected clip sharing the `context` phase against a limit of 2. The speaker-diversity constraint could not be meaningfully exercised because the speaker layer was empty.

### 7.3 Real legacy fallback

- Job status: `completed`
- Wall time: 121.1s
- Selection source: `legacy_fallback`
- V2 status: `fallback`
- V2 failure: `candidate_pool_too_small` at `policy`
- V2 failure message: `V2_MAX_CANDIDATES_TOTAL (1) cannot support the effective requested clip count (3).`
- V2 candidate / selected counts: 0 / 0
- Trace saved: false
- V2 persisted layers: none
- Clips: 3 legacy clips
- Durations: 15.0s, 15.0s, 20.0s
- Maximum overlap ratio: 0.8667
- Rendered: 3
- Exported: 3
- `decision_trace` layer: absent

This proves the fallback is observable in the real pipeline and that the legacy detector still produces renderable production records when V2 fails. The real fallback was forced at policy validation; engine-exception and persistence-failure fallback paths are covered by the integration tests rather than a separate real-media run.

## 8. Traceability evidence

The V2 run persisted all of the following graph layers:

- `candidate_generation`
- `candidate_evaluation`
- `candidate_ranking`
- `portfolio_selection`
- `boundary_refinement`
- `rendering`
- `decision_trace`

Each of the three `decision_trace` entries:

- Uses the same ID as its production `clip_id`.
- References `candidate_generation`, `candidate_evaluation`, `candidate_ranking`, `portfolio_selection`, `boundary_refinement`, and `rendering`.
- Records the selection order, rank, composite score, selection reason, selection confidence, and constraint checks.
- Records the original candidate range and the final refined range.
- Records the production record range and duration.
- Records the render output path, size, nominal duration, success flag, and encoding profile.
- Has no trace warnings.

Trace-to-record checks:

- Trace IDs match production clip IDs: `true`
- Trace production ranges match clip records: `true`
- Render success count: 3
- Export count: 3
- Longest V2 candidate ID: 40 characters (production column limit is 64)

Example refinement evidence:

- `scene_visual_change_2`: 6.50–16.08 → 6.62–16.50, start `+0.12s` sentence boundary, end `+0.42s` scene cut.
- `story_resolution_1`: 46.75–52.89 → 47.67–52.89, start `+0.92s` sentence boundary.

## 9. Renderer and real-media verification

The renderer received the V2 refined ranges, not the original candidate ranges:

- FFmpeg `-ss 25.01` for `topic_change_1`
- FFmpeg `-ss 6.62` for `scene_visual_change_2`
- FFmpeg `-ss 47.67` for `story_resolution_1`

External `ffprobe` verification:

| Clip | Probe duration | Streams | Output size |
|---|---|---|---|
| `topic_change_1` | 11.000s | H.264 video + AAC audio, 1080x1920 | 8,792,084 bytes |
| `scene_visual_change_2` | 9.900s | H.264 video + AAC audio, 1080x1920 | 7,770,629 bytes |
| `story_resolution_1` | 5.233008s | H.264 video + AAC audio, 1080x1920 | 3,438,746 bytes |

The `RenderingLayer` records `output_duration` as the refined input duration and explicitly warns that it was not independently probed by the pipeline. The external `ffprobe` results above confirm the files are playable and approximately match those durations. They are not stored as if the pipeline had measured them.

Rendered V2 files for human review:

- `C:\Users\rahul\AppData\Local\Temp\opencode\phase4b-real-v2-20261029-1\rendered_clips\p4\p4b_v2_7c1d2e3f\p4b_v2_7c1d2e3f_cg_topic_change_1_tiktok.mp4`
- `C:\Users\rahul\AppData\Local\Temp\opencode\phase4b-real-v2-20261029-1\rendered_clips\p4\p4b_v2_7c1d2e3f\p4b_v2_7c1d2e3f_cg_scene_visual_change_2_tiktok.mp4`
- `C:\Users\rahul\AppData\Local\Temp\opencode\phase4b-real-v2-20261029-1\rendered_clips\p4\p4b_v2_7c1d2e3f\p4b_v2_7c1d2e3f_cg_story_resolution_1_tiktok.mp4`

## 10. Legacy comparison

| Dimension | Legacy baseline | V2 success |
|---|---|---|
| Job status | completed | completed |
| Requested clips preserved | yes (3) | yes (3) |
| Clips | 3 | 3 |
| Durations | 15.00 / 15.00 / 20.00s | 10.99 / 9.88 / 5.22s |
| Max overlap ratio | 0.8667 | 0.0 |
| Duplicate ranges | 0 | 0 |
| Selection source | legacy | v2 |
| V2 fallback | not applicable | no |
| Decision trace | absent | 3 traces |
| Rendered / exported | 3 / 3 | 3 / 3 |

This is a behavioral comparison, not a quality claim. The legacy baseline has substantial overlap; the V2 run satisfies the configured overlap policy. Whether the V2 clips are editorially better is a separate human judgment.

## 11. Preliminary content review

Human relevance review has **not** been completed. A transcript-level preliminary review of the three V2 clips raises content-quality concerns:

- `topic_change_1` (25.01–36.00) starts with “old analog stuff too” and ends around “I've seen people online” — both boundaries appear mid-thought.
- `scene_visual_change_2` (6.62–16.50) starts at “Oh, I'm Johnny K.” but ends inside the following transcript segment around “and” / “a phonograph”; the excerpt is incomplete.
- `story_resolution_1` (47.67–52.89) starts with “seen so many people…” and ends with “clothes and”; the next transcript segment continues “culture from like the 60s…”, so the clip ends mid-sentence.

The existing boundary-refinement sentence signal uses transcript segment end times and only increases strength when the segment text ends with sentence-final punctuation. Whisper segment boundaries in this fixture are not consistently sentence-aligned. This is a pre-existing engine limitation exposed by the real run, not a failure of the production adapter. It is a reason not to enable V2 by default yet.

**Preliminary recommendation:** keep V2 opt-in, complete human review of the three rendered clips, and treat sentence-boundary quality as the first content-quality issue to address before any default enablement.

## 12. Production data safety

The production database and media were checked after the runs:

- `data\reeliq\horizon.db`: 1,302,528 bytes, last write 2026-10-24 22:56:42
- `data\reeliq\media`: last write 2026-10-24 23:14:45
- `data\reeliq\rendered_clips`: last write 2026-10-24 23:17:10
- `data\reeliq\transcripts`: last write 2026-10-24 23:17:09

All verification writes went to isolated temporary storage. Production data was not modified.

## 13. Environment limitations and warnings

- **Celery/Compose unverified:** Docker daemon is unavailable in this environment. Only the local coordinator path was exercised.
- **Speaker diarization unavailable:** `torch`, `torchaudio`, `pyannote.audio`, `librosa`, `sklearn`, `scipy`, and `soundfile` are not installed. The real V2 run produced an empty speaker layer and zero speaker candidates. Speaker-diversity behavior remains unexercised.
- **Emotion layer empty:** the real run produced zero emotion records and zero emotion candidates; emotional-diversity behavior remains unexercised.
- **Routing confidence is heuristic:** it is an uncalibrated score, not a probability.
- **Direction boost not exercised:** the real runs had no direction instruction. The code applies the keyword boost only after V2 selection and records a warning; that path was not exercised with real media.
- **Non-fatal logging error:** console logging used a cp1252 stream that could not encode the `→` character in normalization messages. Jobs completed; the logging configuration was not changed in this phase.
- **Pydantic warning:** a `story_detection_strategy` enum serialization warning appeared during real execution. It did not fail the pipeline.
- **Output duration:** the pipeline records nominal refined-input duration, not an independently probed render duration. External `ffprobe` was used for verification only.
- **Production DB hashing unavailable:** another process held the production database during earlier checks, so size/mtime and read-only checks were used instead of a content hash.

## 14. Changed files

Modified:

- `.env.example`
- `README.md`
- `infrastructure/config.py`
- `infrastructure/database/repository.py`
- `infrastructure/lifecycle/job_tracker.py`
- `orchestration/tasks/clip_detection.py`
- `orchestration/tasks/rendering.py`

New or previously untracked files touched:

- `orchestration/v2_production.py`
- `orchestration/tests/test_v2_production.py`
- `services/portfolio_selection/constraints.py`
- `services/video_intelligence_graph/decision_trace.py`
- `services/video_intelligence_graph/models.py`
- `services/video_intelligence_graph/service.py`
- `services/video_intelligence_graph/versioning.py`

The working tree also contains substantial pre-existing Phase 2/3/4A work. Those files were preserved. No commit was created.

## 15. Evidence paths

- Legacy evidence: `C:\Users\rahul\AppData\Local\Temp\opencode\phase4b-real-legacy-20261029-1\legacy-evidence.json`
- V2 evidence: `C:\Users\rahul\AppData\Local\Temp\opencode\phase4b-real-v2-20261029-1\v2-evidence.json`
- Fallback evidence: `C:\Users\rahul\AppData\Local\Temp\opencode\phase4b-real-fallback-20261030-1\v2-evidence.json`
- Comparison summary: `C:\Users\rahul\AppData\Local\Temp\opencode\phase4b-real-comparison.json`
- Render probes: `C:\Users\rahul\AppData\Local\Temp\opencode\phase4b-rendered-probes.json`
- Real runner: `C:\Users\rahul\AppData\Local\Temp\opencode\run_phase4b_real.py`
- Comparison script: `C:\Users\rahul\AppData\Local\Temp\opencode\compare_phase4b.py`
- Render probe script: `C:\Users\rahul\AppData\Local\Temp\opencode\probe_phase4b_renders.py`
- Per-run logs: `pipeline.log` inside each isolated base directory

## 16. Acceptance verdict and next step

**Technical acceptance:** passed for local mode.

- The real production task path calls the real V2 engines.
- V2 decisions produced the persisted production clip records.
- IDs, ranges, selection order, and rendering evidence are traceable.
- Legacy fallback is explicit, observable, and still produces renderable clips.
- Persistence is atomic and prior clip records are preserved on failure.
- The production database and media were untouched.

**Content acceptance:** not passed / not yet evaluated by a human.

**Recommended next step:**

1. Human review the three rendered V2 clips listed above, especially the mid-sentence boundaries.
2. Decide whether boundary refinement needs a sentence-aware correction before default enablement. Do not silently patch it without tests and acceptance evidence.
3. Keep V2 opt-in (`HORIZON_V2_SELECTION_ENABLED=false`) until content review passes.
4. Verify Celery/Compose and speaker diarization separately when the environment permits.
5. Commit only after the review and any required boundary-quality work are complete.
