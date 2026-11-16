# Phase 5 - Speech-Aware Boundary Refinement and Word-Timed Captions

**Date:** 2026-10-30

**Status:** Implementation and deterministic tests pass. Isolated real-media V2 and forced-legacy runs completed with valid rendered output. Human editorial review is still pending. V2 remains opt-in and is **not** claimed production-ready.

## 1. Objective

Improve Studio Horizon's final clip boundaries and caption timing using the VIG transcript's actual word timings, while preserving the verified legacy fallback.

The work had two coupled parts:

1. Make boundary refinement speech-aware: avoid cutting words, complete the sentence containing an original boundary when allowed, respect duration/media/overlap constraints, and record why each boundary moved.
2. Build clip-relative caption events from real word timings when available, with explicit fallback and provenance when timing is missing or invalid.

V2 selection remains disabled by default (`HORIZON_V2_SELECTION_ENABLED=false`). The legacy fallback remains enabled by default. No production database or media directory was modified.

## 2. Guardrails observed

- No destructive Git operations, database resets, or broad cleanup.
- No writes to the production database or production media directories. Their last-write times still predate the verification runs.
- Real verification used isolated `HORIZON_STORAGE_BASE` directories and isolated SQLite databases.
- No dependencies or models were installed or downloaded.
- V2 remains disabled by default; the forced-legacy run is an explicit isolated verification mode.
- No commit was made.
- Measured boundary/caption properties are reported separately from editorial judgment.
- No statistical significance is claimed from one fixture and three clips.

## 3. What changed

### 3.1 Speech index and boundary engine

- `services/boundary_refinement/speech.py` (new) builds a validated, read-only word/sentence index from VIG transcript words. It:
  - rejects missing, non-finite, zero-duration, negative-duration, and out-of-media-range words;
  - records explicit warnings for skipped words;
  - groups words into sentence spans using punctuation and segment-level fallback;
  - exposes containment checks and natural-boundary classification.
- `services/boundary_refinement/signals.py` adds `sentence_start`, `word_boundary`, and validated `sentence_boundary` signals.
- `services/boundary_refinement/engine.py` now:
  - completes the sentence containing an original boundary when it is within the sentence-extension cap;
  - repairs boundaries that cut through a word;
  - keeps an existing natural boundary sticky instead of extending for its own sake;
  - filters boundary signals by direction;
  - clamps to media bounds and the authoritative minimum/maximum clip duration;
  - records speech evidence, original/final boundaries, decisions, and warnings in refinement metadata and the decision trace.
- `services/boundary_refinement/models.py` adds `max_sentence_extension`, sentence/word weights, proximity, and speech-aware toggles.

The sentence-extension cap is independent of the generic extension cap:

- generic refinement extension: `3.0s`;
- sentence completion: `8.0s` (`HORIZON_V2_MAX_SENTENCE_EXTENSION_SECONDS=8.0`).

### 3.2 V2 production wiring

- `orchestration/v2_production.py` passes the speech-aware policy into `RefinementConfig`, reconciles overlap after boundary movement, and persists `speech_boundary` in `RefinementTrace`.
- `infrastructure/config.py` adds `V2_MAX_SENTENCE_EXTENSION_SECONDS` with a default of `8.0`.
- `.env.example` and `README.md` document the new setting and its independence from the generic cap.
- V2 remains opt-in. The legacy fallback path is unchanged for boundary selection.

### 3.3 Clip-relative captions

- `services/video_rendering_engine/subtitle/word_timing.py` (new) builds phrase-level caption events from real transcript word timings:
  - selects words overlapping the final clip range;
  - clamps words crossing either clip edge;
  - groups words into readable events (max 6 words, 48 characters, 4.5 seconds by default);
  - preserves punctuation and sentence-final flushing;
  - skips invalid timestamps and reports a warning instead of fabricating a time;
  - emits clip-relative event times, not karaoke highlighting.
- `services/video_rendering_engine/contracts/editable_clip.py` adds `SubtitleEvent` and caption provenance fields on `SubtitleOverride`.
- `services/video_rendering_engine/rendering/orchestrator.py` prepares subtitles with evidence, normalizes/clamps events, prevents overlap, and exposes `caption_timing_source`, `caption_event_count`, and `caption_warnings` on `RenderResult`.
- `orchestration/tasks/rendering.py` loads the VIG transcript (with `transcript_json` artifact fallback), builds word-timed events, and disables word timing when caption text was manually edited.
- `services/video_intelligence_graph/decision_trace.py` exposes caption timing source, event count, and warnings on `RenderingTrace`.

Edited caption text is explicitly not treated as word-timed. It falls back to `text_estimate` and records that provenance.

### 3.4 Tests added or updated

- `services/boundary_refinement/tests/test_speech_boundaries.py` (11 tests)
- `services/video_rendering_engine/tests/test_word_timed_captions.py` (9 tests)
- `orchestration/tests/test_rendering_caption_evidence.py` (6 tests)
- `orchestration/tests/test_v2_production.py` (trace assertion for `speech_boundary` and word-timing availability; overlap-after-boundary-movement coverage)

The deterministic boundary cases cover:

- mid-word ending repair;
- mid-sentence start completion;
- natural sentence boundaries preserved;
- short highlight completing its sentence within the cap;
- missing word timings with segment fallback and no fabricated timestamps;
- maximum clip duration preventing sentence completion;
- media-end boundaries;
- invalid/out-of-bounds word timings skipped and reported;
- natural sentence end not extended into the next sentence;
- candidate near minimum duration completing its current sentence;
- original/final boundary traceability.

The caption cases cover:

- words crossing clip edges clamped correctly;
- invalid timestamps skipped without fabricated events;
- missing transcript fallback;
- word-timed events used when available;
- text-timing fallback when events are unavailable;
- invalid explicit events falling back with a warning;
- overlap normalization;
- render-result caption provenance;
- edited caption text not claiming word timing;
- disabled caption style producing no events;
- transcript artifact fallback and unavailable-transcript handling.

## 4. Deterministic verification

Commands:

```powershell
python -m pytest -q
```

Result:

```text
1753 passed, 14 warnings in 29.42s
```

Focused suite:

```powershell
python -m pytest services/boundary_refinement/tests/test_speech_boundaries.py orchestration/tests/test_v2_production.py orchestration/tests/test_rendering_caption_evidence.py services/video_rendering_engine/tests/test_word_timed_captions.py -q
```

Result:

```text
37 passed in 4.57s
```

The 14 warnings are pre-existing Pydantic serialization warnings from unrelated tests. No new test failures were introduced.

## 5. Real isolated V2 run

### 5.1 Fixture and environment

- Fixture: `C:\Users\rahul\AppData\Local\Temp\opencode\horizon-real-fixture\ac88_first60s.mp4`
- Duration: `60.066667s`
- Source: `1920x1080`, H.264, 30 fps, AAC stereo 44.1 kHz
- Transcript: 10 segments, 144 words, English, Whisper `base`/`int8`
- Valid speech index: 143 words, 8 sentence spans
- One zero-duration word (`I` at `2.58s`) was skipped with an explicit warning; no timestamp was fabricated.
- Isolated storage: `C:\Users\rahul\AppData\Local\Temp\opencode\phase5-real-v2-20261030-1`
- Isolated database: `sqlite:///C:\Users\rahul\AppData\Local\Temp\opencode\phase5-real-v2-20261030-1\horizon.db`
- Evidence: `C:\Users\rahul\AppData\Local\Temp\opencode\phase5-real-v2-20261030-1\v2-evidence.json`
- Run result: `completed`, wall time `115.17s`
- Selection: `selection_source=v2`, `v2_status=success`, 6 candidates, 3 selected
- Persisted layers: candidate generation, candidate evaluation, candidate ranking, portfolio selection, boundary refinement, decision trace

### 5.2 V2 boundary results

| Candidate | Original range | Final range | Duration | Start decision | End decision |
|---|---:|---:|---:|---|---|
| `p5_v2_7c1d2e3f_cg_topic_change_1` | 25.01-36.00 | 21.07-41.39 | 20.32s | `sentence_start` | `sentence_end` |
| `p5_v2_7c1d2e3f_cg_scene_visual_change_2` | 6.50-16.08 | 2.58-16.90 | 14.32s | `sentence_start` | `sentence_end` |
| `p5_v2_7c1d2e3f_cg_story_resolution_1` | 46.75-52.89 | 42.29-59.49 | 17.20s | `sentence_start` | `sentence_end` |

Measured properties:

- All 6 final boundaries coincide with valid word edges in the speech index.
- All 6 final boundaries coincide with sentence edges in the validated speech index.
- All durations are within the product policy of 5-60 seconds.
- Maximum pairwise overlap ratio: `0.0`.
- Duplicate ranges: `0`.
- Total selected duration: `51.84s`.
- All three refinement traces contain `speech_boundary`.
- All three speech traces report `sentence_completed=true` for both boundaries.
- The only speech warning is the expected skipped zero-duration word.

The V2 clips complete the sentences containing their original boundaries. When an original clip crosses a sentence break, the result spans two complete sentences. They do not continue into the sentence after the last containing sentence. The total added context versus the original candidate ranges is `4.74-11.06s`; whether that added lead-in/tail is editorially desirable is a human-review question, not a measured quality claim.

Clip 2 starts at `2.58s`, which is the sentence start in the validated index. Because the zero-duration `I` is skipped, the first valid caption word is `have`, so its caption begins `have seven...` rather than `I have seven...`. This is an explicit data limitation, not a fabricated timestamp.

### 5.3 V2 caption and render evidence

All three V2 renders used `caption_timing_source=word_timestamps`:

| Candidate | Caption events | Output duration | Caption warning |
|---|---:|---:|---|
| `...topic_change_1` | 11 | 20.333333s | skipped 1 invalid transcript word |
| `...scene_visual_change_2` | 7 | 14.333008s | skipped 1 invalid transcript word |
| `...story_resolution_1` | 8 | 17.200000s | skipped 1 invalid transcript word |

The warning is emitted by the caption builder while validating the full transcript. Only clip 2 is actually affected by the skipped zero-duration word; clips 1 and 3 do not contain it. The warning is conservative and explicit rather than clip-specific.

ASS validation:

- Every event is within `[0, clip_duration]`.
- Events are non-overlapping.
- Event text exactly matches the selected valid transcript words, including punctuation.
- Builder events use millisecond precision; ASS timestamps are centisecond-rounded. The maximum observed difference is `0.010s` (validation tolerance `0.011s`).
- Clip 1: 11 events, first start `0.00`, last end `20.32`.
- Clip 2: 7 events, first start `0.00`, last end `14.32`.
- Clip 3: 8 events, first start `0.00`, last end `17.19`.

Caption files are under:

`C:\Users\rahul\AppData\Local\Temp\opencode\phase5-real-v2-20261030-1\rendered_clips\p5\p5_v2_7c1d2e3f\subtitles\`

### 5.4 V2 media validation

`ffprobe` and full-decode checks passed for all three V2 outputs:

- Container: MP4
- Video: H.264 High, `1080x1920`, `yuv420p`, 30 fps
- Audio: AAC LC, 44.1 kHz, stereo
- Full decode: clean, no errors
- Output durations: `20.333333`, `14.333008`, `17.200000` seconds
- Audio durations match the requested clip ranges; video duration differs by at most one frame (about 13 ms) due to frame rounding.

### 5.5 Frame review

Nine frames were extracted at 25%, 50%, and 75% of each V2 clip:

`C:\Users\rahul\AppData\Local\Temp\opencode\phase5-real-v2-20261030-1\review_frames`

Observed:

- Captions render at the bottom of the 1080x1920 frame.
- No obvious caption clipping or out-of-frame text in the sampled frames.
- The source fixture already contains burned-in captions and watermarks, sometimes near the lower third. This makes it difficult to isolate the renderer's visual quality from the source's own overlays.
- No human editorial judgment was made about whether the selected moments, framing, or added context are the best choices.

## 6. Forced-legacy comparison

A second isolated run used the same fixture and the legacy selection path:

- Storage: `C:\Users\rahul\AppData\Local\Temp\opencode\phase5-real-legacy-20261030-1`
- Evidence: `C:\Users\rahul\AppData\Local\Temp\opencode\phase5-real-legacy-20261030-1\legacy-evidence.json`
- Config: `v2_selection_enabled=false`, `v2_status=disabled`, `selection_source=legacy`
- Run result: `completed`, wall time `124.56s`
- No boundary refinement layer or decision trace is produced by the legacy path.

### 6.1 Legacy boundary results

| Candidate | Range | Duration | Boundary observation |
|---|---:|---:|---|
| `171105f9ada74c7f` | 0.24-15.24 | 15.00s | Starts at a sentence/word start; ends 40 ms into `and` (15.20-16.08), mid-word and mid-sentence. |
| `c140b2819ecdc666` | 37.08-52.08 | 15.00s | Starts 10 ms inside `switching` (36.75-37.09); ends 30 ms before `based` ends (51.87-52.11); both mid-sentence. |
| `c89632102c4c19af` | 30.08-50.08 | 20.00s | Starts 10 ms inside `bunch` (29.95-30.09); ends 350 ms into `whose` (49.73-50.53); both mid-sentence. |

Measured comparison:

| Property | V2 | Legacy |
|---|---:|---:|
| Final boundaries on exact word edges | 6/6 | 1/6 |
| Final boundaries on sentence edges | 6/6 | 1/6 |
| Maximum overlap ratio | 0.0 | 0.8667 |
| Maximum overlap duration | 0.0s | 13.0s |
| Duplicate ranges | 0 | 0 |
| Total selected duration | 51.84s | 50.00s |
| Decision trace | 6 layers + rendering | none |
| Caption timing source | word timestamps | word timestamps |

The legacy overlap is between `c140b2819ecdc666` (37.08-52.08) and `c89632102c4c19af` (30.08-50.08): 13.0 seconds of overlap, 0.8667 of the shorter clip. The configured V2 maximum overlap ratio is 0.3.

Legacy captions also used word timestamps and passed ASS bounds/text validation:

- 8, 9, and 11 events respectively;
- all events within their clip durations;
- event text exactly matches the selected valid transcript words;
- outputs are H.264/AAC, 1080x1920, 30 fps, and decode cleanly.

This comparison is behavioral. It shows that the V2 path corrected measured word/sentence boundary and overlap defects in this fixture. It does **not** establish that V2 selects better editorial moments or that V2 is production-ready.

## 7. Editorial-quality evaluation

### 7.1 Measured properties

- V2 final boundaries are word- and sentence-aligned in the validated speech index.
- V2 clips are disjoint and within the 5-60 second duration policy.
- V2 caption events are clip-relative, non-overlapping, within duration, and derived from actual word timestamps.
- V2 rendering is technically valid and fully decodable.
- V2 traceability includes original and final boundaries, boundary decisions, speech evidence, and caption provenance.
- Legacy fallback still renders and remains functional, but retains mid-word/mid-sentence boundaries and high overlap in this fixture.

### 7.2 Human editorial judgment still pending

The following were **not** measured or claimed:

- whether the V2-selected moments are the strongest hooks, punchlines, or story beats;
- whether the added sentence context improves or dilutes each clip;
- whether clip 2's missing `I` caption is acceptable;
- whether the framing/crop is editorially appropriate;
- whether the source's burned-in captions/watermarks interfere with the rendered captions in practice;
- whether V2 is better than legacy for audience retention or engagement.

One fixture and three clips are not enough for statistical claims. No editorial score was invented.

## 8. Limitations and remaining risks

1. **Zero-duration word handling:** The `I` at `2.58s` has no valid duration. It is skipped with a warning, so clip 2's caption begins with `have`. This is explicit and avoids fabricated timing, but it is a visible caption limitation.
2. **Sentence completion can add substantial context:** The real V2 clips added `4.74-11.06s` versus their original candidates. The extensions stay within the per-boundary 8.0s cap and stop at the sentence containing each original boundary; when an original clip crosses a sentence break, the result can span two complete sentences. Human review should decide whether the added lead-in/tail is desirable.
3. **Single fixture:** Only one provenance-verified real fixture was evaluated. Results are not statistically representative.
4. **Legacy fallback remains imperfect:** The legacy path still cuts words/sentences and can create large overlaps. This is intentional preservation of the existing fallback, not a regression introduced by V2.
5. **Source overlays:** The fixture contains burned-in captions/watermarks, which complicates visual quality review.
6. **Speaker/emotion diversity unexercised:** Speaker diarization dependencies (`torch`, `torchaudio`, `pyannote.audio`, `librosa`, `sklearn`, `scipy`, `soundfile`) are unavailable, so speaker/emotion diversity was not tested.
7. **Docker/Celery unverified:** The Docker daemon is unavailable, so Celery/Compose execution was not verified.
8. **No human listening test:** Boundary alignment is measured from transcript timestamps; no human listening pass was performed.
9. **Semantic intent is indirect:** Boundary refinement does not receive an explicit intent label. Candidate intent is preserved through the original candidate range, anchor stickiness, and semantic boundary signals. Human review should confirm that sentence completion does not dilute the intended hook or story beat.
10. **V2 remains opt-in:** V2 is disabled by default and should not be treated as production-ready from this evidence.

## 9. Reproduce

Run the deterministic suite:

```powershell
python -m pytest -q
```

Run isolated V2 verification:

```powershell
python C:\Users\rahul\AppData\Local\Temp\opencode\run_phase4b_real.py `
  --mode v2 `
  --base C:\Users\rahul\AppData\Local\Temp\opencode\phase5-real-v2-20261030-1 `
  --video-id p5_v2_7c1d2e3f `
  --clip-count 3
```

Run forced legacy comparison:

```powershell
python C:\Users\rahul\AppData\Local\Temp\opencode\run_phase4b_real.py `
  --mode legacy `
  --base C:\Users\rahul\AppData\Local\Temp\opencode\phase5-real-legacy-20261030-1 `
  --video-id p5_legacy_4d8a1b2c `
  --clip-count 3
```

Inspect a rendered file:

```powershell
ffprobe -v error -show_entries format=duration:stream=codec_name,profile,width,height,pix_fmt,r_frame_rate,sample_rate,channels -of json <file.mp4>
ffmpeg -v error -i <file.mp4> -f null -
```

Extract a review frame:

```powershell
ffmpeg -ss <seconds> -i <file.mp4> -frames:v 1 -y <frame.png>
```

## 10. Recommendation

- Keep V2 disabled by default until human editorial review is complete.
- Review the three V2 clips and the legacy clips with sound and visual context; judge hooks, punchlines, framing, and added context separately from the measured boundary metrics.
- Run additional provenance-verified fixtures before making any quality or retention claim. Compare boundary alignment, overlap, duration, caption provenance, and render health across cases.
- Decide whether the 8.0s sentence-extension cap is too permissive for long sentences; the real clips show total extensions up to 11.06s across two boundaries.
- Decide whether zero-duration words should remain skipped or be merged into an adjacent caption event with explicit provenance. The current behavior is explicit and non-fabricating, but it can omit a spoken word.
- Add speaker/emotion coverage and Docker/Celery verification when those environments are available.
- Do not commit automatically. The working tree contains extensive pre-existing changes and must be reviewed deliberately.
