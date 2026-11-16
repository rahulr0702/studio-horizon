# Project Status & Session Handoff

_Last updated: 2026-11-16 (Phase 1 cycle 5: reliability foundation, 14-video real-world evaluation; awaiting owner review)_

## Phase 1, cycle 5 (2026-11-15 → 16): awaiting owner review, nothing committed

Full evidence: `docs/VIDEO_INTELLIGENCE_EVALUATION.md` §11 (14 videos) and §12
(reliability). Everything was verified on the isolated `reeliq-verify` stack.

**Done (implemented, tested, verified on real videos):**
1. **Resource separation**: the `worker` service (download, clip selection,
   export; concurrency 2) and the new `worker-media` service (normalise,
   transcribe, analyse, render; concurrency 1; Whisper 4 threads). Same image.
   * Before: 2/10 jobs completed, ≥ 6 OOM kills, heartbeat gaps of 79–118 s.
   * After: **12/12 completed, 0 OOM kills, longest heartbeat gap 20.4 s**.
   * Transcription took 22–65 min before and 1.7–6.2 min after.
2. **Stuck-job bugs fixed**, each with a failing-without-fix regression test:
   * hard time-limit kill → the job stayed "transcribing";
   * partial render → the job stayed "exporting";
   * lost lock on the current run → the job stayed running.

   One failed heartbeat call no longer drops the lock.
3. **Punctuation repair** (`transcriber._repair_punctuation`): a collapsed
   transcript (more than 60 words per sentence end) is re-decoded with a
   punctuated prompt and kept only if the words are unchanged within 5 %. On
   the podcast, 5 → 269 sentence ends. Not a default, because as a default it
   cut punctuation on a normal interview.
4. **Face framing**: two-shot tiling and a presenter-inset rule.
   **Sectioning**: explicit headings split sections (two_geeks now selects
   whole sections).
5. Tests: backend **2,381 passed, 75 skipped**; frontend 93 passed (unchanged).

**Close-out (2026-11-16), verified on the real Docker workers** (evaluation doc §12.5):
* **Worker restart mid-render**: 70 s with an immediate requeue (before: SIGKILL
  and an 81 min wait). Fix: `ulimits: core: 1`. A child SIGQUIT handler was
  measured and removed: it did not help.
* **Stuck-job reconciler** (`api/services/stuck_jobs.py`):
  * a SIGKILLed worker's job was recovered in 9.3 min;
  * on deploy it ended 7 old stuck jobs and auto-retried 1 recent one;
  * at most 2 automatic retries, owned jobs only.
* **Status reporting**: "Waiting for a free worker" instead of a false "Rendering".
* **Transcript reuse**: only transcripts from the same model, compute type and
  decoder version are reused.
* Tests: backend **2,392 passed, 75 skipped**; frontend **94 passed**; build OK.
* Before deploying, the 4 orphaned run-2 test jobs were *cancelled* through the
  API, so they would not be auto-retried.

**Committed** as `492455f` on branch `cycle-5`, after a full diff review: no
secrets, no temporary files, docs kept. Not pushed. `build_docker.bat` and
`fix_docker.bat` are debugging leftovers and were left out (untracked).

**Downloaded-media reuse (cycle 6 prerequisite): fixed and verified.**
`acquisition._reuse_download`: a YouTube retry reuses the media this job
already downloaded and registered, when its size still matches. Normalisation's
`master.mp4` is never fed back in. On the real stack, the job that failed with
HTTP 403 was retried: "Reusing downloaded media; not downloading again", then
completed with 5/5 clips. Uncommitted.

**Found, not fixed:**
* `orchestration/recovery/artifact_reuse.py` is still dead code (unused). Remove
  or wire it up later.
* **Selection quality (the main product gap)**:
  * calls to action rank #1 (sociology, ielts, qprompt);
  * 37 % of speech clips are under 15 s, and 5 of 12 #1 clips are fragments;
  * on speech, clips miss the replay peaks (lift 0.58–0.94).
* **No loudness normalisation**: −6.8 to −30.8 LUFS; 7 of 69 clips within
  −16 to −12 LUFS.
* Rendering is now the throughput bottleneck: 82–294 s per clip.
* Whisper base WER is 12.7–16.7 % against human subtitles.
* yt-dlp warns that there is no JavaScript runtime, and the subtitle fetch
  hit HTTP 429: a download reliability risk.
* `artifact_manager` read/copy/delete swallow errors (unused in production);
  `storage_logger` silently drops failed metrics.

**Intelligence status (honest):**
* **Measured**: speech, VAD, energy, shot cuts, faces.
* **Text heuristics**: topics, rhetoric, the "emotion" engine (keyword
  lexicon) and the "story" engine.
* **Absent**: embeddings, any LLM, diarization in production, prosody, audio
  events, visual semantics, audience data.

**Cycle 6 plan:** `docs/CYCLE6_PLAN.md` (architecture, modules M0–M8, models,
evaluation, acceptance criteria, risks). **Awaiting owner approval; nothing
implemented.**

**Uncommitted:** all cycle 2–5 work (see `git status`). A commit needs owner
approval.

## Phase 1, cycle 4 (2026-11-14)

Status key: **implemented** (code exists) · **tested** (automated tests) ·
**verified** (real browser and/or real video on the isolated stack) ·
**planned** · **research-required**.

**1. Real-browser acceptance of the caption editor: verified.** Full record in
`docs/BROWSER_ACCEPTANCE_CYCLE4.md`. Real Chrome against the isolated stack,
fresh account, real upload. 30 defects were found, of which **26 were fixed
with regression tests**, including:
- **three blockers:** the project page stuck on "Loading…"; an invalid caption
  time blanked the page; the error screen itself crashed;
- **two caption systems:** untouched clips exported with the old theme while the
  editor previewed another;
- **preview ≠ export framing;**
- **a stale grouping in the editor;**
- **a conflict dialog that lost edits;**
- **four-line captions;**
- **false loudness reasons.**

Every listed interaction now works in the browser, and the exported MP4s match
the preview frame by frame for the checked frames, across all three presets.
Open (minor): the server file name is shown instead of the upload's name; the
"why" excerpt ignores caption corrections; scope grouping isn't previewed before
"Apply"; undo history is per page visit.

**2. One caption engine (implemented, tested, verified).**
- Every captioned render uses the caption document. The style chosen at project
  creation maps to a preset (Clean → clean, Bold → creator bold, Shorts/Reels →
  karaoke).
- "No captions" and hand-edited old caption copy keep the old path, so no data
  is lost.
- The old caption controls are replaced by "Burn captions" plus Format.
- The automatic layout decision is recorded in the quality report, and the
  editor previews the same framing.

**3. Creator Workspace: design only, not built.** `docs/design/CREATOR_WORKSPACE.md`
covers the architecture, components, flows, responsive strategy, editing state,
timeline roadmap, design system (tokens, themes, accent) and phased plan W1–W5.
It is grounded in measurements: the editable preview sits 1,847 px down the
page on a narrow screen, and 177 colour literals plus 46 font sizes bypass the
tokens.

**4–5. Intelligence evaluation (framework implemented and tested; benchmark
verified on 6 real videos).** See `docs/VIDEO_INTELLIGENCE_EVALUATION.md`:
- `services/benchmark/clip_evaluation.py` covers 13 dimensions. Human-only ones
  (hook, coherence, usefulness) stay "unrated", and there's no blended score.
- The dataset is `services/benchmark/datasets/real_videos_cycle4.json`. Its
  reference moments were annotated by Claude (AI) and are **provisional**.
- **Result:** 27/27 exports are technically sound, but by reading, about half
  the clips are editorially weak:
  - narrative cut mid-idea;
  - "she/he" openings;
  - set-up endings;
  - chorus repeats (6 of 10 music clips);
  - a sponsor tagline chosen;
  - vlog reference recall 0/5;
  - every vlog clip centre-cropped through the speaker's face.
- **Not professional video intelligence yet.** Missing categories: real podcast,
  interview, lecture, screen recording, multi-speaker.
- **Fixed and re-verified on real output:** loudness reasons now use power
  averages (no false "−4.8 dB" claims), and endings on a set-up sentence are
  penalised.

**6. Transcription and face tracking.**
- **Whisper:** base stays, now with stronger evidence. At 4 concurrent workers,
  60 s of real speech takes 32–42 s per job with base and 102 s with small, and
  1.3 GiB vs 1.9 GiB of memory with signs of memory pressure. Small also
  returned **1 sentence end against base's 9** on the same speech, which would
  break sentence-based clip boundaries.
- **MediaPipe 1.2.3: measured in an isolated venv, not integrated.**
  - It works with the project's numpy 2.4.6. An older pin, 0.10.21, would have
    downgraded numpy; that install was stopped before it changed anything.
  - It adds about 72 MB plus opencv-contrib and matplotlib (venv total 301 MB).
  - Speed and memory: 17–71 ms per 1080p frame, +92 MiB.
  - Detection rate: 85% on the talking-head vlog, 40% on the music video (the
    short-range model).
  - Fixed in the dormant code: the face crop is now in source pixels (it was
    in output space, which would have produced an invalid crop), and the
    import is now optional.
  - Demonstrated on a real frame: the centre crop cuts the face; the face crop
    centres it.
  - Wiring it into rendering and adding it to the worker image is the next step.

Tests: backend 2348 passed, 75 skipped, 0 failed; frontend 89 passed; Vite build OK. New this
cycle: StrictMode app harness; a caption-editor component test file (crash,
weight, conflict, error screen); evaluation framework (7); API caption tests
(unified contract, preset reporting, regroup); evidence (pause-biased
loudness); generator (set-up ending); layout recording; face crop space;
clean two-line cap. The Python/JS parity fixture was regenerated (135 cases).
Isolated stack rebuilt 3×, and the guard confirmed nothing outside it changed
each time.

**Owner decisions:**
1. Integrate MediaPipe into the worker image (+~200 MB).
2. Review or replace the AI-annotated reference moments.
3. Provide permitted podcast, interview, lecture, screen-recording or
   multi-speaker videos.
4. Earlier items: commit plan, stack teardown, transcript scrub, cookie file.

**Next cycle (proposed):**
- face-aware crop (priority 1);
- music lyric redundancy and section alignment (2);
- pronoun context guard (3);
- design-system phase W1;
- topic segmentation research (4).

## Phase 1, cycle 3 (2026-11-14)

**Cycle 2 validation (real videos, isolated stack).** The cycle-2 "speech-only
loudness" fix did **not** work: every clip of the 100 s demo still read
"quieter than ~88 %". Two causes, both fixed: the clip mean included its
own pauses (reference did not), and percentiles exaggerate tiny differences —
FFmpeg measured all sections of that video within 1 dB (−22.9 … −23.8 dB).
Loudness is now a dB offset from the median speech level (±15 % max at
6 dB, reason only from 3 dB). Chorus detection: speech videos are labelled
`speech`, so it is off for them, and forcing it finds 0 repeated lines;
limitation: talk over loud music is labelled vocals/music and could be
boosted if a line is repeated 3×.

**Caption engine (implemented, tested, real-export verified)** —
`services/caption_engine/{model,ass}.py`, `api/routers/captions.py`:
- word-anchored document per clip (`edits_json["captions"]`: version,
  document, style_overrides); text edits keep the spoken timing of unchanged
  words; cue timing edits stay inside neighbours; trims rebase the document
  (edits kept, newly included words added); positions are frame fractions;
- 3 presets that render differently: **clean** (Lato Bold, sentence
  chunks ≤ 2 lines on a box, fade), **karaoke** (Poppins ExtraBold, phrase,
  the spoken word lit in time), **creator_bold** (Anton caps, short chunks,
  keyword colour, pop-in); every property customisable and validated;
- platform safe zones (TikTok/Reels/Shorts/master) clamp the box; balanced
  line breaking (no orphans);
- scopes: clip, selected clips, project (`PATCH /jobs/{id}/caption-style`);
  a project change never deletes clip overrides — the response lists clips
  keeping their own value; `apply_to_customised` replaces them explicitly;
  `POST /clips/{id}/captions/reset-style`; compare-and-set saves (409 on
  concurrent edits); a project style reaches clips never opened in the editor;
- fonts: OFL 1.1 Poppins, Lato, Anton in `assets/fonts` (licences included),
  served at `/api/v1/fonts` to the browser and passed to libass as
  `fontsdir` — the same files for preview and export.

**Caption editor (implemented, unit-tested, built — NOT yet exercised in a
real browser)** — `frontend/src/components/CaptionEditor.jsx`,
`src/lib/captionLayout.js`, `src/lib/useHistory.js`, wired into
`pages/ClipEditor.jsx`: source video under a live caption overlay with the
export's layout rules; click to select, drag to move, handles for width and
size; per-cue text/timing editing and per-word emphasis; full style panel;
scope selector with reset; undo/redo (buttons, Ctrl+Z / Ctrl+Shift+Z);
autosave (1.5 s) with status; local draft recovery after refresh; 409 →
reload prompt. Parity: 135 layout cases generated by the Python renderer are
replayed by the JS preview in the frontend tests.

**Quality gate on every export** — `services/video_rendering_engine/quality.py`,
called from the render task; sidecar `<mp4>.quality.json`, exposed as
`quality` on clips. Rejects (clip marked failed with the reason): no video,
wrong frame size, wrong length, audio/video desync > 0.15 s. Warns: no
audio, cut through a word, missing captions on speech, captions outside the
safe zone, black (≥ 20 %) or frozen (≥ 50 %) video. Found and fixed while
building it: fit-blur exports had a non-square SAR (10240:10239) → `setsar=1`.

**Real export evidence** (isolated stack, scratchpad `p3/e2e_captions*/`):
edit after render → persisted → project preset change with one clip keeping
its colour → re-export → both MP4s 1080×1920, A/V within 0.02 s, quality gate
passed. Watching both clips end to end (1 frame/s contact sheets) showed the
edited word, the custom colour and position, keyword highlights and captions
following speech — and exposed a real bug: the untouched clip still used the
old caption path. Fixed (project style now reaches every clip) and re-run.

**Whisper base vs small** (scratchpad `p3/whisper_bench.py`, TTS ground
truth with exact word times + real excerpts):

| | base | small |
|---|---|---|
| WER, clean speech / podcast / speech over music | 0 / 0 / 0 | 0 / 0 / 0 |
| word start error, median / p90 | 48–60 / 135–150 ms | 40–45 / 115–145 ms |
| decode time (53 s audio) | 7.7 s | 21.5 s |
| peak RAM | 334 MiB | 716 MiB |
| real vlog excerpt | "focus sets", "the early 20s" | "old cassettes", "their early 20s" |
| real song excerpt | "very last day", "a heart" | "very next day", "my heart" |

Both mishear "save me" as "set me". **Production stays on base** (one-line
switch `HORIZON_WHISPER_MODEL=small`): small is clearly better on hard real
audio but ~2.9× slower and 2.1× memory; at worker concurrency 4 on this
7.3 GB host that is ~2.9 GB of models. Owner decision.

Tests: 2333 backend passed, 75 skipped, 0 failed; frontend 85 passed.
New: `services/caption_engine/tests/` (10), `api/tests/test_captions.py` (10),
`services/video_rendering_engine/tests/test_quality.py` (3), evidence tests
updated/added; `orchestration/tests/test_v2_production.py` stubs the quality
gate (its fake renderer writes no MP4). Backups: scratchpad `checkpoint-preP3/`.

**Not done / not verified (honest)** _(cycle 4: now browser-verified, see above)_: the editor had not been driven in a
real browser (drag/resize/autosave were built and unit-tested, not clicked);
the dB loudness rule is unit-tested and checked against FFmpeg levels but not
re-run through the stack; no new benchmark videos for podcasts, interviews,
education, multi-speaker or screen recordings (none permitted yet) — so no
claim of improved usefulness for those categories; face tracking still
blocked on the dependency decision; the UI redesign has not started.

## Phase 1, cycle 2 (2026-11-14)

**V2 audit (investigated before building anything new).** Every job already
runs VIG extraction + 6 intelligence engines; only V2 reads them, and V2 is
off. Run on 4 real jobs in the isolated stack (scratchpad `p2/v2_vs_legacy.py`):
- V2 **failed on 3 of 4 uploads**: candidate IDs (`<32-hex>_cg_topic_high_value_explanation_1`)
  exceed the 64-char `clip_id` column, so enabling V2 would silently fall
  back to legacy. **Fixed** (`services/candidate_generation/strategies.py`:
  long IDs become `cg_<sha1-24>_<n>`; short IDs unchanged; test added).
- Where V2 ran (Wham!) it used the *interview* policy on a music video and
  picked 8–9 s clips at ranks #21/#24 for diversity; reasons are internal
  scores. **Decision: legacy stays the production path**; V2 is not better
  on this evidence.

**Measured evidence in production ranking** (`services/clip_detection_engine/evidence.py`,
wired in `orchestration/tasks/clip_detection.py`, legacy path only; no-op
when VIG layers are missing). Only VIG-measured signals are used:
- edges moved onto a shot change when the clip would open/close on a
  < 0.6 s flash of another shot, never inside a word;
- loudness percentile, ±15 % max, compared with the speaker's own speech
  (music: whole track);
- dead air: speech clips with < 60 % speech are lowered (not music);
- chorus/hook: lyric lines sung ≥ 3 times; clips containing them +20 %;
- instrumental time windows snap to shot changes within 5 s.
Every adjustment appends a plain reason ("contains the hook "last
christmas i gave you my heart" (sung 10 times)").

Real result (isolated stack): Wham! top clip is now the hook (was a verse
fragment); 2 of the top 4 carry the chorus reason. Speech videos: same
sentence-aligned clips. Found and fixed on that run: speech loudness was
compared with the whole track, so every clip of the 100 s demo read
"quieter than ~80 %"; now compared within speech (unit-tested; not yet
re-run on real media).

**Framing** (`services/video_rendering_engine/crop/layout.py`, `ffmpeg/command_builder.py`,
`ffmpeg/filter_graph.py` `RawFilter`, `RenderSettings.layout`, `PATCH /clips/{id}` `layout`):
- `fit_blur`: whole frame over a blurred fill of itself; `fill`: the old
  aspect-fill crop; `auto` (default) measures the share of edge detail
  outside the 9:16 strip on 5 frames and fits above 0.75 (calibrated on 4
  videos: slides 0.78–0.80, talking head / music 0.57–0.67; shortcut,
  recalibrate on the benchmark). An explicit crop always fills.
- Real render of the slide clip: auto chose `fit_blur` (0.781), FFmpeg
  rendered 1080×1920 / 17.4 s, the whole slide is readable (was "…ding").
- Face/subject tracking: detector + tracker code exists but **MediaPipe is
  not installed and nothing calls it** — dependency decision for the owner.

**Caption + workspace design**: `docs/design/CAPTION_DOCUMENT_AND_WORKSPACE.md`
(word-anchored caption document, project style + clip overrides, scopes
clip/selected/project, preview/export parity, safe zones, versioned API,
undo/autosave, timeline). **Design only — not implemented.**

Tests: 2308 passed, 75 skipped, 0 failed. Added
`services/clip_detection_engine/tests/test_evidence.py` (8),
`services/video_rendering_engine/tests/test_layout.py` (4), candidate-ID
test in `services/candidate_generation/tests/test_engine.py`.
Backups: scratchpad `checkpoint-preP2/`.

Not done this cycle (honest): caption document implementation; face
tracking; Whisper small comparison; full human viewing of clips; benchmark
videos for podcasts/interviews/education/multi-speaker (owner to provide).

## Current state

- **Branch:** `master`. Large uncommitted working tree carried over from
  earlier sessions (366 entries now; Phase 1 cycle 1 added the files listed
  below). **Nothing has been committed, staged or discarded.** Committing
  needs the owner's approval.
- **Tests:** `2333 passed, 75 skipped, 0 failed`, frontend 85 passed (2026-11-14, cycle 3,
  `.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider`, ~135 s). The
  new skip is the real-fork test, which needs Linux (`os.fork`).

## Phase 1, cycle 1 (2026-11-14): why clips were bad, and the fixes

Reproduced on real media already on this machine (user-processed earlier:
Wham! "Last Christmas" 278 s, Rick Astley 213 s, a 547 s talking-head
vlog, a 100 s narrated demo, a 60 s football chant). The motivational video
from the owner's test was not on disk; the two speech videos reproduce its
symptoms.

**Root causes found**

| Symptom | Root cause | Evidence |
|---|---|---|
| Music video: "No speech detected", even 30 s clips, last clip 8 s | Silero VAD (`vad_filter=True`) discards singing over music. Whisper returned **0 segments**; the task then cut blind 30 s windows and burned the placeholder text in as the caption | Same base model on the Wham! audio: VAD on = 0 segments (2.3 s); VAD off = 45 segments of correct lyrics (27.8 s). Rick Astley: same |
| Speech clips ~15 s, start/end mid-sentence | Production uses the **legacy** detector (V2 is opt-in, off). Its candidates were fixed 15/20/30/45 s sliding windows that never snapped to words or sentences; 15 s windows dominated the pool (18 of 25 ranked) and won | Top 5 of 2 speech videos: 9/10 exactly 15 or 20 s; **1/10** ended on a sentence; **7** edges cut through a word |
| Sung captions missing words | 12% of Whisper words on sung audio have zero length; every caption/boundary consumer skips them | 40 of 334 words on Wham! ("I", "a", "away") |
| Same moment delivered twice | final selection kept overlapping alternatives | chant: 4 of 5 clips inside 18.8–35.3 s; Wham!: two clips starting at 188.46 s |
| Last clip longer than the video | padding not clamped to media end | 100 s video: clip requested to 100.42 s |

**What changed**

| Change | Files |
|---|---|
| VAD keeps < 10% of a ≥ 20 s track → decode again without VAD; Whisper's own hallucination rule (no_speech > 0.6 and logprob < −1) applied; "[Music]"/"♪" annotations dropped as text and counted as evidence | `services/transcription_engine/transcription/{transcriber,segment_processor}.py`, `config.py` (`HORIZON_WHISPER_VAD_RETRY_COVERAGE`, `HORIZON_WHISPER_VAD_RETRY_MIN_SECONDS`) |
| Transcript records `speech_detection`: `speech`, `vocals_or_speech_over_music`, `instrumental_music`, `sparse_speech`, `no_speech`, with method and coverage. **Heuristic** (VAD vs no-VAD gap + Whisper annotations), not a trained audio classifier | `contracts/transcript_contracts.py` (optional field; old transcripts load) |
| Zero-length words get a span up to the next word (≤ 0.1 s) | `segment_processor.py` |
| Candidates are runs of **whole sentences**; 15/20/30/45 s are soft targets only. Long unpunctuated sentences (lyrics) split at ≥ 0.5 s pauses and labelled "lines". Primary cluster clips snap to sentence edges (outward ≤ 8 s, else inward); padding never pulls in part of a neighbouring word or passes the media end. Reuses `boundary_refinement/speech.py` | `services/clip_detection_engine/segmentation/clip_generator.py` |
| Explained penalties (× 0.85, reason recorded): clip opens on a connective ("and", "but", "which"…); clip ends on a question the speaker answers within 3 s | same |
| Excerpt/caption text built from the transcript words inside the final clip range | same |
| Delivered set drops a clip sharing > 50% of the shorter clip with a better one; fewer clips is stated in the existing note, never padded | `orchestration/tasks/clip_detection.py` |
| No-transcript fallback: empty caption (no placeholder burned in); reason says what was heard and that order is timeline, not quality | same |
| Reproducible boundary benchmark: `python -m services.benchmark.clip_boundaries <transcript.json>...` | `services/benchmark/clip_boundaries.py` |

Tests added: `services/clip_detection_engine/tests/test_sentence_boundaries.py` (6),
`services/transcription_engine/tests/test_vad_retry.py` (12),
`orchestration/tests/test_clip_selection_duplicates.py` (2),
`services/benchmark/tests/test_clip_boundaries.py` (1). The boundary and VAD
tests fail on the pre-change code (checked by swapping the backups in).
Backups of every touched file: scratchpad `checkpoint-preP1/`.

**Before / after (top 5 per video, legacy detector, same transcripts)**

| Video | Before | After |
|---|---|---|
| 547 s vlog | durations 15,15,15,15,20; ends on sentence 1/5; 3 word cuts | 20.8, 42.3, 14.6, 15.1, 10.8; ends on sentence 5/5; 0 word cuts |
| 100 s demo | 15,15,15,30,20; ends on sentence 0/5; 5 word cuts | 17.4, 18.4, 12.1, 15.8, 32.6; 5/5; 0 |
| Wham! | 0 words; ten 30 s windows, caption "No speech detected in this portion." | 334 words of lyrics; 5 non-overlapping clips 12–44 s on line edges; real lyric captions |
| Rick Astley | 0 words; time windows | 406 words; top clip is the chorus (21.6 s) |
| Speech videos, transcription cost | — | unchanged (no retry; identical segment and word counts) |

**Real end-to-end runs (isolated `reeliq-verify` stack, upload → render)**:
all jobs completed, 27/27 clips rendered within 0.4 s of the requested
length. Wall time on this host (CPU, base model, other load present):
100 s → 179 s; 60 s → 148–283 s; 278 s song → 494–769 s (two decodes);
547 s → 612 s. Worker peak memory 1.5–2.4 GiB. Evidence: scratchpad
`p1/realvideo*/` (reports + MP4s), `p1/after.json`.

**Manually inspected (frames, not full viewing):** caption at 9 s of the
100 s demo clip matched the spoken words at that source time (in sync on
that sample). Problems seen: the 9:16 **centre crop cut off the slide text**
of a landscape screen recording; the default `tiktok` caption style shows
one small word at a time in the bottom ~8%, inside the TikTok/Reels UI zone.

**Still not good / not done (honest list)**
- Lyric accuracy with `base` is mediocre ("to step me from tears" for "to
  save me from tears"). Whisper `small` is not downloaded; comparison pending.
- Ranking is still the legacy text heuristic (density, pacing, hook words).
  It has no visual signal, no topic/semantic model, no chorus/repetition
  model for music. Pure instrumental video still gets time windows.
- Clip "explanations" are the rule reasons above, not semantic summaries.
- Captions are still burned-in from `caption_text` + `caption_style`;
  structured, editable caption documents (P4) are not started.
- No full human viewing of the rendered clips yet.
- Old stored transcripts keep their zero-length words until re-transcribed.
- **Docker:** verified end to end on the ISOLATED `reeliq-verify` stack only
  (Postgres 16, Redis 7.4, API, Celery worker) at worker concurrency 1, 2
  and 4. The development stack (`studio-horizon_*`) was never touched.

## Phase 0: D6 reliability (2026-11-13) — DONE, integration-tested

What is now in the repository (applied from reviewed scratchpad patches,
checkpoints of every touched file kept outside the repo):

| Change | Files | Why |
|---|---|---|
| D6 Redis job ownership (run epoch + lock, Lua scripts, fenced DB writes, cancel marker, renewed dispatch hold) | `orchestration/task_ownership.py`, `orchestration/tasks/{base,dispatch}.py`, `api/services/{job_service,submission_service}.py`, `infrastructure/database/repository.py` | stale/duplicate Celery tasks could commit or overwrite a newer run |
| Next stage published only **after** the current stage committed and released its lock | `tasks/base.py` (`_publish_next`), `tasks/dispatch.py` | at concurrency > 1 a free worker took the next stage while the lock was held, saw "busy" and dropped it: job stuck |
| A Celery autoretry keeps its lock | `tasks/base.py`, `task_ownership.Ownership.release(keep_lock=)` | the failing attempt deleted the lock its own retry (same owner) held |
| Publish failure after commit marks the job failed (retryable) instead of re-running the stage | `tasks/base.py` | |
| Skipped tasks logged as "Task skipped", not "Task completed" | `tasks/base.py` (`on_success`) | |
| Redundant Redis lock pre-check removed (the atomic claim already refuses) | `api/services/submission_service.py` | |
| Worker soft shutdown: `REMAP_SIGTERM=SIGQUIT`, `worker_soft_shutdown_timeout=60`, `stop_grace_period: 90s` | `docker-compose.yml`, `orchestration/celery_app.py` | `docker restart` SIGKILLed after 10 s; the task then waited the 4500 s visibility timeout (job "transcribing" for 75 min). Now requeued at once |
| Normalisation reusing an existing artifact advances the job to `transcribing` | `orchestration/tasks/normalization.py` | retry after a crash left the job "normalizing"; rendering could not transition to "exporting"; export never dispatched |
| **Forked workers get a fresh DB pool** (`os.register_at_fork` → `engine.dispose(close=False)`) | `infrastructure/database/models.py` (`create_db_engine`) | Celery prefork children shared the parent's pooled Postgres connection (Repository runs `init_db` at import): concurrent jobs failed with "PGRES_TUPLES_OK and no message from the libpq" / "tuple index out of range". Pre-existing; found by the burst test |

Tests added: `orchestration/tests/test_task_ownership.py`,
`api/tests/test_celery_cancel_retry.py`, `infrastructure/tests/test_worker_shutdown.py`,
`orchestration/tests/test_normalization_reuse.py`,
`infrastructure/tests/test_engine_fork_safety.py`. 33/33 mutations of the
ownership code are caught (scratchpad `mutD6.py`).

Isolated-stack evidence (scripts: scratchpad `verify-stack/{run.sh,e2e.py,recovery_d6.py,d6_live.py}`):

| Check | c=1 | c=2 | c=4 |
|---|---|---|---|
| Live D6 against real Redis/Postgres/worker (`d6_live.py`) | 26/26 | — | — |
| E2E (19 checks) | 19/19 | 19/19 | 19/19 |
| R1 graceful worker restart mid-stage | pass (74 s) | pass (74 s) | pass (78 s) |
| R2 API restart mid-job | 3/3 | 3/3 | 3/3 |
| R3 SIGKILL mid-stage: lock expiry, cancel, retry, stale redelivery skipped | 17/17* | 17/17 | 17/17 |
| R4 job queued while the worker is down | 6/6 | 6/6 | 6/6 |
| Burst: 4 jobs at once, each task exactly once | — | 2/4 jobs before the fork fix | **13/13 after the fork fix** |

\* c=1 R3 needed the normalisation fix; its single remaining check was a
counting bug in the test script (verified in the raw log, script fixed).
Before the shutdown fix, R1 recovered only by visibility-timeout redelivery
(observed 19:42:21, 75 min after the kill, job then completed correctly).

## Known issues (open)

- **Crash without soft shutdown still waits the visibility timeout.** A real
  SIGKILL/OOM of the whole worker leaves the task unacked for 4500 s (by
  design, `celery_app.VISIBILITY_MARGIN_SECONDS`). The user can cancel and
  retry after the 60 s lock expiry (R3).
- **Each Redis job key (run number, cancel marker) never expires**: a few
  bytes per job in the broker Redis.
- **Ambiguous broker publish** (error raised but message delivered) can show
  "failed" while the task runs.
- **Test harness**: `e2e.py`/`recovery_d6.py` register a new account per
  phase; after many phases the registration rate limit returns 429. One
  unexplained "Server disconnected" on a fresh connection right after an
  API container recreate (not reproduced).
- **Registration takes ~10-13 s under full worker load** (scrypt N=2^17,
  off the event loop, bounded queue): correct but slow on a loaded host.

## Capability status

| Capability | Implemented | Tested | Verified on real media | Production-ready |
|---|---|---|---|---|
| Upload + YouTube acquisition | yes | yes | earlier sessions | no (no auth/quotas) |
| Transcription with word timestamps | yes | yes | 5 real videos (speech + music) | no |
| Speech / vocals / instrumental labelling | heuristic | yes | 4 real videos | no |
| Sentence-aligned clip boundaries (default path) | yes | yes | 5 real videos | no (no human review) |
| Speaker diarization | partial | partial | **no** | no |
| VIG (energy, VAD, silence, scenes) | yes | yes | 1 fixture | no |
| V2 selection + speech-aware boundaries | yes, **opt-in** | yes | 1 fixture | no |
| Word-timed captions | yes | yes | real videos; zero-length words fixed at source | no |
| 9:16 render H.264/AAC | yes | yes | 1 fixture | no |
| 16:9 / 1:1 render | code present | partial | no | no |
| Clip editor, ZIP download | yes | API tests | manual only | no |
| Accounts / per-user isolation | **no** | — | — | **blocker** |
| Rate limiting / quotas / retention jobs | **no** | — | — | blocker |

## This session

1. Read-only assessment; produced `ARCHITECTURE.md`, `SECURITY_AUDIT.md`,
   `IMPLEMENTATION_ROADMAP.md`, this file.
2. **Batch 1 (security):**
   - `api/services/submission_service.py`: `resolve_local_import()` blocks
     server-path submissions unless `HORIZON_ALLOW_LOCAL_PATH_SUBMISSION=true`,
     and then confines them to `HORIZON_LOCAL_IMPORT_DIR`. The router returns 403.
   - `infrastructure/config.py`: new settings above.
   - `docker-compose.yml`: all ports bound to `127.0.0.1`; `POSTGRES_PASSWORD`,
     `REDIS_PASSWORD` and `GRAFANA_PASSWORD` are required; Redis `--requirepass`.
   - `.env.example`: documented the new variables; placeholder secrets.
   - Tests: `api/tests/test_local_path_security.py` (new);
     `api/tests/test_jobs.py` local-submit test now asserts the secure default.

## Action needed from the owner

- Add `REDIS_PASSWORD=<url-safe value>` to your local `.env` before
  `docker compose up`; compose now refuses to start without it.
- Decide what to do with root-level debug scripts and test MP4s (see
  SECURITY_AUDIT L1). They have been left untouched.

## B2 progress (accounts & ownership — plan approved 2026-11-12)

Decisions: legacy projects stay `owner_id NULL` until claimed by CLI; every
YouTube submission gets a new project id; registration open
(`HORIZON_REGISTRATION_OPEN=true`); email verification + password reset are a
separate pre-launch batch; no payments.

- **Stage 1 ✅** `infrastructure/auth/passwords.py` (stdlib scrypt, N=2^17
  default, bounded concurrency), `infrastructure/auth/sessions.py` (hashed
  opaque tokens, idle + absolute expiry, revocation, cookie policy),
  `infrastructure/plans.py` (Free/Starter/Pro, limits UNCONFIRMED, validated
  overrides). 85 unit tests. Full suite 1859 passed, 1 skipped. Not yet wired
  into the API or database.
- **Stage 2 ✅** `users`, `user_sessions`, `usage_events` tables;
  `media_jobs.owner_id` (FK RESTRICT, NULL = unclaimed) + index; SQLite FK
  enforcement; Postgres migration under advisory lock; automatic verified
  SQLite backup before migrating; `infrastructure/database/backup.py`,
  `infrastructure/database/users.py` (no privilege parameters),
  `infrastructure/auth/db_session_store.py`. `delete_job` FK fix; lazy
  repository import. Tests: 91 new (each DB test runs on SQLite + PostgreSQL).
  Suite: 1911 passed / 43 skipped (no PG), 1950 passed / 4 skipped (with PG).
  - **Backups (read-only, verified, restore-drilled):**
    `data/backups/horizon-20261112T190405719063Z-pre-b2-stage2/` (dev SQLite)
    and `data/backups/postgres-*-pre-b2-stage2/` (compose Postgres volume:
    raw tar + pg_dump). Plus an automatic pre-migration snapshot in
    `data/reeliq/backups/`.
  - Dev SQLite DB **has been migrated** (21 projects, all unowned, counts
    identical to backup). Compose Postgres volume **not** migrated yet (it
    will be on the next `docker compose up`; a backup exists).
  - To run PG tests: see `infrastructure/tests/conftest.py`.
- **Stage 3 ✅** `/api/v1/auth/*` (register, login, logout, me, password,
  sessions/revoke-others); `api/dependencies/auth.py` (`get_current_user`,
  `require_admin`, `require_metrics_access`); `api/security.py` (CSRF header
  and Origin check, CORS allowlist); `infrastructure/auth/rate_limit.py`
  (sliding-window limits, bounded hashing pool returning 503 when full).
  Production forces Secure `__Host-` cookies. Metrics need admin or token.
  Frontend sends `X-ReelIQ-Client: web` (no login UI yet; stage 6).
  Error handler now keeps `Retry-After`. Tests: 61 new. Suite: 1972 passed /
  43 skipped (no PG), 2011 passed / 4 skipped (with PG).
  - Job/clip/artifact routes are **still anonymous**; stage 4 adds ownership.
- **Stage 4 ✅** Ownership on every job/clip/artifact route
  (`api/dependencies/ownership.py`, owner-scoped repository queries, clips
  via parent job, identical 404s). Random project id and owner for every
  submission (YouTube, upload, local); local path is admin-only. Upload guard
  checks auth and size before the body is read. Legacy (NULL-owner)
  projects are invisible to everyone. Tests: `api/tests/test_ownership.py`
  (94) plus updated fixtures (default `client` is signed in). Whole suite on
  PostgreSQL: 2107 passed, 4 skipped, 1 expected failure (asserts the
  default DB is SQLite). SQLite plus PG variants: 2108 passed, 4 skipped.
  - The web UI was unusable between stages 4 and 6 because there was no
    login page. Stage 6 restored it.
- **Stage 5 ✅** Usage ledger (`infrastructure/usage.py`), written in the same
  transaction as job completion and clip render success, plus upload bytes.
  Idempotent via unique keys and ON CONFLICT DO NOTHING. `GET
  /api/v1/me/usage` (`api/routers/usage.py`, `api/schemas/usage.py`). No limits
  enforced. Tests: `infrastructure/tests/test_usage.py`,
  `api/tests/test_usage_api.py` (66 cases including both backends). Suites:
  default 2104 passed / 74 skipped; SQLite plus PG variants 2170 passed /
  8 skipped; whole suite on PG 2169 passed / 8 skipped / 1 expected failure.
  - History before stage 5 is not reconstructed (legacy projects are unowned).
- **Stage 6 ✅** Frontend auth. `/login` and `/signup` (`pages/Login.jsx`,
  `pages/Signup.jsx`); one `AuthProvider` with `RequireAuth` and `PublicOnly`
  guards (`lib/auth.jsx`); the session is only the HttpOnly cookie.
  Session expiry sends the user to `/login?next=…` and back afterwards.
  `/app/account` shows the account, sign-out and usage.
  - The API client now reads the backend's error envelope. Previously every
    error showed as "Request failed (N)".
  - Copy that said "no accounts" was corrected, except the Terms page
    (SECURITY_AUDIT L5, owner review).
  - Test tooling added as dev-only, pinned dependencies: Vitest 5.1.0,
    jsdom 26.1.0, Testing Library. Run with `npm test`: 74 passed.
  - Backend contract test: `api/tests/test_frontend_contract.py`.
  - Suites: default 2110 passed / 74 skipped; SQLite plus PG variants 2176 passed / 8 skipped.
  - Live smoke run against the real backend on a scratch DB: 21/21.
  - Not done in a real browser (no browser automation in this session).
  - No backend code changed.
- Stage 7 (legacy claim CLI, docs) — awaiting approval.

## Stage 0: reliability fixes (2026-11-13)

All fixes were tested on temporary databases and storage, with real FFmpeg
and Whisper where relevant. The real database was opened read-only; its file
is byte-identical to the pre-cleanup backup.

| # | Fix | Where | Evidence |
|---|---|---|---|
| G | **Test guard (fail closed).** Under pytest, every config module refuses real data at import time (storage must be in the OS temp dir and outside repo `data/`; SQLite in temp; any other DB must be the designated test URL). The root conftest also aborts unless the live config is this run's temp dir. | `infrastructure/test_guard.py`, the four config modules, `conftest.py` | `infrastructure/tests/test_test_guard.py` (18). The 2026-11-12 `pytest -p plugin` leak is reproduced and blocked; real DB stat unchanged. |
| 1 | **Vertical crop centring.** The offset was `(W-iw)/2` (negative, clamped to 0), so every 9:16 clip showed the left edge. It is now `(iw-ow)/2`. | `ffmpeg/command_builder.py`, `ffmpeg/filter_graph.py` | Real renders before and after; `tests/test_crop_centring.py` (pixel checks, mutation-verified) |
| 2 | **Queue position.** The local coordinator tracks waiting and running jobs. `JobStatusResponse.queue` = {state: waiting/running/stopping, position, ahead, workers}. UI shows "Position N in the queue" instead of 0%. | `orchestration/local_pipeline.py`, `api/services/job_service.py`, `Project.jsx`, `Dashboard.jsx` | `api/tests/test_queue_retry.py`, live run 18/18 |
| 3 | **Cancel** removes a waiting job from the executor (it never starts). A running job reports `stopping` until its stage reaches a checkpoint. | `local_pipeline.cancel` | same |
| 4 | **Retry** checks with the coordinator *before* changing the job. Stale cancelled queue entries are replaced. A run that is still stopping gets 409 "still stopping" with the job untouched. Accurate messages: 409, 422 missing source, 503 queue unavailable. | `preflight`, `job_service.retry_job`, `retry_rejection` | same, plus mutation check |
| 5 | **History.** Retry and restart archive the previous attempt (status, stage, stage error, message, failure code) in `config.attempt_history`, exposed as `attempts`, shown in the UI. Recovery skips unowned jobs and jobs older than `HORIZON_RECOVERY_MAX_AGE_HOURS` (24). | `orchestration/job_history.py` | same |
| 6 | **Caption edits keep word timing.** Edited text is aligned to the spoken words: corrections keep exact timestamps, splits and inserts stay within the real span, rewrites fall back honestly. | `subtitle/word_timing.py`, `tasks/rendering.py` | `tests/test_edited_caption_timing.py` (10, including a real libass render) |
| 7 | **Diagnostics.** Rotating redacted JSON-lines log `LOG_DIR/reeliq.log` (API and Celery). `StorageLogger` now flattens `extra={...}` into real fields. Re-entering the same state is no longer logged as an ERROR. | `observability/log_setup.py`, `storage_logger.py`, `job_tracker.py` | `infrastructure/tests/test_log_setup.py` (7); live log had 379 entries, 0 secrets |

**Suites:**
- default SQLite: 2160 passed / 74 skipped;
- SQLite plus PG variants: 2226 passed / 8 skipped;
- whole suite on PG: 2225 passed / 8 skipped / 1 expected failure;
- frontend: 79 passed, build ok.

**Stage 0 review fixes (2026-11-13):**
1. Edited captions: only unchanged words count towards the 50% match. A
   same-length rewrite now falls back to estimated timing.
2. Stale interrupted owned jobs (older than the recovery limit) are archived
   and marked failed (`interrupted_by_restart`, retry allowed) instead of
   showing "running" forever. Unowned rows are untouched.
3. Logging:
   - local mode (one process) uses the rotating file;
   - Celery/Compose uses JSON lines on stdout, and the Celery worker's own
     handlers are switched to JSON. No log file is shared between processes.
4. Project page Retry buttons have a busy state and send only one request.
5. Retry refusal mapping uses the `SUBMIT_*` constants.

**Technical debt, deferred by the owner:**
- `FilterGraph.vertical_clip_pipeline` (`ffmpeg/filter_graph.py`) duplicates
  the production graph in `RenderCommandBuilder.for_clip`. The crop-centring
  bug had to be fixed in both.
- Production path coverage:
  - `test_command_builder.py` checks command shape;
  - real FFmpeg renders in `test_crop_centring.py`,
    `test_edited_caption_timing.py` and `test_render_orchestrator.py`.
- The duplicate has no production caller; only `test_filter_graph.py` (4
  references) and one assertion in `test_crop_centring.py` use it.
- Remove it only once the production path's coverage is confirmed sufficient.

**Isolated Compose/PostgreSQL verification (2026-11-13, in progress).**
Project `reeliq-verify`; plan and scripts in the session scratchpad
`verify-stack/`.

- **Done:** preflight, build, up (API and worker healthy after the driver
  fix), and pgsuite (2,244 passed; whole suite on PG 2,243 passed plus 1
  expected failure).
- **Defects found and fixed in source** (awaiting rebuild):
  - psycopg2 driver / SQLAlchemy < 2.1;
  - D3 queue routing keys;
  - D4 worker health check;
  - visibility timeout derived from the hard limit.
- **Incident:** a container prune at 12:34:36 UTC removed `reeliq-pgcopy`,
  `reeliq-pgrestore` and `reeliq-pgtest`. The initiator is not established,
  and their volumes survive (`verify-stack/INCIDENT-2026-11-13.md`).
- **Still to run:** e2e (expected Whisper cache defect D1), restart, logs,
  status, down, postflight.
- **Deployment cleanup item (D3 follow-up):** Redis keeps queue bindings
  across restarts. Any Redis that ran the old queue configuration still holds
  7 stale entries in `_kombu.binding.horizon.default`
  (`horizon.default -> horizon.<stage>`) next to the new per-queue ones.
  - **Effect:** a publish to exchange `horizon.default` with key
    `horizon.default` would still reach all stage queues. No current code path
    does this.
  - **On deploy:** remove those 7 members (keep
    `horizon.default -> horizon.default`), or delete the key while workers are
    stopped and let them re-declare it.
  - **Seen in:** the isolated `reeliq-verify` Redis, left untouched by owner
    decision. Expect the dev Compose Redis volume to hold the same.

**Leaked-data cleanup:** prepared, not executed.
- Backup: `data/backups/horizon-20261113T011838737350Z-pre-leak-cleanup`.
- Inventory: `data/cleanup/leak-inventory-20261113T012000Z.json` (166 users,
  166 sessions, 14 usage events, 132 jobs, 136 clips, 416 artifact rows, 24
  graph layers, 546 files / 1.29 GB; 0 files shared with legitimate data).
- Awaiting approval.

## Incident: test data in the real dev DB (found 2026-11-13, Stage A audit)

Two Stage 4 mutation-test runs on 2026-11-12, 19:54–20:11 UTC, used
`pytest -p <plugin>`. Pytest loads that plugin before the root conftest, so
those runs used the real `data/reeliq/horizon.db` and `data/reeliq/`.

- **Leaked data:** 166 test users (26 admins, with the test password from
  `api/tests/conftest.py`) and their sessions, 132 jobs, 136 clips, 416
  files (1.9 GB) and 14 usage events.
- **Correction:** earlier stage reports said the real database was
  untouched. That is wrong for these two runs.
- **Consequence:** on the next server start, recovery resumed leaked jobs.
  The single local worker was busy, so the owner's YouTube job never
  started (`docs/PRODUCT_AUDIT_STAGE_A.md` §7).
- **Status:** nothing has been cleaned yet; this needs owner approval.
  Clean pre-leak backups exist in `data/backups/` and
  `data/reeliq/backups/`.

## Known operational issues (from the PostgreSQL failed-job review, 2026-11-12)

- Docker worker likely cannot download Whisper models: system user home is
  `/nonexistent` and `HORIZON_WHISPER_MODEL_CACHE` is unset (job failed with
  "Permission denied"). Fix in B8.
- YouTube "Sign in to confirm you're not a bot" blocks server-side downloads;
  uploads are the reliable path.
- Some stage failures record only "Stage rendering failed" with no cause
  (`orchestration/tasks/base.py`); observability gap.

## Next recommended task

Phase 1 cycles 1–3 are done (see above). Next, in order:

1. Drive the caption editor in a real browser on the isolated stack
   (select, drag, resize, edit, undo/redo, refresh recovery, scopes) and fix
   what that finds; re-run the real set to confirm the dB loudness rule.
2. Owner decisions below (Whisper small, face tracking dependency, videos).
3. Whisper base vs small on the real set (needs ~0.5 GB download; check
   disk/RAM first) and lyric/speech WER on a few hand-checked passages.
4. Ranking: semantic/topic coherence, repetition (chorus) for music, scene
   cuts from the existing VIG layer; decide whether V2 becomes the default.
5. Representative **permitted** videos for each category (podcast,
   interview, educational, multi-speaker, long-form) — owner to provide.
6. UI redesign (owner's brief) after the editing foundations.
7. Commit plan for the large uncommitted tree (owner approval).
3. The isolated `reeliq-verify` stack is still running (containers, volumes,
   test jobs kept as evidence). Teardown (`down` without `-v`) needs approval.

Earlier pending owner decisions (unchanged):

1. Approve deleting the leaked records using the inventory (H8).
2. Revoke and remove the YouTube cookie file (I5).
3. Review the Terms/Privacy draft (`docs/drafts/LEGAL_TERMS_PRIVACY_DRAFT.md`).

Next work, once approved:
- the Whisper base vs small benchmark (needs representative videos from
  the owner);
- the edit-document schema and migration plan;
- the rule-based selection improvements;
- the subtitle-engine and font licence check;
- then redesign stage B.

B2 Stage 7 (the legacy claim CLI) is still pending.
