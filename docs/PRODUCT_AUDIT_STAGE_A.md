# ReelIQ: Stage A Product and Architecture Audit

_2026-11-13. Based on the code, the dev database (opened read-only) and real
FFmpeg and yt-dlp runs. The screenshots mentioned in the brief were not
attached, so UI findings come from the source code and what it renders._

---

## 0. Found during the audit: read this first

### 0.1 Test data leaked into the real dev database (my error, earlier session)

On 2026-11-12 between 19:54 and 20:11 UTC I ran two Stage 4 mutation-test
runs as `pytest -p mutate_owner …`. Pytest loads `-p` plugins **before**
the root `conftest.py`. The plugin imported
`infrastructure.database.repository`, which builds the config at import
time, so it used the **default** database and storage
(`data/reeliq/horizon.db`, `data/reeliq/`) instead of the conftest's temp
DB. Normal `pytest` runs are not affected; nothing leaked during any other
run, including today's.

What is now in the real dev DB (counted read-only):

| Item | Count |
|---|---|
| Test users (`@example.com`) | 166, **26 of them admins**, all with the test password committed in `api/tests/conftest.py` |
| Live sessions for those users | 166 |
| Test jobs / clips / artifacts | 132 / 136 / 416 files (1.9 GB in `data/reeliq/`) |
| Test usage events | 14 |

Your 21 legacy projects, your account (created 2026-11-13 00:24) and your
jobs are not part of this. Clean backups from before the leak exist:
`data/backups/horizon-20261112T190405…` and
`data/reeliq/backups/horizon-20261112T190807…-auto-pre-migration`.

**Risk:** the API binds to 127.0.0.1 by default and no server is running,
so nothing is exposed now. Anyone who can reach the server could sign in as
one of 26 admins using a password that is in the repository. **This must be
cleaned before the app is reachable from any other machine.** Cleanup changes
real data, so it needs your decision (see §9).

**It also caused the YouTube failure you hit (§7).**

### 0.2 Other findings

- `data/cookies/www.youtube.com_cookies.txt` (2.9 KB, May 27) is on disk.
  It is git-ignored and **no code uses it**: the downloader deliberately
  refuses cookies. It is a credential for a YouTube account. I have not
  opened it.
- `data/reeliq/logs/` is empty. Structured logs only go to the console, so
  once a failure message is overwritten, nothing is left to diagnose it.

---

## 1. Design direction

**Concept: "the cutting room".** A dark, focused workspace where the video
is the brightest thing on screen. Colour is used for state and action, not
decoration.

| Token | Direction |
|---|---|
| Surfaces | Near-black neutrals with a slightly warm tint (no purple wash). Three elevation steps, separated by tone, not glow. |
| Accent | **One** signature accent (proposed: an electric coral/amber, "record light") for primary actions and the playhead. Violet (current) becomes a secondary data colour or is dropped. No gradient borders. |
| Semantic | Success green, warning amber, danger red, info blue, each with a 12% tint. |
| Type | One variable sans for UI (Inter, already in use), one display face for marketing headlines (e.g. an OFL grotesk such as "Space Grotesk" or "Bricolage Grotesque"), mono for timecodes. Minimum UI text 13 px (currently down to ~9.6 px in places). Type scale 12/13/14/16/20/24/32/44/60. |
| Spacing | 4 px base: 4/8/12/16/24/32/48/64/96. |
| Radius | 6 (controls), 10 (cards), 16 (panels/dialogs), full (pills). |
| Elevation | Two shadows only (popover, dialog). Panels use borders. |
| Motion | 120 ms (hover/press), 200 ms (panels), 320 ms (page and hero). Respect `prefers-reduced-motion`. Motion only where it explains something (playhead, active word, stage progress). |
| Components | Button (primary/secondary/ghost/danger, sm/md/lg, loading), IconButton with tooltip, Input/Select/Slider/Toggle/Segmented/ColorSwatch, Card, Dialog/ConfirmDialog, Popover, Tooltip, Tabs, Toast, Skeleton, EmptyState, ProgressSteps, Badge/StatusPill, Timecode. |

All of this lives in one token file (`styles/tokens.css`) plus a small
component library under `src/ui/`. The existing 5,000-line `styles.css` is
migrated page by page, not rewritten in one go.

Visual identity rules: video frames get real thumbnails (the backend
already extracts them); marketing imagery is **real ReelIQ output**
(product screenshots and clips rendered from a video you supply and have
rights to), never stock imagery.

---

## 2. Page architecture

| Route | Access | Purpose |
|---|---|---|
| `/` | public | Landing: hero with a real editor screenshot and looping real clips, how it works (4 steps), capabilities, showcase, before/after framing, formats and platforms, pricing (tiers, **no prices** until approved), FAQ, footer. Signed-in visitors see "Open workspace". |
| `/login`, `/signup` | public | Restyled to the landing system (logic unchanged from stage 6). |
| `/welcome` | private, first run | Onboarding: 3 steps (what you create, preferred platform, default caption style). Stored as user preferences. Skippable. |
| `/app` | private | Workspace: search, filters (status, source, date), grid/list, thumbnails, clip count, status, quick actions, processing queue strip. |
| `/app/new` | private | Wizard: 1 Source (URL or upload, preview and metadata), 2 Configure (defaults plus advanced), 3 Confirm. |
| `/app/projects/:id` | private | Processing view (real stages) → clips gallery (select, bulk actions, rename, delete, reorder, ZIP, "why this clip"). |
| `/app/projects/:id/clips/:clipId` | private | Editor (§4). |
| `/app/projects/:id/export` | private | Export dialog/page: presets per platform, resolution, fps, quality, captions on/off, filename, progress, history. |
| `/app/presets` | private | Caption presets and brand kit (stage D/E). |
| `/app/account` | private | Profile, password, sessions, usage, storage, data and retention. |
| `/app/settings` | private | Runtime (admin-only after redesign; ordinary users do not need FFmpeg status). |
| `/about`, `/contact`, `/legal/*` | public | Existing legal pages plus About/Contact. |

---

## 3. User journey

1. **Visitor** → landing → "Start for free" → signup → `/welcome` (3 quick
   choices) → `/app/new`.
2. **Source**: paste URL → instant client validation → server `POST
   /sources/inspect` (new) returns platform, title, duration, thumbnail,
   availability, or a specific reason it cannot be fetched plus "Upload the
   file instead". Or upload: drag-drop, type and size checked client-side,
   real progress, then a server probe (duration, resolution, codec) shown
   before continuing.
3. **Configure**: name (prefilled from title), platform → aspect ratio,
   clip count, duration range, language (auto/explicit), captions on and
   style, reframing (auto/centre/manual), AI titles. Advanced section:
   speaker detection, focus instruction, silence trimming.
4. **Processing**: real stages from `stages_json` with honest progress
   (stage progress only where the backend reports it; elsewhere an
   indeterminate state with elapsed time). Queue position when waiting
   (currently invisible; see §7). On failure: the failed stage, a plain
   cause, recovery actions (retry, upload instead, change settings).
5. **Review**: clip grid with preview, title, duration, aspect, caption
   status, score breakdown and the reason it was selected; select, bulk
   apply style, delete, reorder, download, ZIP. If fewer clips than asked
   for, the existing honest note is shown prominently.
6. **Edit** → **Export** → download (direct publishing later, §8).

---

## 4. Editor plan

### What exists today
- `pages/ClipEditor.jsx`: a form. Start/end number inputs, one textarea
  for the whole caption, a style dropdown, a font-size slider, a vertical
  offset, and **four raw pixel fields** for crop.
- The preview is the **rendered MP4**: every change needs a full FFmpeg
  re-render before it can be seen.
- Editing the caption text, even one typo, makes the renderer **discard
  word timing** and fall back to estimated timing
  (`orchestration/tasks/rendering.py:498-505`).

### Target layout
- **Centre:** preview canvas at the clip's output aspect. Source `<video>`
  with a CSS transform for the crop window, plus a caption overlay layer
  (below), safe-zone guides per platform.
- **Left rail:** tools (Captions, Transcript, Frame/Crop, Text, Brand, Audio).
- **Right inspector:** context properties for the selected element.
- **Bottom:** timeline with video track (thumbnail strip, trim handles), audio
  waveform (pre-computed peaks from the server), caption track (draggable
  segment blocks), and a playhead.
- **Tablet:** inspector becomes a drawer.
- **Phone:** stacked preview, then tabs for tools, with a simplified timeline
  (trim and caption list).

### State model
- One `ClipDocument` JSON per clip, versioned. It holds:
  - `version`, `trim{start,end}`;
  - `frame{mode, keyframes[{t, cx, cy, zoom}]}`, with coordinates normalised
    0–1 to the source frame;
  - `captions{words[{t0,t1,text,speaker}], segments[{t0,t1,wordRange,position?}], style{…}, position{x,y,anchor,width}}`;
  - `overlays[]`, `audio{gain, fadeIn, fadeOut}`, `presetRef`.
- **Normalised coordinates** (0–1 of the output frame) are what make
  positions survive any preview size and any export resolution.
- **Undo/redo**: command stack on the client (immutable snapshots, coalesce
  drags), up to 100 steps, plus keyboard shortcuts.
- **Persistence**: autosave a draft (debounced, optimistic concurrency with
  `If-Match` version) to a new `clip_documents` table; explicit "Save
  version" writes to `clip_document_versions`. Restore and reset come from
  the versions table. The unsaved-changes guard uses `beforeunload` plus the
  router blocker.
- **Apply to all / selected**: the server applies only chosen *sections*
  (caption style, caption position, frame mode) to target clips, returns a
  diff preview first, then confirms. Per-clip overrides are kept because each
  section is stored separately.
- **Presets**: `caption_presets` table (per user), shared by the editor and
  the configure step.

---

## 5. Clip selection and reframing plan

### What exists today
- **Selection.** Production uses the **legacy** detector, because the V2
  chain is off (`HORIZON_V2_SELECTION_ENABLED=False`).
  - Legacy scores transcript text heuristics (keywords, density, pacing).
    Its "energy" is computed from text, not audio.
  - It then slides **fixed 15/20/30/45 s windows** across high-scoring
    regions (`segmentation/clip_generator.py`).
  - Nothing snaps those windows to sentences, so clips start and end
    mid-sentence. This matches the complaint.
- **V2** (`orchestration/v2_production.py` plus the candidate generation,
  evaluation, ranking, boundary-refinement and portfolio engines) already
  provides:
  - multi-strategy candidates;
  - sentence-boundary refinement;
  - overlap, topic and speaker diversity limits;
  - decision traces ("why this clip").

  It is deterministic and needs real-video acceptance.
- **Reframing.**
  - `SmartCropStrategy` is a placeholder that returns a centre crop.
  - `face_tracker.py` (616 lines) and `framer.py` exist but **nothing in
    the render path calls them**.
  - The render graph is "scale to fill → crop". The crop's x offset is
    written as `(W-iw)/2`, which is **negative**. FFmpeg clamps it to 0, so
    **every vertical clip shows the left edge of a 16:9 frame, not the
    centre**. I verified this with a synthetic frame: the current
    expression's centre pixel came from the left third; the corrected
    `(iw-W)/2` came from the centre.
  - Fill-cropping 16:9 to 9:16 keeps only 31.6% of the width, which is the
    "zoomed in" look.

### Plan (incremental, measurable)
1. **Fix the crop offset** (one line plus a regression test that renders a
   synthetic frame and checks pixel colours).
2. **Boundary snapping for every path**: snap start to the beginning of a
   sentence or phrase and end to its end, using word timestamps; pad by
   0.15–0.3 s; never cut a word.
3. **Turn on V2** behind a per-job flag first. Then run an acceptance set:
   5–10 real videos you choose, with labelled "good moment" ranges. Measure
   precision@k, boundary error (seconds), and duplicate rate, legacy vs V2.
   Make V2 the default only when it wins.
4. **Real audio features**: RMS/loudness and silence from FFmpeg
   (`astats`, `silencedetect`, `ebur128`), and laughter or applause where
   detectable. Scene cuts from FFmpeg's `scdet`. These feed V2's existing
   feature layer instead of text proxies.
5. **Semantic scoring (needs decision §9.5)**: an LLM pass over transcript
   chunks scoring hook, completeness, standalone context and payoff, with a
   short reason. It is combined with the measurable features above, never
   used alone. Without an LLM, the deterministic V2 scoring remains.
6. **Reframing pipeline**:
   - Sample frames at 4–5 fps.
   - Run face detection (mediapipe/OpenCV are already used in this codebase)
     plus person detection as a fallback.
   - Track subjects across samples.
   - Pick a subject per shot: active speaker from lip motion and audio
     correlation where feasible, otherwise the largest or most central face.
   - Shot-aware smoothing: a critically damped spring path within a shot,
     hard cuts only at scene cuts.
   - Emit keyframes in `ClipDocument.frame`; FFmpeg renders them via a
     time-varying crop expression or `sendcmd`.
   - **Multi-person mode**: a wider crop or a split-screen layout when two
     faces cannot fit.
   - **Fit mode**: blurred-background letterbox, so the whole frame stays
     visible when nothing should be cropped.
   - In the editor, keyframes can be dragged on the preview and timeline.
     Where tracking confidence is low, the clip is flagged for review.

---

## 6. Caption plan

### What exists today
- The renderer writes an ASS file (`subtitle/ass_composer.py`) and burns it
  in with libass through FFmpeg's `subtitles` filter.
- Captions are **phrase-level only**: no `\k`, colour or transform tags.
  Position is the bottom margin (`MarginV`) plus a vertical offset.
- Word timestamps **are** captured (faster-whisper `word_timestamps=True`),
  so real active-word timing is possible without estimating.
- Whisper model is `base`, which is weak for captions people publish
  (§9.6).

### Architecture
1. **Data**: `ClipDocument.captions.words` (from the transcript, editable
   per word, so fixing a typo keeps its timing), `segments` (line grouping),
   `style`, `position`.
2. **One generator**: a pure function from `ClipDocument` and output size to
   ASS. Highlighting uses per-word events with `\pos`, `\an`, `\1c`, `\3c`,
   `\bord`, `\shad`, `\fscx`/`\fscy` and `\t()` for pop or scale, plus
   `\kf` for karaoke fill. Positions use `\pos` in PlayRes coordinates
   derived from the normalised x/y, so there is no bottom anchoring.
3. **Preview = the same renderer**: render the *same ASS* in the browser
   with libass compiled to WebAssembly (JASSUB, MIT), driven by the
   `<video>` element's time. With the same fonts, the same ASS and the same
   engine, preview and export match. The editor asks
   `POST /clips/{id}/captions/preview.ass` with the draft document
   (debounced, no render) or uses a JS port of the generator. The server
   version is preferred, so there is one implementation.
4. **Fonts**: bundle a curated set of OFL fonts (e.g. Inter, Montserrat,
   Poppins, Bebas Neue, Anton, Noto Sans + Noto Sans Devanagari for Hindi).
   The same files go to FFmpeg (`fontsdir=`) and JASSUB, so there are no
   system-font differences.
5. **Drag and resize**: an HTML handle layer over the canvas edits
   `position.x/y/width` (normalised). It snaps to safe-zone guides and to
   centre lines.
6. **Animation presets**: static, word highlight, karaoke fill, pop/bounce,
   fade/scale, highlight box. Each is a parameter set for the generator.
   Active and inactive colours and speed are style fields.
7. **Export check**: the "Check export frame" action renders one frame at
   the playhead with FFmpeg and shows it next to the preview.

---

## 7. YouTube failure diagnosis

**Your failing job:** `2fb9563a…`, `youtube.com/watch?v=E8gmARGvPlI`,
submitted 2026-11-13 00:26:41.

**YouTube was never contacted for it.** What happened:

1. About 00:21 the server started. Local-mode recovery resumed **leaked
   test jobs** from §0.1 that were marked as dispatched (YouTube test URLs
   plus local files).
2. `HORIZON_LOCAL_JOB_CONCURRENCY` defaults to **1**, so those ran one at a
   time. Test job `17bdc5f0` finished at 00:28 and `5c166d9d` at 00:35:08.
3. Your job waited in the executor queue the whole time. Its status stayed
   `queued` at 0%, and the UI showed no queue position.
4. At 00:33:55 the job was cancelled and retried. `retry_job()`:
   - reset all stages;
   - **cleared the previous error**;
   - called `local_pipeline.submit()`, which returned False because the
     job's earlier future was still pending in the queue;
   - stored "Retry could not start. The source file or URL is unavailable,
     or no worker is available."

   That message was wrong on both counts, and the real history was erased.
5. Your next job at 00:35 ran immediately, once the test backlog had cleared.

**The URL is retrievable from this machine now.** A metadata probe returned
public, 278 s, not live. Format resolution with the downloader's own
settings (`js_runtimes=node`) selected `399+140`: 1080p H.264 plus AAC,
about 54 MB. yt-dlp is 2026.10.21. Without a JS runtime yt-dlp warns that
formats may be missing. The downloader enables Node, which is installed.

**Defects to fix (stage F, or earlier as hotfixes):**

| # | Defect | Fix |
|---|---|---|
| Y1 | Queued jobs show no queue position and look stuck | Expose queue position and "waiting for a worker" in the job API and UI. |
| Y2 | Cancel does not stop a queued (not yet started) future; retry then fails | Cancel removes the pending future (`future.cancel()`); retry waits for or supersedes an old run. |
| Y3 | Retry erases the previous failure and reports a generic cause | Keep a `failure_history` in the job config; return the real reason (`already_running`, `source_invalid`, `no_worker`). |
| Y4 | Recovery resumes every dispatched job at startup, including very old ones | Recovery only resumes jobs whose owner exists and that are younger than a cut-off; shows them in the queue. |
| Y5 | Concurrency 1 with no fairness | Per-user fairness (round-robin) and a configurable pool; Celery mode already scales. |
| Y6 | Logs are not persisted | Rotating JSON log file in `LOG_DIR` with secrets redacted (redaction already exists in the downloader). |
| Y7 | No source inspection before submit | `POST /sources/inspect`: metadata-only probe with a timeout, classified errors (private, age-restricted, members-only, live, geo-blocked, removed, rate-limited, bot-check), shown before the job is created. |
| Y8 | Provider abstraction | `SourceProvider` interface (`inspect`, `download`). Implementations: yt-dlp (YouTube and other sites yt-dlp supports, where their terms allow) and direct upload. Bounded exponential backoff for network and 5xx/429 only; no retry for access errors. |
| Y9 | Duplicate downloads | Per-source lock plus content-hash reuse of an already downloaded source file for the same owner. |

**Limits stated plainly:** YouTube may still block server downloads
("confirm you're not a bot"), especially from datacenter IPs. We will not
use cookies, accounts or workarounds for access controls; the UI explains
the block and offers upload.

---

## 8. Export and publishing

- **Export**: platform presets (TikTok, Shorts, Reels 1080×1920; Square
  1080×1080; Feed 1080×1350; Landscape 1920×1080). Currently only three
  9:16 profiles and one 16:9 profile exist; 1:1 and 4:5 profiles are new.
  Quality (CRF), fps (source, 30, 60), captions burned or separate SRT/VTT,
  filename, progress, cancel, history.
- **Publishing**: all three platforms need developer apps, OAuth and
  review.
  - **YouTube Data API**: uploads from unverified apps are forced private;
    quota applies.
  - **Instagram**: Graph API, Business or Creator accounts only, Meta app
    review, and the video must be at a public URL.
  - **TikTok Content Posting API**: app audit required; unaudited apps post
    privately.

  Until then, publishing shows as a clearly labelled planned integration
  with platform presets and downloads. No passwords are ever collected.

---

## 9. Decisions needed

1. **Leaked test data cleanup (§0.1).**
   - **Recommended:** take a fresh verified backup, then delete exactly the
     records created 2026-11-12 19:54–20:11 (the 166 `@example.com` users and
     their sessions and usage, the 132 jobs and their clips, artifacts and
     graph layers) plus their 416 files (1.9 GB).
   - Before deleting I show you the exact list and counts. Your account and
     legacy projects stay untouched.
   - Alternative: restore the 19:08 backup and re-create your account (this
     loses your jobs since then).
2. **Test-run safety guard**: make the config refuse the real data directory
   under pytest, and add a `pytest_configure` check that aborts when the
   database is not the test one. This prevents any repeat.
3. **Stage 0 hotfixes before stage B**:
   - crop centring (§5);
   - retry/cancel/queue defects Y1–Y4 and Y6;
   - word-timing loss on caption edit.

   These are small, high-impact and testable.
4. **Pricing**: show the Free/Starter/Pro structure with "Pricing coming
   soon" or "Join waitlist", and no amounts until you approve them.
5. **Semantic AI for clip selection**: (a) an LLM API (best quality; per-video
   cost; transcripts leave the server, so the privacy policy needs
   updating), (b) a local model (no cost, slow on CPU), or (c) deterministic
   V2 only for now.
6. **Whisper model**: `base` is weak for published captions. `small` is
   about 2–3× slower on CPU; `medium` about 5×. Recommendation: `small`
   default, configurable.
7. **New dependencies**:
   - JASSUB (libass WASM, MIT) for exact caption preview.
   - Bundled OFL fonts (about 5–10 MB).
   - A display font for marketing.

   No other UI framework is proposed; the timeline and drag interactions are
   custom code.
8. **Database changes**: new tables `clip_documents`,
   `clip_document_versions`, `caption_presets`, `user_preferences`, and
   later `exports`. Additive migrations with automatic backup.
9. **The YouTube cookie file** (§0.2): delete it, or keep it outside the
   repository. It is unused.
10. **Marketing assets**: the landing showcase needs real ReelIQ output from
    videos you own or have rights to. Which videos can we use?
11. **Social publishing**: whether to start developer-account and app-review
    processes (your accounts, your legal entity).
12. **Legal page** (stage 6 finding L5): the Terms page still says "no
    accounts". It needs your wording.

---

## 10. Stages

| Stage | Contents | Main risk |
|---|---|---|
| **0** (proposed) | Test-safety guard, data cleanup (if approved), crop centring fix, queue/retry/cancel/log fixes (Y1–Y4, Y6), keep word timing on caption edits. | Low. Touches the real DB only for the approved cleanup. |
| **B** | Design tokens and component library; landing; auth restyle; onboarding; navigation. | Visual scope creep. Mitigated by tokens first. |
| **C** | Workspace, source inspect plus upload probe, configure wizard, processing view with queue position, clips gallery with rename, delete, reorder and bulk actions (new endpoints). | New clip endpoints must keep ownership checks (reuse `get_owned_clip`). |
| **D** | `ClipDocument` model and migrations, editor shell, timeline, crop keyframes UI, caption overlay via JASSUB, undo/redo, autosave and versions, presets, apply-to-selected with a diff preview. | Largest stage. Split into D1 (model and shell) and D2 (captions and timeline). |
| **E** | ASS generator v2 (position and animation), bundled fonts, export-frame check, boundary snapping, V2 acceptance, audio and scene features, reframing tracker, optional LLM scoring. | Needs real test videos and CPU time. |
| **F** | Source providers, inspect endpoint, retry/backoff, dedupe, export workflow and presets, publishing as planned integrations. | YouTube blocking outside our control. |
| **G** | Device and browser matrix, end-to-end journeys, security regression (ownership matrix, CSRF, uploads), real-video tests. | Needs a browser; not available in this session. |

Every stage keeps: auth, CSRF, CORS, ownership checks, upload guard, usage
recording. Each stage ends with a report and stops for approval.
