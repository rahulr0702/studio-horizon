# Creator Workspace — architecture and implementation plan

Status: **design, not built** (cycle 4, 2026-11-14). The caption editor that
exists today (`frontend/src/components/CaptionEditor.jsx`) is one panel of this
workspace, not the workspace. Nothing here removes a working feature; every
step below keeps the current routes working until its replacement passes the
same browser acceptance test. Supersedes section 6 ("Creator Workspace
foundations") of `CAPTION_DOCUMENT_AND_WORKSPACE.md`; the caption data model
stays there.

Grounding — measured on the current build, not assumed:

| Today | Measured |
|---|---|
| Clip page = old player + edit form + caption editor stacked | editable preview starts **1,847 px** down the page on a narrow window; cue list another 1,200 px below — a creator cannot see the video while editing its words |
| Project page = clip grid; editing a clip is a separate page | switching clips = full page load, undo history lost |
| Styling | 28 CSS tokens (used 545×) but **70 hex + 107 rgba literals** bypass them, **46 distinct font sizes**, no light theme, 8 media queries with 6 different breakpoints |
| Caption editor | browser-tested in cycle 4 (see `docs/BROWSER_ACCEPTANCE_CYCLE4.md`) |

## 1. What we take from professional tools (patterns, not interfaces)

| Tool | Workflow worth learning | What Studio Horizon does with it |
|---|---|---|
| Opus Clip | Review a ranked set of AI clips quickly; reasons next to each | Gallery shows our **measured** reasons and the quality verdict (pass / needs review / fail) — never a virality score |
| Descript | Edit video by editing text; transcript is the timeline | Transcript panel: select words → set clip in/out; caption edits stay word-anchored (already true in our document model) |
| CapCut | Direct manipulation on the canvas; style presets one click away | Already built: drag/resize captions on the preview; presets with per-clip overrides and scopes |
| Premiere Pro | Stable panel layout, keyboard-first, timeline with tracks, nothing jumps | Fixed three-column workspace, J/K/L + I/O shortcuts, timeline with clip range + caption track + shot markers |

Distinctive to Studio Horizon: **honesty as a feature** — every AI decision
shows its evidence (sentences, chorus repeats, shot changes, loudness in dB)
and every export shows its quality report. The workspace surfaces both where
the decision is made, not on a separate page.

## 2. Workspace architecture

One route per project: `/app/projects/:videoId/edit/:clipId?` (the existing
project and clip routes stay and link into it until it replaces them).

```
┌ Top bar: project title · save state · undo/redo · Export ▾ ─────────────────┐
├──────────────┬────────────────────────────────────────┬─────────────────────┤
│ Clip gallery │            Preview (9:16 / 1:1 / 16:9) │ Inspector (tabs)    │
│ ranked list  │   captions drawn on the frame,         │  Captions           │
│ thumb, time, │   drag/resize, safe-zone overlay        │  Style (scopes)     │
│ verdict,     │                                         │  Framing            │
│ reasons      │   transport: play · J/K/L · time        │  Clip (timing,      │
│ + "Add clip" ├────────────────────────────────────────┤   format, export)   │
│ from text    │ Timeline: source waveform · clip range │  Quality report     │
│              │ · caption cues · shot changes · I/O     │                     │
├──────────────┴────────────────────────────────────────┴─────────────────────┤
│ Transcript drawer (toggle): whole video, click word = seek, select = range  │
└─────────────────────────────────────────────────────────────────────────────┘
```

Rules: the preview never scrolls out of view while editing; panels resize but
never reflow on hover; one selection model (clip → cue → word) shared by
gallery, preview, timeline, transcript and inspector.

## 3. Component breakdown

| Component | Responsibility | Reuses |
|---|---|---|
| `WorkspaceShell` | layout grid, panel sizes (persisted per user in localStorage), keyboard map | `Layouts.jsx` header |
| `ClipGallery` | ranked clips, verdict chip, reasons, render state, select/approve/reject | `useClips`, `StatusBadge` |
| `PreviewStage` | source video with export framing (fill / fit_blur), caption overlay, safe zones, drag/resize | extracted from `CaptionEditor` (stage, overlay, pointer + keyboard handlers) |
| `Transport` | play/pause, J/K/L, frame step, loop clip | `CaptionEditor` transport |
| `Timeline` | waveform (VIG energy), clip range with word/sentence-snapping trim handles, caption cue track, shot-change markers | `boundary_refinement/speech.py` snapping via API |
| `TranscriptPanel` | full transcript, search, click-to-seek, select words → new clip / set in-out | `/jobs/{id}/transcript` |
| `CaptionInspector` | cue list (text, timing, emphasis), presets, style fields, scopes, reset | `CaptionEditor` panel + cue list |
| `FramingInspector` | layout auto/fill/fit_blur, crop box, (later) subject tracking | `ClipEditor` crop form, `edits.layout` |
| `ClipInspector` | timing numbers, format/profile, captions on/off, export | `ClipEditor` form |
| `QualityPanel` | the export quality report and evaluation verdict with evidence | `quality` field, `services/benchmark/clip_evaluation.py` (served later) |
| `ExportMenu` | render one / selected / all, download, ZIP | existing render + ZIP endpoints |
| `ProjectSettings` | project caption style, default format, default layout | `PATCH /jobs/{id}/caption-style` |

## 4. Interaction flows

1. **Review**: open project → gallery shows clips best-first with verdicts →
   `↑/↓` moves through clips, preview plays each from its start (no page load)
   → `A` approve / `X` reject (persisted) → approved clips are the export set.
2. **Fix a boundary**: drag a trim handle on the timeline → it snaps to the
   nearest word edge (sentence edge with Shift) → captions follow (document
   rebase, already built) → clip marked "needs re-render".
3. **Make a clip from text**: select words in the transcript → "New clip from
   selection" → clip created at the sentence-snapped range → appears in gallery.
4. **Captions**: click a caption on the preview → cue selected in inspector and
   timeline → type to correct (timing kept) → drag to move → style with scope
   (this / selected / project) → reset to project defaults.
5. **Export**: Export ▾ → this clip / approved clips → progress per clip in the
   gallery → quality verdict appears per clip; failures say what to fix.

## 5. Responsive strategy

| Width | Layout |
|---|---|
| ≥ 1280 px | three columns + timeline (desktop production use) |
| 900–1279 | gallery collapses to a strip above the preview; inspector stays right |
| 600–899 | preview top (sticky), inspector below as tabs, timeline as a compact scrubber |
| < 600 | review + light edits only: sticky preview (≤ 45 vh), bottom sheet with tabs (Captions · Style · Clip); timeline hidden, trimming via ±0.1 s buttons |

One set of breakpoints for the whole app (600 / 900 / 1280) replaces today's
six. The preview is always visible while a caption or timing field is focused.

## 6. Editing-state architecture

- **Server is the source of truth**, per clip: `edits_json` (timing, layout,
  crop, captions `{version, document, style_overrides}`), project style in job
  `config_json`. Saves are compare-and-set; 409 → "Keep mine / Load theirs"
  (built and browser-tested in cycle 4).
- **Client store per open project** (`useReducer` + context, no new library):
  `{clips: {id: {server, draft, history}}, selection, playhead, panels}`.
  Undo/redo stays per clip (`useHistory`, 100 steps) so switching clips keeps
  each clip's history in memory for the session.
- **Autosave** 1.5 s after the last change; drafts in localStorage keyed by
  clip and server version (refresh recovery, built).
- **Derived data never stored**: layout, cue wrapping and safe-zone clamping are
  computed by the same functions in Python and JS (135-case parity fixture).
- **Render state** is separate from edit state: an edit marks the clip
  `stale`; the gallery shows "needs re-render" until the worker finishes.

## 7. Timeline roadmap

| Step | Scope | Depends on |
|---|---|---|
| T1 | Read-only timeline: clip range on the source, caption cues, shot-change markers, playhead | VIG scene cuts + energy exposed by an API endpoint (new, read-only) |
| T2 | Trim handles with word/sentence snapping; numeric in/out stays | snapping endpoint wrapping `boundary_refinement/speech.py` |
| T3 | Cue track editing: drag cue edges (manual timing) | `set_cue_timing` (built) |
| T4 | Waveform from VIG energy, zoom 1×–20×, keyboard I/O | T1 |
| T5 | Multiple clips on one source track (see neighbours, avoid overlaps) | T2 |

## 8. Design system

Single token layer in `styles.css` `:root`, themed by `data-theme` on `<html>`
(`dark` default, `light`, `system` via `prefers-color-scheme`):

| Group | Tokens |
|---|---|
| Surface | `--bg`, `--surface-1..3`, `--border`, `--border-strong`, `--overlay` |
| Text | `--text`, `--text-soft`, `--text-muted`, `--text-on-accent` |
| Accent (user-selectable hue) | `--accent`, `--accent-strong`, `--accent-soft`, `--accent-line`, `--accent-glow` — derived from one `--accent-h` hue with `oklch()` so any picked colour keeps contrast |
| Status | `--success`, `--warning`, `--danger` (+ `-soft`) — never used for the accent |
| Type scale | `--text-xs 12 / sm 14 / md 16 / lg 20 / xl 28 / 2xl 40` (replaces 46 literal sizes) |
| Space | `--space-1..8` on a 4 px grid |
| Radius / elevation | `--radius-sm/md/lg`, `--shadow-1..3` |
| Motion | `--ease`, `--dur-fast 120ms / --dur 200ms`, all disabled under `prefers-reduced-motion` |

Rules: no colour literals outside `:root` (a CI grep fails the build), every
interactive element has a visible focus ring from `--accent-line`, contrast
checked AA in both themes, glass surfaces (`backdrop-filter`) only on overlays
above video, never on text-heavy panels.

Migration order: (1) introduce the new tokens as aliases of the current ones,
(2) replace the 177 literals file section by file section with the visual diff
checked in the browser, (3) add the light theme, (4) accent picker in Account
settings, (5) workspace components consume only tokens.

## 9. Implementation plan

| Phase | Deliverable | Acceptance |
|---|---|---|
| W1 | Token layer + literal removal + light theme + accent picker on existing routes | browser check of every route in both themes; no visual regression in dark |
| W2 | `WorkspaceShell`, `ClipGallery`, `PreviewStage` (extracted), inspector tabs reusing current editor code; old routes link in | the cycle-4 browser acceptance script passes inside the workspace |
| W3 | Timeline T1–T2, transcript panel, approve/reject | trim by snapping in the browser; re-export matches preview |
| W4 | Responsive layouts, keyboard map, quality panel with evaluation verdicts | phone-width review flow; keyboard-only caption edit |
| W5 | Retire the stacked clip page once W2–W4 pass | no feature lost (checklist from section 3) |

---

## 10. Implementation status (cycle 5, 2026-11-15)

**Built and browser-verified** (installed Chrome driven by puppeteer-core against the
isolated stack, 17/17 checks: `scratchpad/p5/browser/workspace_check.mjs`):

| Part | State |
|---|---|
| Route `/app/projects/:videoId/workspace`, linked from the project page ("Open workspace") | built; old project and clip pages unchanged |
| Clip gallery: rank, time, length, quality verdict, render state, top reason; ↑/↓ switches clips without a page load (`?clip=` in the URL) | built, browser-verified |
| Central preview + caption editor | the existing `CaptionEditor`, unchanged: autosave, undo/redo, scopes, preview/export parity (edit + Ctrl+Z verified inside the workspace) |
| Inspector tabs: Why this clip · Quality (each check with its detail) · Framing (auto / fill / fit-blur + the automatic decision and its reason) · Transcript (lines of this clip highlighted; clicking a line selects the clip that contains it) · Export (re-render, download) | built, browser-verified |
| Project-wide settings | through the editor's "Entire project" scope (no duplicate control) |
| Responsive: 3 columns ≥ 1280 px; gallery strip above at < 1280; single column < 900 | no horizontal scroll at 1100 / 820 / 390 px; on a 390 px phone the editable preview now starts at 584 px (old clip page: 1,847 px) |
| Design tokens | added `--space-1..6`, `--text-xs..lg`, `--accent*` aliases; the workspace CSS uses **zero** colour literals |

**Not built:** the timeline (T1-T5, separate milestone; no placeholder timeline was
added), approve/reject persistence, the light theme and accent picker (W1 remains:
the 177 older colour literals elsewhere in `styles.css` are not migrated yet).

**Found in the browser and fixed:** appending a word to a caption whose next
caption starts the instant it ends failed to save ("Captions must not overlap") —
inserted words now share their neighbour's time (Python and JS, tests both sides).
