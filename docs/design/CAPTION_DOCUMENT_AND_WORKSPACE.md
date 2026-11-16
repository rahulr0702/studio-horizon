# Caption document and Creator Workspace — design

Status: steps 1–4 **implemented** in cycle 3 (2026-11-14): `services/caption_engine`, `api/routers/captions.py`, `frontend/src/components/CaptionEditor.jsx`. Storage uses `edits_json` / `config_json` (no new columns). Version history table and timeline are not built yet. Grounded in the current code;
every "today" statement below was checked in the repository.

## 1. What exists today

| Area | Today | Limitation |
|---|---|---|
| Caption text | `clip_candidate_records.caption_text` (one string) | no per-line or per-word structure |
| Caption timing | built at render time from transcript words (`subtitle/word_timing.py`); edited text is re-aligned to spoken words (`align_edited_words`) | not stored, not editable, not previewable |
| Style | `caption_style` name → 4 themes in `subtitle/styler.py` (font, size, colours, outline, alignment) + `edits.font_size`, `edits.subtitle_offset` | no position/size box, weight, shadow, highlight, animation, grouping choice |
| Scope | per clip only | no project defaults, no "apply to selected/all" |
| Editing | `PATCH /clips/{id}` replaces fields; `render_status="stale"`; explicit re-render | no history, no undo, no concurrency check |
| Render | ASS file burned in by FFmpeg `subtitles=` | the browser cannot show the same thing before export |
| Framing | `edits.crop` (pixels) and, new this cycle, `edits.layout` (`auto`/`fill`/`fit_blur`) | no face/subject tracking (detector code exists, MediaPipe not installed, no callers) |

The good part to keep: captions are already **derived from word timings at
render time**, and edited text is **aligned back to spoken words**. The
design below makes that structure explicit and persistent instead of
rebuilding it implicitly on every render.

## 2. Caption document (one per clip)

```jsonc
{
  "version": 3,                       // optimistic-concurrency counter
  "source": { "transcript_id": "…", "clip_start": 42.02, "clip_end": 59.40 },
  "grouping": "phrase",               // "word" | "phrase" | "sentence"
  "max_chars_per_line": 32, "max_lines": 2,
  "tokens": [                          // the timing backbone
    { "id": "t17", "text": "boundaries", "start": 8.31, "end": 8.92,
      "src": "transcript",            // "transcript" | "edited" | "inserted"
      "anchor": "w1043" }             // transcript word it is aligned to (null if inserted)
  ],
  "cues": [                            // derived from tokens + grouping, editable
    { "id": "c4", "token_ids": ["t15","t16","t17"], "start": 7.80, "end": 9.10,
      "manual_timing": false }
  ],
  "style_ref": "project",             // inherits project style …
  "style_overrides": { "box": { "y": 0.70 }, "highlight": { "color": "#FFD400" } }
}
```

Rules:
- **Tokens carry time; text edits never lose sync.** Editing a cue's text
  re-runs the existing `align_edited_words` against the anchored transcript
  words; matched tokens keep their real times, inserted words are spread
  inside their neighbours' span, deleted words disappear. A full rewrite
  that cannot be aligned keeps the cue's start/end and marks
  `src: "edited"` with an evenly spread estimate (same rule as today, now
  visible in the UI as "estimated timing").
- **Cues are derived** from tokens with the chosen grouping (word / phrase /
  sentence, phrase = break at punctuation, pause ≥ 0.35 s or line length).
  A cue whose times the creator drags gets `manual_timing: true` and is no
  longer re-derived.
- **Times are clip-relative**; trimming the clip shifts/clips tokens, so
  captions stay in sync after trimming. Extending the clip pulls in the
  transcript words from the new range.
- **Positions are fractions of the frame** (0–1), so one document renders
  identically at 9:16, 1:1 and 16:9 exports and in any preview size.

## 3. Style model (project default + clip override)

```jsonc
{ "preset": "bold_social",
  "font": { "family": "Inter", "weight": 800, "size": 0.055, "line_height": 1.15 },
  "fill": "#FFFFFF", "outline": { "color": "#000000", "width": 0.004 },
  "shadow": { "color": "#00000099", "x": 0, "y": 0.003, "blur": 0.006 },
  "background": { "color": "#000000", "opacity": 0.0, "radius": 0.01, "padding": 0.01 },
  "box": { "x": 0.5, "y": 0.68, "width": 0.86, "align": "center" },   // fractions
  "highlight": { "mode": "active_word", "color": "#FFD400", "scale": 1.08 },
  "animation": { "in": "pop", "out": "none" },
  "safe_zone": "tiktok" }
```

- Effective style = deep merge of `preset` → project style → clip
  `style_overrides`. Only changed keys are stored on the clip, so a later
  project change still reaches every clip that did not override that key.
- **Apply scope** (one request shape for all three): `PATCH
  /projects/{id}/captions/style` with `{ "patch": {…}, "scope": "clip" |
  "selected" | "project", "clip_ids": […] }`. "project" writes the project
  style and **removes** the same keys from clip overrides (so it really
  applies to all); "selected" writes overrides on the listed clips.
- **Presets are real differences**, not names: e.g. classic (sentence,
  bottom, no highlight), minimal (phrase, small, light weight), bold social
  (phrase, heavy, outline, centre-low), karaoke (`highlight.mode =
  active_word` colour sweep), word-by-word (`grouping=word`, pop-in),
  podcast speaker (speaker label prefix + colour per speaker — requires
  diarization, which is **not verified**; disabled until it is), cinematic
  (sentence, letterbox-safe, serif), modern creator (phrase, background
  pill). Each preset is a style object in one file, unit-tested by rendering
  the ASS and asserting the differences.
- **Safe zones**: per-platform rectangles (TikTok/Reels/Shorts UI overlays)
  clamp `box` so captions never sit under platform UI. Today's default sits
  in the bottom ~8% — inside that UI area (seen on real renders).

## 4. Rendering — one source of truth for preview and export

- Export: `CaptionDocument + effective style → ASS` (extend the existing
  `ass_composer.py`: `\pos()` from `box`, `\k`/`\t` tags for active-word
  highlight and pop, `\bord`/`\shad`/`BorderStyle=3` for outline/shadow/box).
- Preview: the browser renders the **same document** as DOM over the
  `<video>` (absolutely positioned box in frame fractions, active token by
  `currentTime`). Parity risk: fonts. Mitigation: ship the allowed font
  files (licence check pending) to both the worker (`fontsdir` for libass)
  and the frontend; golden tests compare an exported frame with the preview
  layout box for each preset.
- Non-destructive: the document is data; nothing is re-transcribed or
  re-analysed on edit. Export renders from source media + document.

## 5. Storage and API (no destructive migration)

- `clip_candidate_records.caption_doc_json` (nullable TEXT) and
  `media_jobs.caption_style_json` (nullable TEXT): additive Alembic
  migration, no data rewritten. Missing document = built lazily from the
  transcript on first open (same code path the renderer uses today), so
  existing clips keep working.
- `GET /clips/{id}/captions`, `PUT /clips/{id}/captions` with
  `If-Match: <version>` → 409 on a concurrent edit (two tabs, autosave vs
  manual save). `PATCH /projects/{id}/captions/style` (scopes above).
- `caption_text` stays as a derived plain-text field for search and the
  existing API until the frontend moves over.

## 6. Creator Workspace foundations

> Superseded by `CREATOR_WORKSPACE.md` (cycle 4): full workspace architecture, flows, state, timeline and design system.

| Need | Design |
|---|---|
| Undo / redo | client-side command stack of JSON patches (RFC 6902) against the caption document and clip edit state; each autosave sends the current document with its version; undo is a new edit (server keeps no undo log) |
| Autosave | debounce 1.5 s after the last change; status "Saved / Saving / Offline – retrying"; 409 → reload + reapply the pending local patches |
| Version history (foundation) | `clip_edit_versions` table (clip_id, version, doc, created_at) written on explicit save/export, not on every autosave |
| Timeline | clip range on the source waveform (VIG energy already stored), caption cue track, scene-cut markers (VIG), trim handles that snap to word/sentence edges (`boundary_refinement/speech.py`) |
| Clip review | candidate list with the evidence reasons now recorded (sentences, hook/chorus, energy, dead air, shot changes); approve / reject persisted; compare two candidates side by side |
| Framing | `layout` (auto/fill/fit_blur) now; crop box drag later; face tracking after a dependency decision |
| Overlays | later: same document pattern (`overlays[]` with frame-fraction boxes and time ranges) |

## 7. Order of implementation

1. Caption document model + builder from transcript (backend, tests,
   lazy creation) — no UI change yet.
2. ASS export from the document for 3 presets + safe zones (real render
   test on the benchmark clips).
3. API with versioning + project style scopes.
4. Frontend: live preview overlay, drag/resize box, text edit with
   preserved timing, undo/redo, autosave — inside the redesigned workspace.

## 8. Open decisions (owner)

- Fonts: which families we may ship (licences) — needed for preview/export parity.
- Face tracking dependency: MediaPipe (existing code targets it) or OpenCV
  YuNet; both free, both add ~30–60 MB to the worker image.
- Diarization (podcast speaker captions) is not verified on real media.
