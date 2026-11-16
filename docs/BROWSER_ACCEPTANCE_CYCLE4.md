# Browser acceptance test — caption editor and clip page (cycle 4)

Date: 2026-11-14. Real Chrome (DevTools protocol) against the isolated Docker
stack (`reeliq-verify`, API 127.0.0.1:18000) through the Vite dev server,
React StrictMode on, a fresh account registered through the signup page, the
100 s demo video uploaded through the New Project page.

How inputs were driven: clicks, keyboard (Enter, Tab, Ctrl+Z, Ctrl+Y, Home,
arrows) and a mouse drag went through real input events. Two controls could
not be driven by the automation tool: `<input type="color">` (its value was set
with the native setter plus an `input` event, which is what a colour-picker
choice produces) and the caption resize handles (pointer events dispatched at
the handle's on-screen coordinates). Video frames were compared by eye; audio
was checked by measurement (ffprobe, EBU R128), not by listening.

## Result

Every listed interaction works in the browser after the fixes below, and the
exported MP4 matches the preview for the checked frames (text, wrapping, font,
colour, position, framing). 30 defects were found: 26 fixed with regression
tests, 1 was a tool limitation, 3 remain open (minor, listed at the end).

## Checklist

| Interaction | Result |
|---|---|
| Select a caption in the preview / from the cue list | ✅ seeks, shows safe zone and handles |
| Drag caption (real mouse drag) | ✅ saved; clamped into the platform safe zone (D11 fixed) |
| Resize width / text size by handles | ✅ 296→247 px, 5.2→6.6 % (pointer events) |
| Move / resize by keyboard | ✅ arrows, + / −, [ / ] (new, D10) |
| Edit a word ("Real IQ" → "ReelIQ") | ✅ one token spanning both words' time, neighbours keep timing |
| Edit caption timing | ✅ valid change saved; invalid change shows a message (D23 fixed — it used to blank the page) |
| Emphasis (keywords) per word | ✅ toggled on/off, saved |
| Fonts, weights, colours, outline, shadow, background, highlight, alignment, animation, capitals | ✅ applied in preview; weight snaps to one the font ships (D13) |
| All three presets (karaoke, creator bold, clean) | ✅ previewed and exported |
| Scope: this clip | ✅ "own value" marks shown on overridden fields |
| Scope: selected clips | ✅ 2 clips updated; grouping now regroups saved documents (D18) |
| Scope: entire project vs clip overrides | ✅ untouched clip follows project; customised clip keeps its own font/colour and is reported (D19) |
| Reset to project defaults | ✅ style overrides cleared, text corrections kept |
| Undo / redo (buttons, Ctrl+Z / Ctrl+Y) | ✅ (click on Undo initially hit the logo under the sticky header — D12 fixed) |
| Autosave | ✅ 1.5 s after the last change; version increments |
| Browser refresh recovery | ✅ unsaved change recovered from the browser draft and saved |
| Two tabs editing at once | ✅ conflict detected; "Keep mine" / "Load theirs" (D25 fixed) |
| Captions off for a clip | ✅ export has no captions across the whole clip |
| Export edited clips and compare with preview | ✅ frames at 0.7 s (clip 2) and 3.0 s (clip 5) match; untouched clips render the project preset |
| Every export passes the quality gate | ✅ 1080×1920, audio/video within 0.02 s, layout recorded |

## Defects

| # | Severity | Defect | Root cause | Status |
|---|---|---|---|---|
| D4 | **blocker** | Project page stuck on "Loading project…" forever after an upload | `useJob` kept its cancel flag in a `useMemo` shared across effect runs; StrictMode's remount cancelled it for good | fixed; test harness now renders in StrictMode (6 tests reproduced the hang) |
| D23 | **blocker** | An overlapping caption time blanked the whole page | validation threw inside the undo-history reducer during render, outside the `try/catch` | fixed: edits validated before they enter history; component test |
| D24 | **blocker** | The error screen itself crashed (blank page) | fallback used a router `<Link>` but the boundary sits outside the router | fixed: plain link; test fails on the old code |
| D8 | major | Untouched clips exported with the old "Bold" theme while the editor previewed karaoke; two caption UIs on one page | two caption systems; old one used whenever no caption document was saved | fixed: one engine; the style chosen at project creation maps to a preset; old controls replaced by "Burn captions" + Format |
| D7 | major | Preview showed a centre crop, export used blurred-background framing | the auto layout decision was never recorded | fixed: decision stored in the quality report; preview draws the same framing |
| D18 | major | "Word" grouping applied to selected clips: export showed words, editor showed phrases | API state did not regroup a saved document; renderer did | fixed (API test) |
| D25 | major | Conflict notice promised edits were kept; its only button discarded them | Reload dropped the draft (version mismatch) | fixed: Keep mine / Load theirs (component test + browser) |
| D29 | major | Clean preset produced four-line captions over a third of the frame | sentence grouping allowed 30 % over `max_chars`; clean's 42 chars ≈ 3–4 lines at 9:16 | fixed: hard cap, clean = 34 chars (two lines); Python/JS parity fixture regenerated |
| D22 | major | Format (export profile) disappeared once captions were edited | it lived inside the hidden old caption block | fixed |
| D30 | major | "quieter delivery (−4.8 dB)" on clips ffmpeg measured within 0.2 LU | mean of dB frames (pauses drag it down) vs median of the video | fixed: power averages on both sides (test from the real case) |
| D11 | minor | Dragging stored the unclamped point → dead zone on the next drag | stored raw pointer value | fixed |
| D10 | minor | Resize handles unusable by keyboard / screen reader | spans without roles | fixed: keyboard moves/resizes the caption; handles marked decorative |
| D12 | minor | Controls scrolled into view sat under the sticky header | no scroll padding | fixed |
| D13 | minor | Lato showed weight "400" while rendering 800 | family change kept a weight the font lacks | fixed (test) |
| D19 | minor | Project preset change did not report clips keeping their own font | compared only the key `preset` | fixed (test) |
| D27 | minor | "Captions off" note appeared only after reload | editor did not reload on that change | fixed |
| D28 | minor | Preview caption box padding differed from the export | CSS padded left/right only; libass pads all sides | fixed |
| D14, D26 | minor | Recovered-draft notice stuck; reset confirmation wiped instantly | notice handling on save | fixed |
| D1, D2 | minor | "No account required", "This build has no accounts", privacy page "no authentication" | stale copy | fixed |
| D3 | minor | New Project style names did not match the editor presets | old theme labels | fixed |
| D9 | env | Isolated stack ran an older image | not rebuilt after cycle 3 | rebuilt (twice this cycle) |
| D5 | — | Clip-count slider ignored a scripted value | automation tool limitation; keyboard sets it correctly | not a defect |

## Open

| # | Defect |
|---|---|
| D6 | The project shows the server's file name (`e935….mp4`), not the uploaded file's name |
| D15 | "Why this clip → Transcript excerpt" does not reflect caption corrections (it is the transcript; label could say so) |
| D17 | A grouping change in selected/project scope is not previewed before "Apply" |
| — | Undo history does not survive leaving the page (by design today; version history is planned) |

Final browser re-check of D28/D29 after the last rebuild: see `PROJECT_STATUS.md`, cycle 4.
