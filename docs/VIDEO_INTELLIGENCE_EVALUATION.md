# Video intelligence — evaluation framework, real-video benchmark, priorities

Cycle 4, 2026-11-14. Supersedes the plan text of roadmap batch B6.

**Bottom line.** Studio Horizon produces technically sound clips — all 27
exports in this benchmark passed the export quality gate (frame size, length,
sync, captions in the safe zone) and every speech clip starts and ends on
whole sentences. It does **not** yet reliably pick the moments a creator would
pick: by reading every selected clip against its transcript, about half are
editorially weak (they cut a narrative mid-argument, open on someone not yet
introduced, end on a set-up, repeat a chorus already chosen, or pick a sponsor
tagline). This is not professional video intelligence, and nothing below
claims it is.

## 1. Evaluation framework

Code: `services/benchmark/clip_evaluation.py` (tests:
`services/benchmark/tests/test_clip_evaluation.py`). One function,
`evaluate_clip`, returns every dimension as `pass / warn / fail / unmeasured /
unrated` with the evidence in words, and a verdict with the reason. No blended
score, no virality estimate.

| Dimension | How it is decided | Kind |
|---|---|---|
| Beginning / ending quality | cut inside a word = fail; > 1.5 s lead-in / > 2 s tail = warn; ending on a set-up ("Here is…", "Imagine…") whose payoff follows = warn | measured |
| Speech completeness | speech: starts and ends on sentence edges (and flags a source that itself starts mid-sentence); music: lyric-line pauses at both edges and vocals in ≥ 40 % of the clip | measured |
| Context completeness | opens on a connective ("And", "So", "That") or the first sentence refers to "she/he/they" without saying who = warn | heuristic, flags for review |
| Duration suitability | per-category accepted range (speech 15–60 s, music 10–45 s, …) | measured |
| Caption accuracy | word error rate against a reference transcript when one exists | measured / unmeasured |
| Caption sync | export quality report: A/V sync, captions present on speech | measured |
| Visual framing | export layout + safe-zone check; subject tracking reported as "not available" | measured (partial) |
| Audio quality | EBU R128 integrated loudness and true peak of the export | measured |
| Scene continuity | shot change within 0.4 s of an edge = flash frame | measured |
| Redundancy (project level) | a clip whose words mostly repeat an earlier clip (catches a chorus sung again later, which time overlap misses) | measured |
| Hook strength, narrative coherence, overall usefulness | **human only** — `unrated` until a reviewer gives 1–5; the opening words are shown as evidence | human |
| Reference match | recall (reference moments found) and precision (selected clips on a reference moment), ≥ 50 % overlap | measured |

Because three dimensions are human-only, an unrated clip can never "pass";
the honest machine verdict is "needs review", with the reasons listed.

## 2. Dataset

`services/benchmark/datasets/real_videos_cycle4.json`: six real videos on this
machine (processed only on the isolated stack, never redistributed), with
category, duration, source hash and reference moments. **The reference
moments were annotated by Claude (AI) from the transcripts and are
provisional** — the owner should review or replace them before they are used
as ground truth.

| Video | Category | Length | Notes |
|---|---|---|---|
| explainer_100s | speech (synthetic voice) | 100 s | a cut of the 207 s fixture; audio starts mid-sentence |
| creative_work_207s | speech (synthetic voice) | 207 s | full fixture; no references (same script) |
| vlog_547s | speech, talking head, one speaker | 547 s | real person; face on the right third |
| chant_60s | crowd chant + sponsor outro | 60 s | classified as **speech** by the pipeline |
| music_rick_213s | music video | 213 s | |
| music_wham_278s | music video | 278 s | |

**Missing categories (no permitted video on this machine):** real podcast,
interview, educational lecture by a real speaker, screen recording,
multi-speaker conversation. Nothing here claims anything about them.

## 3. Results (isolated stack, production selection = legacy generator)

| Video | Clips | Wall time | Worker peak | Reference recall / precision | Repeats | Reader verdict |
|---|---|---|---|---|---|---|
| explainer_100s | 5 | 252 s (113 s on an idle machine) | 1.6 GiB | 3/4 · 4/5 | 0 | 3 of 5 weak: opens on "*she* says…", ends on "Here is a practical example.", cuts the context idea before its payoff |
| creative_work_207s | 5 | 192 s | 2.1 GiB | — | 0 | 2 flagged: opens on "That…", first sentence refers to "them" |
| vlog_547s | 5 | 594 s | 2.2 GiB | **0/5 · 0/5** | 0 | a list of objects; opens on "*he* would buy…"; ends on an unanswered question; the five strongest arguments never chosen; **every clip centre-cropped through the speaker's face** |
| chant_60s | 2 (5 asked) | 68 s | 1.8 GiB | **0/2 · 0/2** | 0 | the chant chorus missed; the **sponsor tagline** selected |
| music_rick_213s | 5 | 416 s | 2.1 GiB | 2/3 · 1/5 | **3** | three clips are the same chorus again |
| music_wham_278s | 5 | 769 s | 2.2 GiB | 1/3 · 1/5 | **3** | three repeats; #2 is the fade-out outro; two start mid-chorus; verse never chosen |

Technical: 27/27 exports passed the quality gate (1080×1920, A/V within
0.02 s). Music exports have true peaks above −1 dBTP (0.4 dBTP max) — the
source mastering, flagged as "may clip after encoding". Captions: no reference
transcripts for these videos, so caption accuracy is **unmeasured** here (the
TTS references from cycle 3 measured 0 % WER; known real-audio errors: "save
me" → "step me", "old cassettes" → "okasets").

**Fixes verified on real output this cycle**: loudness reasons (the "−4.8 dB
quieter" claims were false; ffmpeg measured the clips within 0.4 LU — fixed,
re-run shows no loudness claim) and set-up endings (the clip ending on "Here
is a practical example." is no longer selected).

## 4. Why clips are weak (root causes in the pipeline)

1. **Unit of understanding is the sentence, not the idea.** Candidates are runs
   of whole sentences scored by density/energy/pacing; nothing knows where a
   topic or argument starts and ends, so clips stop after the set-up of an
   idea or start in the middle of one.
2. **No reference resolution.** "She", "he", "that" at the start are not tied
   to who/what was introduced before.
3. **Redundancy is time-based.** Overlap > 50 % is a duplicate; the same
   chorus 60 s later is not.
4. **Category comes from audio alone.** A chant is "speech", so chorus logic
   never runs; there is no notion of advert/sponsor, intro or outro.
5. **Framing ignores people.** Layout is fill or blurred-fit from edge detail;
   no face/subject position (MediaPipe measured, not integrated).
6. **Ranking signals are surface signals.** Information density, energy,
   pacing, loudness, repeats — none measures "is this a complete, interesting
   point".

## 5. Category-aware strategy

| Category | Candidate unit | Must hold | Ranking evidence | Redundancy |
|---|---|---|---|---|
| Speech: vlog / motivational / education | an **argument**: claim → support → landing, built from topic segments | starts on a self-contained sentence (no unresolved pronoun), ends on a payoff, not a set-up or open question | topic salience, self-containment, hook sentence, delivery | by topic, not time |
| Conversation: podcast / interview | **question + answer** pair; speaker turns | both speakers' context present; no cut mid-turn | answer quality, turn energy | by topic |
| Music | **song section**: verse / chorus / bridge from lyric repetition structure | starts on a section start, ends on a line end, vocals present | the first full chorus first, then distinct sections | by lyrics |
| Screen recording | **task step**: action + visible result | the result is on screen before the end | visual change + narration | by step |
| No speech | shot sequence | whole shots | motion / visual change | by shot |

Detection: combine the audio class (exists) with diarization (speaker count),
lyric repetition structure, scene-change rate and text-on-screen density.
Every category keeps generating **several candidate boundaries per moment**
(the sentence-run generator already does) and the evaluation framework above
is run on every candidate, not only the winners.

## 6. Prioritised improvements

| # | Improvement | Evidence it is needed | Effort | Kind |
|---|---|---|---|---|
| 1 | Face-aware crop (MediaPipe, static per clip) when layout is fill | vlog: face cut in 50/51 frames; fix demonstrated on a real frame; crop-space bug fixed | M (image +~200 MB, one integration point) | engineering |
| 2 | Lyric-based redundancy + section-start alignment for music | 6 of 10 music clips repeat a chorus; 2 start mid-chorus | S | engineering |
| 3 | Context guard: penalise openings with an unresolved person pronoun; extend back one sentence when the antecedent is right before | explainer #3, vlog #2 | S | engineering |
| 4 | Topic segmentation (embedding similarity between adjacent sentences + discourse markers "The second idea…", "Here is…") and argument-level candidates | explainer #2/#5, vlog 0/5 recall | M–L | research → engineering (local sentence-embedding model, free) |
| 5 | Category detection beyond audio class (chant ≠ speech, sponsor/outro detection) | chant: chorus missed, sponsor picked | M | engineering |
| 6 | Reviewer loop: approve/reject + 1–5 ratings stored per clip, fed into this framework | human-only dimensions are unrated today | S–M | product |
| 7 | Optional LLM judge for hook/coherence (local model first; paid API only with owner approval and cost estimate) | narrative quality cannot be measured by rules | M | research |
| 8 | Whisper small for music/noisy audio only | small fixes real lyric/vlog errors; cost in PROJECT_STATUS cycle 4 | S | decision |
| 9 | Diarization for conversations | needed for podcast/interview units | M | research (needs permitted videos) |

Already done this cycle (smallest evidence-backed fixes): set-up endings are
penalised in the generator; loudness reasons corrected; the evaluation
framework catches pronoun openings, set-up endings, fade-outs, mid-sentence
sources and repeats.

## 7. How to re-run

1. Isolated stack up (`scratchpad/verify-stack/run.sh`, project `reeliq-verify`).
2. Process: `bench_run.py <out> label=category=<file.mp4> …` (uploads with a
   throwaway account, saves clips, MP4s, export loudness, source shot changes).
3. Copy the stored word-level transcripts (the public transcript endpoint has
   no word timings) and run `bench_eval.py <out> services/benchmark/datasets/real_videos_cycle4.json <report.json>`.
   (Both scripts live in the session scratchpad; promoting them to
   `services/benchmark/` is next-cycle work.)

---

# Cycle 5 (2026-11-15): why the vlog failed, and what changed

## 8. Investigation of the vlog selection failure (0 of 5 arguments)

Method: the production generator and ranker run offline on the stored vlog
transcript (`scratchpad/p5/why_vlog.py`); for every reference argument, the
best covering candidate and its rank and score components were printed.

| Finding | Evidence |
|---|---|
| **Whole arguments were never candidates.** Candidates start only inside "high-scoring clusters" and are capped at 45 s; arguments run 34–52 s and span cluster edges. | 2 of 5 arguments had **no** candidate covering half of them; the other 3 had one partial candidate each (ranks 8, 17, 21). |
| **The ranking could not tell content apart.** Density (1.0) and energy (~0.99) are saturated on almost every candidate; keyword score is 0 everywhere (domain keywords never match). | The order came down to pacing: the #1 pick, a fast list of objects, won on pacing 0.946. |
| **Nothing judged completeness or context.** Sentence edges were respected, but not topic edges, missing antecedents ("he would…"), or set-ups whose payoff is cut. | #2 opened on "he", #5 ended on an unanswered question, #4 on "Here is a practical example." (explainer). |

The problem was what a candidate *is* and what makes one good — not a missing
signal — so no new engagement signal was added.

## 9. Changes (implemented, unit-tested; offline A/B below; real-world run in §11)

`services/clip_detection_engine/segmentation/content_units.py`, wired in
`ClipGenerator._with_content_units`, and the final selection in
`orchestration/tasks/clip_detection.py`:

1. **Topic blocks** — sentence ranges split where the vocabulary changes
   (lexical cohesion between neighbouring sentence windows, TextTiling-style),
   at explicit discourse markers ("Which leads me into my next thing", "The
   second idea…", "Here is…") and at long pauses. Music: sections split at
   instrumental gaps and where a repeated lyric run (chorus) begins or ends.
2. **Content-unit candidates** — whole blocks, the longest openings/closings
   of long blocks, and two-block stories, up to the product's 60 s limit,
   added after the overlap resolver so they cannot be pruned.
3. **Repair, then judge** every candidate:
   - opening on "and/so/which" or on "he/she/they" with no one introduced →
     start up to two sentences earlier inside the topic; if impossible,
     penalised with the reason shown;
   - ending on a set-up ("Here is…", "Imagine…") or question → extended to
     its payoff; a transition ("Which leads me into my next thing.") is never
     a good ending;
   - whole topic / ends on the topic's end / starts mid-topic; list without a
     point; question-claim-number opening;
   - music: start at the section start (no mid-chorus starts), prefer the
     first time a chorus is heard, mark clips with vocals in under half.
4. **Content decides, the old score breaks ties** — speech score =
   0.75 × content completeness + 0.25 × the old engagement score
   (`CONTENT_WEIGHT`). No minimum duration and no timestamp offsets.
5. **Diversity without padding** — a lower-ranked clip is a repeat when ≥ 70 %
   of its words were already heard in the clips selected before it (catches a
   chorus sung again later, which time overlap misses). Fewer clips are
   returned rather than repeats.

## 10. Offline A/B (same transcripts, same references, no media evidence in either arm)

| Video | Recall before → after | Precision before → after | Repeats | Note |
|---|---|---|---|---|
| vlog_547s | **0/5 → 3/5** | 0/5 → 2/5 | 0 → 0 | tactile, monsoon and Corvette arguments now selected whole (40–58 s) |
| explainer_100s | 3/4 → 3/4 | 3/4 → 5/5 | 0 → 0 | the "Here is a practical example." ending is gone |
| chant_60s | 0/2 → 1/2 | 0/2 → 3/5 | 0 → 1 | chorus now found; one repeat remains |
| music_rick_213s | 1/3 → 1/3 | 1/5 → 1/4 | 2 → 1 | fewer repeats; first chorus still not chosen |
| music_wham_278s | 2/3 → 2/3 | 2/5 → 1/2 | 2 → 1 | 2 clips instead of 5 (the rest were repeats) |

Honest reading: a clear gain on speech (the failure that motivated the cycle),
neutral-to-slightly-better on music. References are still AI-annotated (§2).

## 11. Real-world run: 14 YouTube videos, production pipeline (cycle 5 completion, 2026-11-16)

**Setup.** 14 Creative Commons (CC BY) YouTube videos, 7 categories × 2:
education, interview, panel, podcast, screen recording, vlog, music. Each ran
through the real pipeline on the isolated stack (`reeliq-verify`), with the
production selection (legacy generator + content units + media evidence; V2
off), Whisper base int8, 5 clips requested. Twelve ran on the final build, on
the split workers (§12). The two music videos are from run 3 (same selection
code; they completed before the split).

**Signals (no AI annotation).**
* *Viewer behaviour*: YouTube "most replayed" heatmap. Public for 5 of 14.
  **No retention curves**: those are owner-only, so "audience retention" is
  measured only through this heatmap.
* *Structure*: the creator's chapters (9 of 14).
* *Transcript reference*: creator-uploaded subtitles for 3 videos give a real
  word error rate. For the others, YouTube auto-captions are another speech
  recognizer, so that figure is *agreement*, not accuracy.
* *Clip checks*: `services/benchmark/clip_evaluation.py` (edges, sentence
  completeness, opening context, duration), plus loudness measured on the
  exported MP4.

### 11.1 Processing

14/14 completed and 69/69 clips rendered. Run 3, on the old single worker,
completed 2/10 (§12).

| Video | Length | Transcribe | Analyse | Render (5 clips) | Notes |
|---|---|---|---|---|---|
| edu_linguistics | 446 s | 5.7 min | 0.8 min | 13.6 min | |
| edu_sociology | 550 s | 5.7 | 4.3 | 18.3 | run 3: transcription time limit |
| interview_andy_griffiths | 385 s | 1.7 | 1.4 | 93.5* | *includes the 81 min recovery after a deliberate worker restart (§12.4) |
| interview_ielts | 451 s | 4.9 | 2.0 | 16.1 | run 3: hard-killed, stuck "transcribing" |
| panel_nhgri | 885 s | reused | 1.0 | 10.2 | run 3: lock lost |
| panel_ou_crime | 604 s | 3.9 | 2.5 | 10.7 | run 3: lock lost |
| podcast_talking_chimps | 892 s | 6.2 | 2.3 | 4.7 | punctuation repair applied |
| podcast_two_geeks | 517 s | 2.9 | 1.8 | 25.5 | |
| screen_nvda | 541 s | 3.6 | 1.6 | 9.2 | |
| screen_qprompt | 567 s | reused | 4.0 | 30.1 | run 3: stuck "exporting" |
| vlog_barbados | 562 s | reused | 3.6 | 11.2 | run 3: lock lost |
| vlog_gouda | 965 s | reused | 7.9 | 18.6 | run 3: lock lost |
| music_neffex | 266 s | 2.0 | 7.1 | 20.7 | run 3 (contended) |
| music_synthony_live | 273 s | 3.3 | 7.4 | 11.9 | run 3 (contended); instrumental |

"Reused" means a retry reused the transcript saved by run 3 (the same model).
Those four did **not** go through the new punctuation repair.

**Rendering is now the slowest stage**: 82–294 s per 30–50 s clip on an idle
media worker, using libx264 `fast`, face sampling and caption burn-in. Not yet
profiled.

### 11.2 Transcript quality

| Video | Reference | WER | Words / sentence end |
|---|---|---|---|
| panel_nhgri | human subtitles | **12.7 %** | 23 |
| screen_nvda | human subtitles | **15.5 %** | 12.6 |
| edu_sociology | human subtitles | **16.7 %** | 21 |
| edu_linguistics, podcast_two_geeks, interview_ielts | auto-captions (agreement) | 3–6 % | 12–16 |
| interview_andy_griffiths, vlog_gouda, panel_ou_crime | auto-captions (agreement) | 8–13 % | 10–20 |
| podcast_talking_chimps | auto-captions (agreement) | 17.5 % | **9.6** (was 484 before the repair) |
| vlog_barbados | auto-captions (agreement) | 25.3 % | 10 |
| music_neffex | auto-captions (agreement) | 65 % | sung lyrics |
| screen_qprompt | none (subtitle request rate-limited, HTTP 429) | — | **83.8**: partly collapsed, transcript reused |
| music_synthony_live | none (instrumental) | — | — |

Against human subtitles, Whisper base scores 12.7–16.7 % WER on clear English
speech. That is the accuracy ceiling every downstream text heuristic works
from.

**Punctuation collapse.** Root cause, measured: on the 892 s podcast, Whisper
base wrote 5 sentence ends in 2,419 words, all in the first minute. The result
is deterministic (two runs identical, no temperature fallback): the decoder
conditions on its own unpunctuated text. Candidate fixes, tested on the full
file:

| Variant | Sentence ends |
|---|---|
| As-is | 5 |
| No conditioning on previous text | 136 |
| Punctuated initial prompt | 269 (same words ±0.2 %) |

As a *default*, the prompt changed 3–10 % of the words on the other videos.
It also cut punctuation on a normal interview (96 → 67). So it now runs only as
a *repair*: when a transcript of ≥ 300 words has more than 60 words per
sentence end, it re-decodes once and keeps the result only if the word count
stays within 5 % (`transcriber._repair_punctuation`; recorded in
`speech_detection.punctuation_repair`). In production it was applied on the
podcast (→ 9.6 words per sentence end) and correctly left alone on the
interviews.

### 11.3 Clip quality, ranking and viewer signals

Across the 60 speech clips:
* **51/60** pass every edge, completeness and context check;
* 9 open with an unresolved "it / they / he";
* 2 end mid-sentence.

Chapter crossings: 6 of 69 clips.

Defects that the checks do not catch, found by reading the clips:

1. **Calls to action rank first.** "…click like and subscribe" is
   edu_sociology #1. Others: interview_ielts #1 ("thank you for making it this
   far") and #4 (a free-gift plug), and screen_qprompt #1 (producer credits and
   Patreon). Nothing in selection recognises outros or promotions.
2. **Fragments outrank whole answers.** 22 of 60 speech clips (37 %) are
   under 15 s, and 5 of 12 speech #1 clips are a question, or a question plus
   half an answer, of 5–8 s. Examples: andy_griffiths #1 cuts at "My favourite
   part of the show."; panel_nhgri #4 is the moderator's "Raju has been waiting
   patiently". The ranker's scores sit in a narrow band (0.69–0.82), so short
   dense snippets win.
3. **No audio normalisation.** Exported loudness ranges from −6.8 to −30.8 LUFS.
   Only 7 of 69 clips fall within −16 to −12 LUFS, the range short-form
   platforms play at. The renderer has no loudnorm step.

**Viewer signal (5 videos with a heatmap).** Replay lift is the replay value
inside the clips relative to the video's average; 1.0 means average.

| Video | Peaks covered | Lift, production | Lift, cycle-4 selection |
|---|---|---|---|
| edu_linguistics | 1/3 | 0.76 | 0.65 |
| interview_ielts | 0/3 | **0.58** | 0.83 |
| screen_nvda | 0/3 | 0.94 | 1.20 |
| music_neffex | 2/3 | 1.18 | 1.18 |
| music_synthony_live | 2/3 | 0.96 | 0.83 |

Honest reading: on speech, the clips are **not** where viewers replay (lift
below 1 on all three). On music they are near average. With 5 videos this
is evidence of absence, not proof; it is the best viewer signal available
without owner analytics.

### 11.4 Best and worst clip per video

Judged from the evidence above and the clips' opening and closing words.
Full per-clip dump: `scratchpad/p5/results/clip_dump.txt`.

| Video | Best | Worst |
|---|---|---|
| edu_linguistics | #5 (36 s): the scope of linguistics; the only clip on a replay peak (lift 1.51) | #3 (21 s): beginner intro; mistranscribed ending ("worth while in a tent"); lift 0.42 |
| edu_sociology | #3 (37.5 s): applying strain theory to education; complete | **#1 (6.5 s): "click like and subscribe"** |
| interview_andy_griffiths | #3 (34 s): "Where did you get the idea for spy cows?" plus the full answer | #1 (7.6 s): question, answer cut after one sentence |
| interview_ielts | #5 (16 s): TV-news question and complete answer | **#1 (7.6 s): question, then the outro** |
| panel_nhgri | #5 (57 s): in-silico replication, substantive (opens on "they") | #4 (5.4 s): moderator hand-off |
| panel_ou_crime | #2 (41 s): the closing argument for a "safer world" | #3 (6.7 s): "Can you say who you are…" |
| podcast_talking_chimps | #5 (16.5 s): a complete reflection | #1 (5.6 s): a fragment ("Sorry. Just think about the words…") |
| podcast_two_geeks | #3 (40 s): "Type one…", a whole section (sectioning works) | #2 (9.2 s): heading plus one sentence |
| screen_nvda | #1 (28 s): NVDA vs VoiceOver explained | #4 (8.1 s): the screen reader's own announcement |
| screen_qprompt | #2 (34 s): the opening, which introduces the tool | **#1 (39 s): credits and Patreon outro; ends mid-sentence** |
| vlog_barbados | #1 (42 s): a whole scene (arrival, taxi fare exchange) | #3 (8.5 s): Starbucks mobile-order filler |
| vlog_gouda | #2 (35 s): a landmark and a recommendation; complete | #3 (12.7 s): train-home outro |
| music_neffex | #4 (39 s): lift 1.5, covers the most-replayed part | #1 (7.4 s): ranked first, under the music minimum |
| music_synthony_live | #2 (35 s): lift 1.47 | #5 (36 s): the intro, lift 0.2; #1 is 59 s, above the music maximum |

### 11.5 What "video understanding" really is today

* **Measured from the media**:
  * speech (Whisper base, 12.7–16.7 % WER);
  * speech/silence (Silero VAD);
  * RMS energy;
  * shot cuts;
  * faces (BlazeFace, used only for framing).
* **Heuristic, text-only**: topic blocks, rhetorical and keyword scoring, the
  "emotion" engine (keyword lexicon, flat 0.17–0.21 on every video) and the
  "story" engine. These are **not** emotion recognition or narrative
  understanding.
* **Absent**:
  * embeddings and any language model;
  * speaker diarization (pyannote not installed; the fallback is never called
    in production);
  * prosody and pitch;
  * audio event classification;
  * visual content understanding beyond faces and cuts;
  * audience data (heatmap only, read here for evaluation, not used by
    selection).

**Verdict:** the pipeline reliably produces clean, renderable, mostly
well-bounded clips. It does **not** yet pick the moments a person would pick:
calls to action and fragments outrank substance, and on speech the clips miss
the replay peaks.

## 12. Reliability: resource separation, before/after, worker recovery (cycle 5)

### 12.1 Root cause of the run-3 failures (measured)

Hardware: a Ryzen 5 5500U (6 cores, 12 threads) with 7.3 GB of host RAM. The
Docker VM has 3.7 GB of RAM and 1 GB of swap.

* One Whisper base decode takes **600 MB** and is fastest at **4 threads**:
  57 s for 385 s of speech, against 158 s at 8 threads.
* Two at once: 112–114 s each, so no throughput gain.
* Four at once: **848–871 s each, 889 s in total**, 3.6× worse than running
  them one after another. Redis ping reached 4.2 s, and the kernel OOM-killed
  a pool process.
* Run 3, with 4 heavy stages at once, filled the 1 GB swap. The worker cgroup
  recorded 6 OOM kills (including 3 ffmpeg renders, exit −9). Lock heartbeats
  were silent for 79–118 s against a 60 s TTL, and Redis socket timeouts
  followed. Transcription ran 22–65 min (3 time limits), against 1–6 min idle.

### 12.2 Fixes

* **Workers split** (`docker-compose.yml`; same image, no new infrastructure):
  * `worker` (concurrency 2): download/ingest, clip selection, export, default
    queue;
  * `worker-media` (concurrency 1): normalise, transcribe, analyse, render;
    Whisper at 4 threads.

  Celery concurrency is per worker, not per queue, so this is the minimum
  separation.
* **Stuck-job bugs**, each with a regression test that fails without the fix:
  * a task hard-killed by the time limit left the job "transcribing" forever
    (`HorizonTask.on_failure` now ends it as failed and retryable);
  * a partial render (2/5 clips) left the job "exporting" forever (the render
    reported failure, so the queued export was dropped);
  * a lost lock on the current run now ends the job as failed (it was left
    running).
* **Heartbeat**: one failed Redis call no longer counts as a lost lock; the
  heartbeat retries until one interval before the TTL expires.

### 12.3 Before/after (same 12 videos)

| | Run 3 (one worker, concurrency 4) | Re-run (split) |
|---|---|---|
| Completed | 2/10 | **12/12** |
| OOM kills | ≥ 6 | **0** |
| Longest heartbeat gap | 79–118 s (locks lost) | **20.4 s** (on schedule; 632 samples) |
| Peak worker memory | ~2.9 GB, swap full | 2.3 GB combined (media worker 1.96 GB) |
| Transcription | 22–65 min | 1.7–6.2 min |
| Analyse | 7–31 min | 0.8–7.9 min |
| Idle worker memory | 1.34 GB | 384 MB |
| Wall time, 12 videos | — | 4.3 h (heavy stages strictly serial) |

The media worker still recorded 163 s of memory stalls across 4.3 h, so
memory is tight but nothing was killed. Throughput is now bounded by
rendering (§11.1).

### 12.4 Worker recovery: root cause of the slow requeue (investigated, not yet fixed)

**Observed.** `docker restart worker-media` during a 5-clip render: the
soft-shutdown window (60 s) expired and Docker SIGKILLed the worker at its 90 s
grace period. The unacknowledged task then waited for the broker visibility
timeout (3,900 + 600 s) and was redelivered **81 min** later. The job then
completed correctly, with no duplicate clips or artifacts (5 records, 5
distinct renders) and no leftover temp files. Restarts during transcription and
analysis were fine, because those tasks finished inside the window.

**Root cause** (reproduced in a throwaway worker on Redis db 14, same image and
settings):
1. `REMAP_SIGTERM=SIGQUIT`, which we set so Docker's SIGTERM triggers the soft
   shutdown, also makes billiard use **SIGQUIT** as the signal that cancels
   pool children when the window expires.
2. SIGQUIT's default action is to terminate **with a core dump**. The Docker
   Desktop VM pipes core dumps to `/wsl-capture-crash`, and for a pipe pattern
   the kernel ignores `ulimit -c 0`.
3. A child holding MediaPipe/LiteRT (25 threads, hundreds of MB) streams its
   whole memory image into that pipe. Observed: the main thread in
   `pipe_write`, the other threads in `do_exit`. That takes 25–55+ s.
4. Meanwhile the parent waits with no deadline in `pool.stop()` (billiard
   `join` → `asynpool._flush_outqueue`, stack captured via SIGUSR1). So
   60 s + the dump exceeds the 90 s grace period, Docker SIGKILLs the worker,
   and kombu never restores the unacknowledged message.

**Evidence:**

| Repro task | Core dumps | Stop time | Requeued at once |
|---|---|---|---|
| Python loop, subprocess, non-daemon thread | enabled | 13–14 s | yes |
| MediaPipe detector | enabled | 49, 53, 61, 65 s (SIGKILLed); 38 s once | no; once yes |
| MediaPipe detector | `--ulimit core=1:1` | **13 s** | **yes** |

**Ruled out:**
* Queue acknowledgement: `acks_late` is correct; requeue simply needs a clean
  connection close.
* Visibility timeout: correct by design. It must exceed the task time limit,
  and it only determines the length of the fallback.
* Job lock and heartbeat: worked as designed. The lock expired 60 s after the
  kill, and the redelivered task re-acquired it with the same task id.

**Proposed recovery design (awaiting approval; not implemented):**
1. *Remove the root cause*: pool children exit without a core dump on the
   cancel signal. Either install a SIGQUIT handler in each child (a
   `worker_process_init` hook that unwinds like billiard's own SIGTERM
   handler: `finally` blocks run, the lock is released, nothing is committed),
   or set `ulimits: core: 1` on both workers. The handler is portable; the
   ulimit is defence in depth.
2. *Bound shutdown*: keep `stop_grace_period` ≥ the soft window + 30 s, and
   test it with a heavy child in CI-like conditions (the repro above).
3. *Recover from unclean deaths* (SIGKILL, OOM, host crash) without waiting
   75 min: a periodic reconciler finds jobs in an active state whose Redis
   lock has been absent for > 2× its TTL, and with no live task, and ends them
   as failed ("interrupted"). It then auto-retries through the normal retry
   path, at most N times. Retry claims a new epoch, so when the old message is
   eventually redelivered it is skipped as stale. Result: no duplicate commits
   (epoch + lock), no lost jobs, bounded retries. It would also clear the 16
   old stuck jobs found in the verify database.
4. *Partial outputs*: renders already write `.tmp.mp4` and move into place
   only on success, and stage outputs use deterministic paths, so re-runs
   overwrite. The reconciler should also delete orphaned `.tmp.mp4` files
   older than the task time limit.

### 12.5 Close-out (2026-11-16): implemented, then verified on the real Docker workers

| Change | Verification on the real stack |
|---|---|
| **No core dumps on workers** (`ulimits: core: 1`, docker-compose.yml). The child SIGQUIT handler from the design was built and measured, then **removed**: alone it did not help (26 s in the repro, about the same as without it). Disabling dumps did (11–12 s). | `docker restart worker-media` mid-render, after face framing had loaded MediaPipe: **70 s**, "Restoring 1 unacknowledged message(s)", redelivered 20 s later. The job completed: 4 clips, 4 renders, no duplicates. Before the fix: SIGKILL at 90 s, redelivery after 81 min. |
| **Stuck-job reconciler** (`api/services/stuck_jobs.py`, a 60 s loop in the API, Celery mode). A job counts as stuck when it is in an active state, has no lock, has no queued message, and has been idle for more than 10 min. Recovery claims a new run through the normal retry path; at most 2 automatic retries; owned jobs only; older than 24 h means failed, not re-run. | **SIGKILL of worker-media mid-transcription**: the job was ended and retried after **9.3 min** (idle 619 s), against 75 min before. On deploy it ended **7 owned jobs** stuck for 37–62 h (failed, retryable), retried 1 recent job (completed), and left 2 unowned rows alone. |
| **Status reporting**: in Celery mode `queue.state` is `waiting` until a worker actually starts the stage; the UI says "Waiting for a free worker" instead of "Rendering". | API and frontend regression tests. |
| **Transcript reuse**: a retry reuses a transcript only if it was made by the same model, compute type and `DECODER_VERSION` (now 2). | Run against the real files in the worker: screen_qprompt's run-3 transcript is now re-transcribed; a new version-2 transcript is reused. |

**New finding while verifying:** the SIGKILL-recovered retry then **failed at download**
(YouTube HTTP 403), although the media was on disk. Acquisition never reuses downloaded
media (`orchestration/recovery/artifact_reuse.py` is dead code), so every retry, automatic
or manual, depends on YouTube. Recovery itself worked (the job ended visibly, not stuck),
but an automatic retry cannot complete while YouTube refuses. Listed first in
`docs/CYCLE6_PLAN.md` §7.

**No duplicate run:** the killed worker's own message came back when the visibility timeout
expired (11:15:04), and was skipped in 0.3 s: "Task not run: job owned by another run",
reason `stale`. Nothing was committed, and no unacknowledged messages remained.

Known shortcut in the reconciler: a pass that lands in the milliseconds between a message
being delivered and its task taking the lock restarts the job once. That is wasted work,
not a duplicate: the delivered task finds its run stale and skips.
