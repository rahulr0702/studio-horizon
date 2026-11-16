# Cycle 6 plan: genuine video intelligence (proposal, awaiting owner approval)

_Status: **plan only, nothing implemented.** Written 2026-11-16 from the cycle-5 evidence
(`docs/VIDEO_INTELLIGENCE_EVALUATION.md` §11–12)._

**Goal:** Studio Horizon chooses the moments a skilled editor would choose, and can say
*why*. A good clip has:

* a compelling opening;
* a meaningful payoff;
* complete context and standalone value;
* storytelling or informational value;
* the right length;
* a natural ending.

## 1. Where we are (audited, not assumed)

| Area | What exists | Kind |
|---|---|---|
| Speech | Whisper base int8, 12.7–16.7 % WER against human subtitles; punctuation repair | **ML model** |
| Speech / silence | Silero VAD | **ML model** |
| Faces | BlazeFace (MediaPipe), used only for framing | **ML model** |
| Energy, shot cuts | RMS energy, histogram cuts | Signal processing (measured) |
| Topics | `topic_intelligence`, `content_units.topic_blocks` (lexical overlap, headings) | Heuristic, text-only |
| "Emotion" | `emotion_intelligence`: keyword lexicon; 0.17–0.21 on every video | Heuristic (**not** emotion recognition) |
| "Story", rhetoric, keywords | `story_intelligence`, `scoring/*` | Heuristic, text-only |
| Speakers | `speaker_intelligence` (heuristic); `SpeakerDiarizer` MFCC fallback never called in production | Heuristic / absent |
| Content type | `content_type_router` (keyword rules); does not change production selection | Heuristic |
| Selection (production) | Legacy `ClipGenerator` + content units + media evidence | Heuristic ranking |
| Selection (V2, **off**) | `candidate_generation → candidate_evaluation (pluggable dimensions with evidence) → candidate_ranking → portfolio_selection → boundary_refinement` | Heuristic, but **good contracts** |
| Graph | `video_intelligence_graph`: versioned layers per video | Infrastructure (**reuse**) |
| Evaluation | `services/benchmark/clip_evaluation.py`, heatmap/chapter evaluation scripts (cycle 5) | Infrastructure (**reuse**) |

Measured selection problems (§11.3):
* calls to action rank first;
* 37 % of speech clips are under 15 s, and 5 of 12 #1 clips are fragments;
* on speech, clips miss the replay peaks (lift 0.58–0.94);
* scores are compressed (0.69–0.82), so the ranker cannot tell good from bad.

**Root cause:** nothing in the system *reads* the content. Every score is a surface
statistic of words.

## 2. Architecture (incremental, on top of what exists)

```
media ─► [existing] acquisition · normalisation · Whisper (+punctuation repair) · VAD · energy · cuts · faces
              │
              ▼
      M1 Transcript document     sentences with ids, words, timestamps, speaker turns
              │
   ┌──────────┼───────────────┬────────────────────┐
   ▼          ▼               ▼                    ▼
 M2 Speakers  M3 Semantics    M4 Delivery & audio   (existing) visual: faces, cuts
 diarization  embeddings:     events: pitch, rate,
 (who speaks) topic segments, pauses, loudness,
              near-duplicates laughter/applause/music
   └──────────┴───────┬───────┴────────────────────┘
                      ▼  all stored as video-intelligence-graph layers
      M5 Editorial judge (LLM)
         a) moment mining: reads the whole transcript, proposes standalone moments
            (story, insight, explanation, Q&A, funny) as sentence-id spans, with a reason
         b) rubric evaluation: hook, payoff, context, standalone, value, ending (1–5 each),
            each with a quoted piece of evidence; flags calls to action, intros/outros, ads
      M5c Boundary snapping (existing boundary_refinement): sentence/turn edges, word gaps
                      ▼
      M6 Ranking + critic + portfolio (V2 contracts: candidate_ranking, portfolio_selection)
         judge scores ⊕ measured signals ⊕ duration fit; hard rules: payoff required,
         no calls to action or meta, no near-duplicates
                      ▼
      M7 Workspace: "why this clip" + scores; creator feedback (accept/reject/edit)
      M8 (later) audience: owner-authorised YouTube Analytics retention, platform priors
```

Principles:
* **Each new module is a graph layer with a contract**, as V2 already does. Production
  switches over only behind a flag, after an evaluation gate.
* **No silent fallbacks.** If the editorial judge is unavailable, the job still completes
  with today's selection and the UI says *"selected without the editorial judge"*.
* **Model outputs are data, never instructions.** Transcripts can contain prompt-injection
  text. The judge has no tools, uses structured outputs only, and every sentence id it
  returns is validated against the transcript.
* **Timestamps never come from the LLM.** It returns sentence ids; times come from Whisper's
  word timestamps.

## 3. Module plan

Every module ships with:
* a contract (pydantic model) and a persisted graph layer;
* unit tests on real fixtures, and a regression test for every bug found;
* metrics: duration and peak memory in the job record;
* a feature flag, defaulting to off until its evaluation gate passes.

| # | Module | Work | Reuses | Gate |
|---|---|---|---|---|
| **M0** | Evaluation set and harness (**first**) | Human labels on ≥ 20 videos (the 14 plus ≥ 6 with "most replayed" heatmaps); one-command A/B runner; blind pairwise rating sheet | benchmark tools, cycle-5 scripts | Baseline numbers recorded for the current pipeline |
| M1 | Transcript document | Sentence segmentation with ids, words, timestamps (and speaker once M2 lands); stored as a graph layer | transcript layer, punctuation repair | 100 % of sentences map to word timestamps on the eval set |
| M2 | Speaker diarization | sherpa-onnx (pyannote segmentation-3.0 + a speaker embedding, ONNX); speaker turns layer; replaces the MFCC fallback | `speaker_intelligence` contract | Speaker-change F1 ≥ 0.8 on 4 labelled interviews/podcasts; real-time factor ≤ 0.3 |
| M3 | Semantic layer | ONNX sentence embeddings (MiniLM-L6 class); embedding-based topic segmentation; near-duplicate detection (cosine + overlap) | `content_units`, dedupe code | Chapter-boundary F1 ≥ baseline + 0.15 on the 9 videos with chapters; 0 repeats |
| M4 | Delivery and audio events | Pitch range (YIN, numpy), speech rate, pauses, loudness dynamics; laughter, applause and music events (YAMNet ONNX) | `audio` evidence | Laughter/applause recall ≥ 0.8 on 20 hand-marked events |
| **M5** | Editorial judge | (a) moment mining, (b) rubric evaluation, through the Claude API; structured outputs; transcript prefix cached; sentence ids validated and snapped | `candidate_evaluation` dimensions, `boundary_refinement` | §5 acceptance criteria |
| M6 | Ranking, critic, portfolio | Combine judge and measured dimensions; hard rules; diversity across topics and speakers | `candidate_ranking`, `portfolio_selection` | §5 acceptance criteria; 0 calls to action in the top 5 |
| M7 | Workspace "why" and feedback | Show reasons and per-criterion scores; record accept/reject/edit/download as preference data | creator workspace | Browser acceptance test |
| M8 | Audience (later cycle) | Owner-authorised retention via the YouTube Analytics API; heatmap features; per-platform duration priors | — | Separate plan |

Order: M0 → M1 → M5 (prototype on transcripts alone, to find out early whether the judge
fixes selection) → M3 → M2 → M4 → M6 → M7. Evaluation gates after M5 (prototype), M3 and
M6.

## 4. Models and dependencies (what fits this laptop)

Hardware:
* Ryzen 5 5500U (6 cores, no usable GPU);
* Docker VM 3.7 GB, with a 2.3 GB measured peak today;
* heavy stages run one at a time.

The image has **onnxruntime, tokenizers and huggingface_hub**, and no torch. So
local models are ONNX: no torch, which saves about 800 MB of image and memory.

| Need | Recommendation | Size / memory (estimate, to benchmark in each module) | Licence (verify before adding) |
|---|---|---|---|
| Editorial judge (M5) | **Claude Opus 5.5** (`claude-opus-5-5`), Messages API, structured outputs, prompt caching | network; ~30–90 s per video | commercial API |
| Diarization (M2) | sherpa-onnx with pyannote segmentation-3.0 and a 3D-Speaker/WeSpeaker embedding | ~40 MB models, ~300 MB RSS | Apache-2.0 / MIT |
| Embeddings (M3) | all-MiniLM-L6-v2 or bge-small-en, ONNX int8 | 25–35 MB, ~150 MB RSS, < 5 s per video | Apache-2.0 / MIT |
| Audio events (M4) | YAMNet, ONNX | ~15 MB | Apache-2.0 |
| Prosody (M4) | numpy YIN pitch, word-timestamp rates | no model | — |
| Better ASR (option) | Whisper small.en int8 (measure WER on the 3 human-subtitled videos first) | ~460 MB; ~2–3× slower than base | MIT |

**Not recommended here:**
* **Local LLMs for editorial judgment.** A 3B model needs about 2.5 GB, which does not fit
  beside the media worker, and is far weaker at this kind of judgment.
* **Speech-emotion classifiers.** Trained on acted speech, they are unreliable on real
  videos; measured delivery features plus the judge's reading of the text are more honest.
* **CLIP-style visual semantics.** Deferred until text and audio are proven.

**Judge cost** (Anthropic list prices, cached 2026-11-03). Per million input / output
tokens: Opus 5.5 $4 / $20, Sonnet 5.5 $2 / $10, Haiku 5.5 $0.10 / $0.50.

Estimate for a 15-minute video:
* about 20k input tokens (the transcript is cached across calls) and 8k output tokens,
  thinking included;
* Opus 5.5: **about $0.25 per video**;
* the Batch API halves that, but runs asynchronously, so it is unsuited to interactive jobs.

These are *estimates*; M5 measures the real numbers. Sonnet 5.5 or Haiku 5.5 would cut the
cost by 2× or 40×. Whether that quality trade-off is acceptable is the owner's decision,
made after M0/M5 measure it.

**Privacy (owner decision):** the judge sends transcript text to Anthropic. This needs an
explicit setting and a line in the terms/UI; without it, selection falls back visibly to
the local pipeline.

## 5. Evaluation methodology and acceptance criteria

* **References are human**:
  * the owner marks up to 5 best moments per video (start/end) and rates clips 1–5 on the
    7 good-clip criteria;
  * YouTube "most replayed" heatmaps where public;
  * creator chapters for structure.
* **Blind A/B**: current pipeline against the new one on the same videos; clips shuffled,
  source hidden; pairwise preference.
* **The judge never grades itself.** LLM grading may be a secondary signal only, and from a
  different prompt and model.
* **Baseline first** (M0). Every criterion below is relative to the measured baseline as
  well as absolute.

| Criterion | Target |
|---|---|
| Calls to action, intros/outros, ads in the top 5 | **0** across the eval set |
| Pairwise human preference, new vs current | **≥ 70 %** |
| Top-3 clips rated ≥ 4/5 for standalone value and payoff | **≥ 80 %** |
| Fragment clips (under 15 s with no payoff) | **≤ 10 %** (today 37 % of clips are under 15 s) |
| Q&A clips containing the complete answer | **≥ 90 %** |
| Speech replay lift (heatmap videos) | **≥ 1.1** mean (today 0.76) |
| Near-duplicates in a video's clip set | **0** |
| Clip starts and ends on sentence or turn boundaries | **≥ 95 %** |
| Added processing time | **≤ 3 min** per 15-min video |
| Peak worker memory | **≤ 3.0 GB** (today 2.3 GB) |
| Judge unavailable | Job completes, labelled; no hidden fallback |
| Judge cost | Measured and reported per job |

## 6. Risks

| Risk | Mitigation |
|---|---|
| Small evaluation set and a single human rater: overfitting to taste | ≥ 20 videos, held-out half, pairwise blind rating; report confidence intervals |
| Transcript errors (13–17 % WER) mislead the judge | Punctuation repair; evaluate Whisper small.en; the judge sees word-level confidence |
| LLM hallucinated spans or timestamps | Sentence ids only, validated; timestamps from words; boundary refinement |
| Prompt injection via the video's speech | Transcript passed as data; no tools; structured outputs; output validated |
| Cost and latency of the API; dependency on a provider | Cached prefix; per-job cost recorded; visible degradation; effort level tuned on the eval |
| Privacy: transcripts leave the machine | Owner decision; explicit setting; documented |
| Memory: new local models in a 3.7 GB VM | ONNX only, sequential stages, memory measured per stage; raising the VM to 5 GB is an owner option |
| Model licences | Verify each licence before adding; prefer Apache/MIT |
| Unreliable YouTube downloads (403/429, no JS runtime) | Separate fix (§7); evaluation uses the cached sources |
| Scope creep ("more features") | Gates: no module ships to production without beating the baseline on §5 |

## 7. Close-out items carried from cycle 5 (reliability first)

1. **Retries re-download from YouTube.** `orchestration/recovery/artifact_reuse.py` is dead
   code; acquisition never reuses the downloaded media. The reconciler's automatic retry
   failed on HTTP 403 even though the file was on disk. Fix before M0.
2. No loudness normalisation on export (−6.8 to −30.8 LUFS).
3. Rendering is the throughput bottleneck: 82–294 s per clip; profile it.
4. yt-dlp has no JavaScript runtime, and YouTube rate limits (429).
