# Implementation Roadmap — Studio Horizon

Ordered by risk to the product. Each batch: focused change → regression tests
→ full suite → doc update. Status: ✅ done · 🔜 next · ⏳ planned.

## Product quality track (Phase 1, updated 2026-11-14)

| # | Item | State |
|---|---|---|
| 1 | Vocals lost behind VAD; speech/vocals/instrumental labelling | done, real-media tested |
| 2 | Sentence-aligned candidates, no fixed durations, duplicate removal | done, real-media tested |
| 3 | Measured evidence ranking (shots, loudness, dead air, chorus) | done, real-media tested (loudness reasons re-fixed in cycle 4: power averages, verified against ffmpeg LUFS) |
| 4 | V2 candidate-ID overflow | fixed; V2 stays opt-in (worse on evidence) |
| 5 | Fit-with-blur framing for content a crop would destroy | done, real render checked |
| 6 | Caption document + project/clip style scopes | done: engine, 3 presets, scopes, OFL fonts, API; real export verified |
| 7 | Face/subject tracking | MediaPipe chosen; measured (85% detection on talking head, +92 MiB), crop-space bug fixed; integration into the worker image next |
| 8 | Whisper base vs small | base kept: small 2.5x slower at 4 workers and lost sentence punctuation on real speech |
| 9 | Creator Workspace | caption editor browser-verified (30 defects, 26 fixed); workspace designed in `docs/design/CREATOR_WORKSPACE.md` (phases W1-W5) |
| 10 | UI redesign (theme engine, accent colours) on the real routes | = workspace phase W1 (design system), next |
| 11 | Benchmark videos per category | 6 real videos benchmarked (`docs/VIDEO_INTELLIGENCE_EVALUATION.md`); podcast/interview/lecture/screen/multi-speaker missing |
| 12 | Export quality gate | done: rejects broken exports, warns on boundaries/safe zone/black/frozen |
| 13 | Clip evaluation framework | done: 13 dimensions, human-only ones unrated, reference matching |
| 14 | Intelligence improvements | prioritised list in the evaluation doc: face crop, lyric redundancy, pronoun guard, topic segmentation, category detection |

## Top blockers (assessment 2026-11-12)

1. **No accounts / data isolation** — the product cannot be offered to more than one person (SECURITY_AUDIT C1, H6).
2. **Arbitrary server-file read via API** — ✅ fixed in B1.
3. **Exposed infrastructure with default credentials** — ✅ fixed in B1 (compose).
4. **Editorial quality unproven** — V2 selection is opt-in and validated on one fixture; zero-duration words drop caption text (e.g. a leading "I").
5. **No abuse controls or retention** — no rate limits/quotas; cleanup engine never scheduled.

## Batches

| # | Batch | Status |
|---|---|---|
| B1 | Close server-path read (C2); bind all compose ports to loopback; require Postgres/Redis/Grafana secrets; Redis auth | ✅ |
| B2 | **Accounts & ownership.** `users` + `sessions` tables (additive migration), Argon2/bcrypt hashing, HttpOnly SameSite session cookie, `/api/v1/auth/{register,login,logout,me}`, `current_user` dependency on every job/clip/artifact route, `owner_id` on `media_jobs` with owner-scoped queries (404 for foreign IDs), per-owner YouTube job identity, CORS origin list + CSRF header check, login/register pages and route guard in the SPA, IDOR test matrix | 🔜 |
| B3 | Abuse & retention: per-user rate limit and concurrent-job/storage quota; scheduled retention cleanup (Celery beat / local timer); account + project hard delete | ⏳ |
| B4 | Caption correctness: give zero-duration words an interpolated span from neighbours (flagged as estimated, never silently dropped); regression test for the leading-"I" case | ⏳ |
| B5 | Rendering robustness: ffprobe/FFmpeg timeouts, container resource limits, 16:9 and 1:1 verification on real media, loudness normalisation check | ⏳ |
| B6 | Evaluation harness (framework + 6-video benchmark done in Phase 1 cycle 4, see docs/VIDEO_INTELLIGENCE_EVALUATION.md; remaining): ≥6 permitted fixtures (podcast, interview, multi-speaker, music bed, noisy, no-speech), automated metrics (boundary on word edges, sentence completeness, overlap, caption WER vs transcript, decode integrity) + human-review sheet. Gate for turning V2 on by default | ⏳ |
| B7 | Migrations: adopt Alembic with a baseline matching the current schema; keep the additive migrator only as a bridge | ⏳ |
| B8 | Docker end-to-end: `docker compose up`, worker consumes, one real job to download; document results | ⏳ |
| B9 | Frontend polish & Playwright journeys (register → upload → progress → edit → download), mobile/a11y pass | ⏳ |
| B10 | Competitive analysis (public sources only) and release checklist | ⏳ |

## Explicitly deferred

Billing/payments (no fake integrations), multilingual claims, speaker
diarization claims, and public deployment — all wait for evidence or the
owner's approval.
