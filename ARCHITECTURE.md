# Architecture — Studio Horizon (product name: ReelIQ)

Concise map of the system as it exists on 2026-11-12. Detailed design history
lives in `PHASE4B_V2_PRODUCTION_INTEGRATION.md`, `PHASE5_SPEECH_AWARE_REFINEMENT.md`
and `docs/phase4a_decision_traceability.md`.

## Runtime topology

```
Browser (React SPA, served by the API from frontend/dist)
   │  /api/v1/*
   ▼
FastAPI  (api/)  ──► SQLite (dev) / PostgreSQL (compose)   infrastructure/database
   │
   ├─ TASK_MODE=local  → in-process worker pool   orchestration/local_pipeline.py
   └─ TASK_MODE=celery → Redis broker → Celery workers   orchestration/tasks/*
                                   │
                                   ▼
                       services/* (pipeline engines) + FFmpeg + Whisper
                                   │
                                   ▼
                       HORIZON_STORAGE_BASE (media, audio, transcripts, VIG, renders)
```

## Pipeline stages (`orchestration/local_pipeline.py: STAGES`)

| Stage | Task module | Main engines |
|---|---|---|
| acquisition | `tasks/acquisition.py` | `services/video_acquisition` (yt-dlp with host allowlist, ffprobe validation) |
| normalization | `tasks/normalization.py` | FFmpeg normalise + audio extract |
| transcription | `tasks/transcription.py` | `services/transcription_engine` (Whisper, word timestamps; diarization **unverified**) |
| intelligence | `tasks/intelligence.py` | audio energy, Silero VAD, silence, scenes → `services/video_intelligence_graph` (VIG) |
| clip_detection | `tasks/clip_detection.py` | Legacy: `services/clip_detection_engine`. **V2 (opt-in, `HORIZON_V2_SELECTION_ENABLED`)**: `orchestration/v2_production.py` → candidate_generation → candidate_evaluation → candidate_ranking → portfolio_selection → boundary_refinement |
| rendering | `tasks/rendering.py` | `services/video_rendering_engine` (crop/reframe, word-timed captions, H.264/AAC) |
| export | `tasks/export.py` | packaging; ZIP download is built on request by `api/routers/jobs.py` |

Celery mode chains stages with `orchestration/tasks/dispatch.py`; cancellation
is enforced by guards checked at stage boundaries
(`orchestration/tests/test_cancellation_guards.py`).

## API surface (`api/routers`)

`jobs` (submit, upload, list, status, source/thumbnail/transcript, ZIP
download, retry, archive, cancel) · `clips` (list, get, patch edits,
re-render, stream, download) · `artifacts` · `capabilities` · `health`
(live/ready) · `metrics` (admin or bearer token) · `auth` (register, login,
logout, me, password, sessions/revoke-others). OpenAPI at `/api/docs`.

Auth: HttpOnly `SameSite=Lax` session cookie (`__Host-` and `Secure` in
production) → `user_sessions` (hashed tokens). `api/services/auth_service.py`
checks in-memory rate limits, then reserves a slot on the bounded scrypt pool
(HTTP 503 when full), then checks the DB lockout, then hashes. CSRF and CORS
live in `api/security.py`. Every job/clip/artifact route depends on
`get_owned_job` / `get_owned_clip` (`api/dependencies/ownership.py`), which
query with `owner_id = current user`. Clips are resolved through their
parent job. Lists and counts use `list_jobs_for_owner` / `count_jobs_for_owner`.
Uploads pass through `UploadGuardMiddleware` (auth and size checked before the
body is parsed). Each submission creates a new project with a random id.

## Data model (`infrastructure/database/models.py`)

`media_jobs` (PK `video_id`) ← `artifact_records`, `clip_candidate_records`,
`export_records`, `cache_entries`, `graph_layer_records` (all FK `video_id`).

Accounts (B2): `users` ← `user_sessions` (CASCADE), `usage_events` (CASCADE);
`media_jobs.owner_id` → `users.id` (RESTRICT, NULL = unclaimed legacy
project; index `ix_media_jobs_owner_created`). `usage_events.video_id` →
`media_jobs` (SET NULL, so deleting a project keeps quota history). Foreign
keys are enforced on SQLite and PostgreSQL.

Schema changes use an in-house **additive-only**, idempotent migrator
(`init_db` → `create_all` + `_migrate_sqlite` / `_migrate_postgres`) run at
startup. PostgreSQL migrations run under an advisory lock in one
transaction. Existing SQLite databases are snapshotted first
(`infrastructure/database/backup.py`). Runbook: `docs/DATABASE_BACKUP.md`.
There is no Alembic history yet (roadmap B7).

## Usage ledger (`infrastructure/usage.py`, B2 stage 5)

Records usage only; no limits are enforced. Rows in `usage_events`:

| kind | unit | written when (same DB transaction as the outcome) | idempotency key |
|---|---|---|---|
| `job_completed` | job (1) | job status set to `completed` (`update_job_status` / `update_job`) | `job_completed:<video_id>` |
| `source_seconds_processed` | second | with `job_completed`, only if ffprobe duration is finite and in (0, 86400] | `source_seconds_processed:<video_id>` |
| `clip_rendered` | clip (1) | clip `render_status` set to `ready` with an output file (`update_clip`) | `clip_rendered:<clip_id>:v<edit_count>:<profile>` |
| `upload_bytes` | byte | accepted upload stored and turned into a project | `upload_bytes:<video_id>` |

The owner is always `media_jobs.owner_id` (unowned legacy jobs record
nothing). Duplicates are blocked by the unique `idempotency_key` plus
`INSERT ... ON CONFLICT DO NOTHING` (SQLite and PostgreSQL). `period` is the
UTC calendar month. ZIP downloads and failed or cancelled work are not
recorded. `GET /api/v1/me/usage` (signed in, no account parameter) returns
`plan` {key, name, limits_enforced: false, limits_confirmed},
`period` {type, timezone, key, start, end}, and `current_period` / `all_time`,
each holding all four kinds as {quantity, unit, event_count}, plus
`generated_at` and `notes`.

## Frontend (`frontend/`, React 18 + Vite + react-router)

Public: `/` Landing · `/legal/:section` · `/login` · `/signup`.
Private (behind `RequireAuth`): `/app` Dashboard · `/app/new` ·
`/app/projects/:videoId` · `/app/projects/:videoId/clips/:clipId` (editor) ·
`/app/settings` (runtime) · `/app/account` (account and usage).
API client: `frontend/src/lib/api.js`. Auth state: `frontend/src/lib/auth.jsx`.

### Authentication in the frontend (B2 stage 6)

- **Session**: only the backend's HttpOnly cookie. The frontend never reads,
  stores or sends a token itself (nothing in localStorage, sessionStorage or
  JS-visible cookies). Requests use `credentials: "same-origin"`; in dev the
  Vite proxy keeps `/api` same-origin.
- **AuthProvider** (`lib/auth.jsx`) is the single source of truth. On load
  it calls `GET /api/v1/auth/me`: 200 means signed in, 401 means signed out,
  and anything else means `unavailable` (a retry screen; the user is not
  treated as signed out). `login`, `register` and `logout` update it from the
  server's answer.
- **Expiry**: `api.js` reports any 401 from a signed-in endpoint
  (`onUnauthorized`). The provider switches to signed-out with reason
  `expired`, and the guard sends the user to `/login?next=<current page>`.
  Requests are never retried automatically. 401s from login, register,
  password change and `/auth/me` are not treated as expiry.
- **CSRF**: `request()` always adds `X-ReelIQ-Client: web`, after any
  caller-supplied headers so it cannot be dropped; the upload XHR sets it
  too. This matches `api/security.py`.
- **Route guards**:
  - `RequireAuth` wraps every `/app` route and renders only a loading state
    until `/auth/me` answers, so no private data flashes.
  - `PublicOnly` wraps `/login` and `/signup` and forwards a signed-in
    visitor to their destination.
  - `safeNext()` only allows same-site `/app…` paths. It rejects absolute,
    protocol-relative, backslash and control-character values, and the auth
    pages themselves, so there are no open redirects and no loops.
  - After an explicit logout the user goes to `/login` with no `next`.
- **Errors**:
  - `extractDetail` reads the backend envelope `{"error": {"message",
    "details"}}`. Before this stage it only read FastAPI's default `detail`,
    so every error appeared as "Request failed (N)".
  - `describeError` maps 0/401/403 (CSRF)/404/413/429/503 to plain messages
    (with `Retry-After`) and never shows 5xx text.
- **Signup validation** mirrors `validate_password_policy` (10–128
  characters, at least 4 distinct characters, must not contain the email's
  local part) in `lib/validation.js`. The common-password list stays
  server-side, and its message is shown as returned.
- **Account page** (`pages/Account.jsx`):
  - Shows email, plan and member-since from `/auth/me`, plus a sign-out
    button.
  - Shows `GET /api/v1/me/usage`: plan name and key, the UTC calendar month,
    this month and all time for the four kinds, and the server's notes.
  - Seconds and bytes are formatted for reading. The exact value stays in
    `<data value>` and `title`.
  - States: loading, error with retry, and an empty state when nothing has
    been recorded. A "limits are not enforced" note is always shown while
    `limits_enforced` is false.
- **Tests**:
  - `npm test` runs Vitest with jsdom through `scripts/test.mjs` (a Windows
    drive-letter workaround). The suites are `src/test/*.test.*` and run
    against `src/test/fakeServer.js`, which follows the real contract.
  - `api/tests/test_frontend_contract.py` validates the JSON fixtures against
    the real response models and the live endpoint shapes.

## Test isolation (Stage 0)

Under pytest, `infrastructure/test_guard.py` makes real data unreachable.

- **Checks at import** (`infrastructure/config.py`, transcription,
  acquisition and clip-detection configs):
  - storage must be inside the OS temp dir and outside the repo `data/`;
  - a SQLite database must be in temp (or in memory);
  - any other database must equal `HORIZON_TEST_DATABASE_URL` or
    `HORIZON_TEST_POSTGRES_URL`.

  Otherwise `RealDataAccessError` is raised before anything is opened.
- **Second check:** the root `conftest.py` `pytest_configure` aborts unless
  the live config is the run's own temp dir.
- **Never** load project modules through `pytest -p`.

## Local queue, cancel, retry (Stage 0)

- **Coordinator** (`orchestration/local_pipeline.py`):
  - keeps a FIFO of waiting jobs and a set of running jobs;
  - `queue_state()` → waiting (1-based position, jobs ahead), running, or
    stopping (cancelled while its stage finishes).
- **Cancel:** a waiting future is cancelled and dropped; a running job stops
  at its next stage checkpoint.
- **Retry:** `retry_job()` calls `preflight()` first and only then resets
  the row. The previous outcome is appended to `config.attempt_history`
  (`orchestration/job_history.py`, newest 20). Reasons map to accurate
  409/422/503 messages.
- **Restart recovery** resumes only dispatched, owned jobs younger than
  `HORIZON_RECOVERY_MAX_AGE_HOURS`.

## Celery queues and delivery (Compose verification, 2026-11-13)

- **Queues:** every stage queue is bound to the `horizon.default` direct
  exchange with its **own** routing key (its name). Bare `Queue(name)` had
  bound all of them under one shared key: a publish to that exchange with a
  stage key was dropped, and one with the shared key reached every queue.
  Routed tasks were measured arriving once even before the fix (Celery 5.7
  publishes them via the default exchange).
- **Visibility timeout** = `HORIZON_CELERY_TIME_LIMIT` + 600 s, set as
  `broker_transport_options`. It must outlast the longest task, or Redis hands
  a still-running task to a second worker.
  - **Trade-off:** after a worker is killed, its unacknowledged task is only
    redelivered when the timeout expires. With the defaults (3,900 s hard
    limit) that is up to **4,500 s = 75 minutes**.
  - The app refuses to start without a hard limit, or with a soft limit that
    is not below the hard limit.
- **Worker health check** (`docker-compose.yml`):
  `celery inspect ping -d celery@$HOSTNAME`, requiring that node's `OK`. The
  image's default check calls the API over HTTP and always failed for the
  worker.
- **PostgreSQL driver:** `postgresql://` URLs are pinned to psycopg2
  (`normalize_database_url`), and SQLAlchemy is held below 2.1, whose default
  driver is psycopg 3.

## Diagnostic logs

- **Local mode (one process):** `LOG_DIR/reeliq.log`, JSON lines, 10 MB × 5
  rotations, plus a WARNING+ console handler. Disable with
  `HORIZON_LOG_FILE=false`.
- **Celery mode (Compose API and worker pool):** the same JSON lines go to
  stdout and stderr, never a shared file. Docker's `json-file` driver
  rotates them per container (10m × 3).
  - In the worker, Celery's own handlers (installed before the pool forks)
    are switched to JSON in `after_setup_logger` and
    `after_setup_task_logger`.
- **Setup:** `infrastructure/observability/log_setup.py`, called from API
  startup.
- **Redaction:** fields named like password/token/cookie/key, URL
  credentials, sensitive query parameters and cookie/authorization headers.
- **Console:** WARNING+ only.

## Caption timing for edited text

`build_word_timed_caption_events(..., edited_text=...)` aligns edited words
to transcript words with `difflib`:
- equal words and 1:1 corrections keep their exact timestamps;
- splits, merges and inserts are timed inside the real span they replace,
  or the real pause they sit in;
- deletions are dropped;
- under 50% *unchanged* words counts as a rewrite: no word timing, with a
  warning. One-to-one replacements are timed but do not count as matches, so
  a same-length rewrite falls back.

Counts of exact and interpolated words are reported.

## Configuration

All settings are `HORIZON_*` env vars read by `infrastructure/config.py`
(`.env.local` is loaded if present). Compose-level secrets
(`POSTGRES_PASSWORD`, `REDIS_PASSWORD`, `GRAFANA_PASSWORD`) are required.
