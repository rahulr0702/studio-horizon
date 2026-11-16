# Security Audit — Studio Horizon (ReelIQ)

Threat-model-based review, started 2026-11-12. Living document: update the
status column as findings are fixed. No certification is implied.

**Deployment assumption today:** single-operator, self-hosted. Nothing below
is safe to expose to the public internet until C1 is closed.

## Threat model (summary)

| Asset | Threat actor | Primary entry points |
|---|---|---|
| Uploaded media, transcripts, rendered clips | Other users; anonymous network callers | `/api/v1/jobs*`, `/api/v1/clips*`, `/api/v1/artifacts*` |
| Server filesystem | Anonymous API caller | `POST /api/v1/jobs` (`source_type=local`) |
| Broker / database | LAN or internet attacker | Published Redis/Postgres ports |
| Compute (CPU/GPU/FFmpeg/Whisper) | Abusive caller | Unlimited uploads and job submissions |
| Host | Malicious media file | FFmpeg / ffprobe / PyAV parsers |

## Findings

| ID | Severity | Finding | Status |
|---|---|---|---|
| C1 | Critical | **No authentication or authorisation.** Every endpoint is anonymous; any caller can list, read, edit, re-render, download, cancel or archive any project (IDOR by design). | **Fixed (B2 stages 3-4)**: every job/clip/artifact route requires a session and resolves its resource through `api/dependencies/ownership.py` (owner in the SQL WHERE clause; clips via their parent job). Foreign, missing and unclaimed IDs all return the same 404. Verified by a 16-route IDOR matrix on SQLite and PostgreSQL, plus mutation testing (breaking the check makes 26 tests fail). |
| C2 | Critical | **Arbitrary server-file read.** `POST /jobs` with `source_type=local` accepted any server path and fed it to the pipeline. | **Fixed (batch 1)** — disabled by default (`HORIZON_ALLOW_LOCAL_PATH_SUBMISSION`); when enabled, the resolved path must be inside `HORIZON_LOCAL_IMPORT_DIR` with a video extension. Regression tests: `api/tests/test_local_path_security.py`. |
| H1 | High | Redis published on `0.0.0.0:6379` with **no password**; anyone on the network could inject Celery tasks (pickle-free JSON, but still arbitrary pipeline execution) or read results. | **Fixed in compose (batch 1)** — `--requirepass`, loopback-only port. Validated with `docker compose config`; stack not yet run. |
| H2 | High | Postgres published on `0.0.0.0:5432` with default password `horizon`. | **Fixed in compose (batch 1)** — password now required, loopback-only port. |
| H3 | High | Grafana default `admin/admin`; Prometheus (with `--web.enable-lifecycle`) published on all interfaces. | **Fixed in compose (batch 1)** — password required, loopback-only. |
| H4 | High | API port published on all interfaces while unauthenticated. | **Fixed in compose (batch 1)** — `API_BIND` defaults to `127.0.0.1`. |
| H5 | High | **No rate limiting or quotas.** `HORIZON_RATE_LIMIT_RPM` exists but is unused; 2 GB uploads and unlimited submissions allow trivial compute/storage exhaustion. | Open — roadmap B3 |
| H6 | High | YouTube jobs are keyed by a URL fingerprint, so once accounts exist two users submitting the same URL would share (and overwrite) one project. | **Fixed (B2 stage 4)**: every submission gets a random id and the submitter as owner; repeats never reopen earlier projects. The source identity is kept in `content_hash`. |
| M1 | Medium | Retention/cleanup engine exists (`infrastructure/lifecycle/cleanup_engine.py`) but nothing schedules it: unbounded disk growth and indefinite media retention (privacy). | Open — roadmap B3 |
| M2 | Medium | CORS defaults to `*`. Acceptable while no cookies are used; must be an explicit origin list once cookie auth lands (and add CSRF protection). | **Fixed (B2 stage 3)**: explicit allowlist, `*` rejected; CSRF client header + Origin check on all state-changing `/api` requests. |
| M3 | Medium | `/api/v1/metrics` is unauthenticated (operational info disclosure). | **Fixed (B2 stage 3)**: admin session or `HORIZON_METRICS_TOKEN` bearer (≥32 chars). Prometheus reads it from `prometheus/metrics_token`. |
| M4 | Medium | FFmpeg/ffprobe parse untrusted media with no CPU/memory/time limits at the container level. | Open — roadmap B5 (compose `deploy.resources`, ffprobe timeouts) |
| M5 | Medium | Compose requires the operator to choose URL-safe Redis/Postgres passwords (special characters break the connection URL). | Documented in `.env.example` |
| M6 | Medium | SQLite ignored every FOREIGN KEY (enforcement never enabled), and `delete_job` failed on PostgreSQL for jobs with graph layers or exports (no cascade for those tables). | **Fixed (B2 stage 2)**: `PRAGMA foreign_keys=ON`; `delete_job` removes graph layers, exports and cache entries first. Regression tested on both engines. |
| M7 | Medium | Importing `infrastructure.database` built the default repository, which opens **and migrates** the configured database as a side effect. | **Fixed (B2 stage 2)**: the repository is loaded lazily. |
| M8 | Medium | Registration returns 409 for an existing email, so it can be used to discover registered accounts (login does not leak this). | Open: needs verification email ("check your inbox") in the pre-launch email batch. Rate limited to 5/hour per IP meanwhile. |
| M9 | Medium | Login rate limits are per API process; with N processes an attacker gets N times the budget. The database lockout (10 failures, then 15 min) is shared. Lockout can be used to lock a victim out for 15 minutes at a time. | Open: move limits to Redis (B3); consider CAPTCHA or progressive delay instead of a hard lock. |
| L2 | Low | The global HTTP error handler dropped response headers (e.g. `Retry-After`). | **Fixed (B2 stage 3)**. |
| H7 | High | Anonymous callers could make the server receive and spool an upload of any size to disk: FastAPI parses multipart bodies before dependencies run, and the size check ran after parsing. | **Fixed (B2 stage 4)**: `api/middleware/upload_guard.py` checks the session and the size before and while the body is read (401 or 413). |
| L3 | Low | A NUL byte in a job or clip ID caused an unhandled PostgreSQL error (HTTP 500). | **Fixed (B2 stage 4)**: implausible IDs get the normal 404 before any query. Found by running the whole suite on PostgreSQL. |
| I1 | Info | Usage ledger (B2 stage 5): the owner comes only from the job row; `/me/usage` takes no account parameter; events store ids, kind, quantity and time only (no titles, URLs, filenames or transcripts). Usage rows are deleted with the account (CASCADE) and kept when a project is deleted (`video_id` set NULL). | By design; tested on SQLite and PostgreSQL. |
| I2 | Info | Frontend auth (B2 stage 6): the session is only the HttpOnly cookie (no token in JS or browser storage); every API call sends the CSRF client header; private routes render nothing until `/auth/me` answers; the post-login `next` only accepts same-site `/app` paths (no backslashes, protocol-relative URLs or control characters); 5xx error text is never shown to users. Frontend route guards are UX only: ownership is still enforced by the API (C1). | Tested: `frontend/src/test` (74 tests, including mutation checks that removing the guard or the CSRF header fails 11 and 10 tests respectively) and `api/tests/test_frontend_contract.py`. |
| L4 | Low | `react-router-dom` 6.30 has published advisories: an open redirect through backslashes in `<Link>`/`navigate`, and an SSR-only deserialisation issue that doesn't apply here (no SSR). The fix is react-router 7, which is a breaking upgrade. | Mitigated: `safeNext()` rejects backslashes before calling `navigate`, and no other code passes user input to `navigate`. Upgrade is a separate task. |
| L5 | Low | The Terms page (`frontend/src/pages/Legal.jsx`) still says the build "has no accounts, authentication, or per-user isolation", which is no longer true. | Open: legal text, left for owner review. Product copy (landing, new project, footers) was corrected in stage 6. |
| H8 | High (cleanup prepared) | The real dev DB contains 26 test admin accounts. Their password is in the repo (`api/tests/conftest.py`) and they have live sessions. They leaked from mutation-test runs (PROJECT_STATUS incident). The server binds to loopback by default, so nothing is exposed now. | **Open, owner decision**: delete the leaked records (backup first), and add a test guard so pytest can never resolve the real data dir. Must be done before any non-local exposure. |
| I3 | Info | Test guard (Stage 0): tests cannot resolve real storage or a non-test database. The import-time check covers `pytest -p` plugins; a second check runs in conftest. | Done. `infrastructure/tests/test_test_guard.py` reproduces the leak path and confirms it is blocked. |
| I4 | Info | Diagnostic logs are persisted (local mode: `LOG_DIR/reeliq.log`; Celery/Compose: JSON on stdout, never a shared file) with redaction of secret-named fields, URL credentials, sensitive query parameters and cookie/authorization headers. IPs are not logged by the app. | Done. Tested, including a live run (0 secrets in 379 entries). |
| I5 | Info | `data/cookies/www.youtube.com_cookies.txt` (2972 bytes, modified 2026-05-27) is a browser-exported YouTube session for an unknown account. It is git-ignored, not in any backup made here, and **unused**: `.env` has only a commented `HORIZON_YTDLP_COOKIES_FILE` example, and the downloader refuses cookies. | Open, owner decision. Revoke the session (Google Account → Security → Your devices → sign out the browser it came from, or change that account's password), then delete the file. |
| L1 | Low | Repository root contains ad-hoc debug scripts and ~60 MB of test MP4s (excluded from the image via `.dockerignore`, but noisy). | Open — needs owner approval before any removal |

## Verified non-issues

- **SSRF:** YouTube URLs pass a strict host allowlist (`services/video_acquisition/validators/url_validator.py`).
- **Command injection:** no `shell=True` in product code; FFmpeg is invoked with argument lists.
- **Upload path traversal:** uploads are stored as `uuid4().hex + validated extension`; size is enforced while streaming.
- **Download traversal:** clip ZIP export checks every file is inside `RENDERED_DIR`; the SPA fallback checks paths stay inside `frontend/dist`.
- **Container:** runs as a non-root user; `.env` is excluded from the build context.

## Rules

Never log or commit real credentials. Rotate nothing without the owner's approval.
