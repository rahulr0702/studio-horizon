# ReelIQ by Studio Horizon

**Your videos. Smarter clips.**

ReelIQ turns a long video into short, platform-ready clips. Upload a file (or
import from YouTube), let the pipeline transcribe and analyse it, then review,
edit, and export real MP4s — with burned-in captions and vertical framing.

This repository contains the complete product: the Python media pipeline, the
FastAPI backend, and the React web app. It is a local, single-tenant prototype;
there are no accounts, payments, or hosted services.

---

## What works end to end

1. **Import** — upload MP4/MOV/M4V/WebM/MKV/AVI, or submit a YouTube URL.
2. **Process** — acquisition → normalisation → faster-whisper transcription →
   clip detection → FFmpeg rendering → export manifest.
3. **Review** — every project is persisted; refresh or restart the server and
   real job state is still there.
4. **Edit** — trim, retitle, change caption text/style/size/offset, and choose a
   crop or platform profile. Re-render produces a new MP4 from the edits.
5. **Export** — download an individual clip or a ZIP of all ready clips, with a
   `manifest.json`. The files are real H.264/AAC videos.

The dashboard, project page, and clip editor read live capabilities from the
backend, so options that are not implemented are not advertised.

---

## Requirements

| Dependency | Tested with | Notes |
|---|---|---|
| Python | 3.11.2 | 3.10+ should work |
| Node.js / npm | 24.15.0 / 11.12.1 | Node 22+ for YouTube ingest; 20+ for the frontend build |
| FFmpeg + ffprobe | 8.0.1 | Must be on `PATH` |
| Disk | ~2 GB free | Whisper model + media + renders |
| Docker | optional | Only for the Celery/Postgres stack |

The first transcription downloads the faster-whisper `base` model unless it is
already cached. Plan for that one-time network use.

---

## Quick start (local mode — recommended)

Local mode runs the pipeline in an in-process worker pool with SQLite. It needs
no Redis, Postgres, or Docker.

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

cd frontend
npm install
npm run build
cd ..

python run_api.py
```

Open <http://127.0.0.1:8000>.

### macOS / Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cd frontend
npm install
npm run build
cd ..

python run_api.py
```

FastAPI serves the built frontend and the API from the same origin. If you edit
the frontend, either rebuild (`npm run build`) or run the Vite dev server:

```bash
cd frontend
npm run dev        # http://127.0.0.1:5173, proxies /api to :8000
```

### Where data lives

By default all state stays inside the repository and is git-ignored:

```
data/reeliq/
├── horizon.db          # SQLite job/clip metadata
├── media/              # uploaded sources
├── normalized/         # pipeline-ready MP4s
├── audio/              # 16 kHz mono WAV
├── transcripts/        # transcript JSON
├── clip_candidates/    # detected clip metadata
├── rendered_clips/     # edited/final MP4s
├── exports/            # ZIP export staging
└── thumbnails/
```

To move storage or use a different database, create `.env.local` (loaded
automatically; the production-style `.env` is intentionally not loaded):

```dotenv
HORIZON_STORAGE_BASE=C:/ReelIQData
HORIZON_DATABASE_URL=sqlite:///C:/ReelIQData/horizon.db
HORIZON_LOCAL_JOB_CONCURRENCY=1
```

Local mode defaults to concurrency 1 because a single faster-whisper model
instance is not documented as thread-safe. Raise it only after adding model
pooling.

---

## Processing modes

### Local (default)

```dotenv
HORIZON_TASK_MODE=local
```

- Runs stages sequentially in a bounded thread pool inside the API process.
- Persists stage state, progress, errors, and outputs to SQLite.
- Jobs that were genuinely dispatched are resumed after a server restart when
  their source file is still available.
- Best for a single operator on one machine.

### Celery + Redis + Postgres

```dotenv
HORIZON_TASK_MODE=celery
HORIZON_DATABASE_URL=postgresql://horizon:horizon@localhost:5432/studiohorizon
HORIZON_CELERY_BROKER_URL=redis://localhost:6379/0
HORIZON_CELERY_RESULT_BACKEND=redis://localhost:6379/1
HORIZON_STORAGE_BASE=/data
```

Start the API and at least one worker:

```bash
python run_api.py
python worker_main.py --concurrency 2 --loglevel INFO
```

Celery mode routes each stage to its own queue (`horizon.acquisition`,
`horizon.normalization`, `horizon.transcription`, `horizon.clip_detection`,
`horizon.rendering`, `horizon.export`). A worker started without `--queues`
consumes the default queue list; see `worker_main.py` for the exact routing.

### Docker Compose

The Compose stack adds Redis, Postgres, Prometheus, and Grafana. The image
builds the React app in a Node stage and copies `frontend/dist` into the image,
so no local frontend build is required for Compose.

```bash
docker compose up -d --build
# API + web app: http://localhost:8000
# Prometheus:    http://localhost:9090
# Grafana:       http://localhost:3000
```

Set `POSTGRES_PASSWORD` and `GRAFANA_PASSWORD` in your environment before
exposing anything. Compose mode has not been exercised in this environment
because the Docker daemon was unavailable; local mode is the verified path.

---

## Configuration

All settings are environment variables with safe defaults. The most useful:

| Variable | Default | Purpose |
|---|---|---|
| `HORIZON_TASK_MODE` | `local` | `local` or `celery` |
| `HORIZON_STORAGE_BASE` | `./data/reeliq` | Media, DB, render root |
| `HORIZON_DATABASE_URL` | SQLite in storage base | SQLAlchemy URL |
| `HORIZON_API_HOST` / `HORIZON_API_PORT` | `127.0.0.1` / `8000` | Bind address (Compose overrides to `0.0.0.0` inside the container) |
| `HORIZON_API_MAX_UPLOAD_SIZE_MB` | `1024` | Upload limit |
| `HORIZON_LOCAL_JOB_CONCURRENCY` | `1` | Local worker threads |
| `HORIZON_DEFAULT_CLIP_COUNT` | `5` | Default clips per project |
| `HORIZON_MAX_CLIP_COUNT` | `10` | Maximum clips per project |
| `HORIZON_PRODUCT_MIN_CLIP_SECONDS` | `5` | Minimum clip length |
| `HORIZON_PRODUCT_MAX_CLIP_SECONDS` | `60` | Maximum clip length |
| `HORIZON_MAX_VIDEO_DURATION_SECONDS` | `10800` | Source duration cap |
| `HORIZON_V2_SELECTION_ENABLED` | `false` | Opt-in V2 production decision chain |
| `HORIZON_V2_LEGACY_FALLBACK_ENABLED` | `true` | Observable legacy fallback on V2 failure |
| `HORIZON_V2_USE_ROUTING` | `true` | Use content routing to choose the ranking policy |
| `HORIZON_V2_MAX_OVERLAP_RATIO` | `0.3` | Final V2 overlap limit |
| `HORIZON_V2_MAX_DUPLICATE_TOPIC` | `2` | Per-topic selection limit |
| `HORIZON_V2_MAX_DUPLICATE_SPEAKER` | `2` | Per-speaker selection limit |
| `HORIZON_V2_MAX_DUPLICATE_STORY_PHASE` | `2` | Per-story-phase selection limit |
| `HORIZON_V2_MIN_GAP_SECONDS` | `0.0` | Optional gap between selected clips |
| `HORIZON_V2_MAX_CANDIDATES_TOTAL` | `100` | Candidate pool cost cap |
| `HORIZON_V2_MAX_CANDIDATES_PER_STRATEGY` | `20` | Per-strategy cost cap |
| `HORIZON_V2_MAX_REFINEMENT_EXTENSION_SECONDS` | `3.0` | Refinement extension cap |
| `HORIZON_V2_MAX_SENTENCE_EXTENSION_SECONDS` | `8.0` | Complete the sentence containing an original boundary |
| `HORIZON_LLM_API_KEY` / `_BASE_URL` / `_MODEL` | empty | Optional semantic direction |
| `HORIZON_TELEMETRY_ENABLED` | `true` | Prometheus/OTEL plumbing |
| `HORIZON_OTEL_SERVICE_NAME` | `reeliq` | Telemetry service name |

Without LLM credentials, natural-language direction uses deterministic
transcript keyword matching and the UI says so. It is not semantic
understanding.

V2 selection is opt-in. When enabled, production clip records are derived
from persisted candidate generation, evaluation, ranking, portfolio
selection, and boundary refinement layers. A `decision_trace` graph layer
links each production clip back to those decisions and to its render output.
If V2 fails and fallback is enabled, the result and job config report the
failure stage/code and the legacy detector produces the clips. V2 is not
claimed to be production-ready until human relevance review is complete.

---

## API surface

All routes are under `/api/v1`.

| Method | Route | Purpose |
|---|---|---|
| `POST` | `/jobs/upload` | Multipart upload + start processing |
| `POST` | `/jobs` | Submit YouTube URL or local path |
| `GET` | `/jobs` | List projects (`include_archived=true` optional) |
| `GET` | `/jobs/{id}` | Live status, stages, progress, clip summary |
| `GET` | `/jobs/{id}/source` | Source preview (HTTP Range) |
| `GET` | `/jobs/{id}/thumbnail` | Source thumbnail |
| `GET` | `/jobs/{id}/transcript` | Transcript segments |
| `GET` | `/jobs/{id}/download` | ZIP of ready clips + manifest |
| `POST` | `/jobs/{id}/retry` | Retry a failed/cancelled job |
| `DELETE` | `/jobs/{id}` | Cancel an active job |
| `POST` | `/jobs/{id}/archive` | Hide a finished project (non-destructive) |
| `POST` | `/jobs/{id}/unarchive` | Restore an archived project |
| `GET` | `/jobs/{id}/clips` | Clips for a project |
| `GET` | `/clips/{id}` | Clip detail |
| `PATCH` | `/clips/{id}` | Edit trim, title, captions, profile |
| `POST` | `/clips/{id}/render` | Re-render from current edits |
| `GET` | `/clips/{id}/media` | Preview rendered MP4 (HTTP Range) |
| `GET` | `/clips/{id}/download` | Download rendered MP4 |
| `GET` | `/capabilities` | Implemented profiles/styles/limits |
| `GET` | `/health` | Health and runtime summary |

Interactive docs: <http://127.0.0.1:8000/api/docs>.

---

## Tests

```bash
.\.venv\Scripts\python.exe -m pytest -q
```

Tests are isolated by the root `conftest.py`: they use a temporary storage
directory and SQLite database, force Celery mode with an in-memory broker, and
suppress real pipeline dispatch. They never touch `data/reeliq` or download
external media.

Frontend production build check:

```bash
cd frontend
npm run build
```

---

## Architecture

```
api/                     FastAPI app, routers, schemas, services, tests
frontend/                React 18 + Vite single-page app
infrastructure/          Config, SQLAlchemy models/repository, job tracker,
                         storage, cache, observability
orchestration/           Celery app, queues, local pipeline runner, tasks
services/
  video_acquisition/     URL validation, yt-dlp, ffprobe, normalisation
  transcription_engine/  faster-whisper, transcript caching
  clip_detection_engine/ Candidate scoring and selection
  video_rendering_engine/FFmpeg composition, captions, platform profiles
  export_engine/         Artifact export and manifests
docker/                  Multi-stage image (frontend + Python)
```

The local runner and the Celery tasks call the same stage functions, so local
mode is not a mock or a separate simplified implementation.

---

## Honest limitations

- **No authentication or multi-tenancy.** Anyone who can reach the server can
  view, edit, archive, or download every project. Do not expose it to the
  public internet as-is.
- **Single-tenant local storage.** Uploads and renders live on the host; there
  is no object storage or per-user isolation.
- **Direction is keyword-based by default.** LLM configuration is optional; the
  product does not pretend to understand semantics without it.
- **YouTube imports depend on yt-dlp and the source.** The runtime also needs
  `yt-dlp-ejs` (installed by `yt-dlp[default]`) and Node.js 22+ or Deno on
  `PATH` for YouTube's JavaScript challenges. ReelIQ does not use cookies or
  account credentials and does not bypass access controls. Private,
  age-restricted, region-locked, or removed videos fail honestly. HTTP 403
  access denial is never retried automatically. Downloading may be subject to
  the source platform's terms.
- **CPU rendering.** Clips render with FFmpeg on the host; long sources and
  multiple clips take time. Local concurrency is 1 by default.
- **First-run model download.** faster-whisper needs the `base` model; without
  network access the transcription stage fails with a clear error.
- **No payments, teams, scheduling, or publishing integrations.** Export is a
  download; ReelIQ does not post to social platforms.
- **Compose stack unverified here.** The Docker daemon was unavailable, so the
  Compose path is documented but not runtime-tested in this environment.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| UI shows a blank page / 404 | Build the frontend (`cd frontend && npm run build`) and restart the API |
| `ffmpeg` not found | Install FFmpeg and ensure `ffmpeg`/`ffprobe` are on `PATH` |
| YouTube import says the runtime is incomplete | Install Node.js 22+ (or Deno), keep `yt-dlp[default]` current, and restart the API so the capability check reruns |
| Transcription fails on first run | Allow the Whisper `base` model download, or pre-populate the cache |
| Port 8000 in use | `python run_api.py --port 8001` |
| Job stuck after a crash | Restart the server; dispatched local jobs resume if the source exists |
| Docker build fails | Confirm Docker Desktop is running and the daemon is reachable |

---

ReelIQ is part of the Studio Horizon media tooling family.
