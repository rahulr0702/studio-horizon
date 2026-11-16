# syntax=docker/dockerfile:1
#
# ReelIQ by Studio Horizon — Production Dockerfile
#
# Multi-stage build:
#   frontend-builder — builds the React/Vite web app
#   builder          — installs system build deps + wheels Python dependencies
#   runner           — minimal runtime image with ffmpeg, PostgreSQL client, and app
#
# The same image serves both the FastAPI API server and Celery workers;
# the container command determines the role (default: API server).
#
# Usage:
#   docker build -t reeliq:latest -f docker/Dockerfile .
#   docker run reeliq:latest                           # API server + web app
#   docker run reeliq:latest python worker_main.py     # Celery worker
#
# Build args:
#   PYTHON_VERSION=3.11
#   APP_USER=horizon
#   APP_USER_UID=1001
#   APP_HOME=/app

# ── Frontend build stage ────────────────────────────────────────────────────

FROM node:22-slim AS frontend-builder

WORKDIR /frontend

COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund

COPY frontend/ ./
RUN npm run build

FROM python:3.11-slim AS builder

ARG PYTHON_VERSION=3.11
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

# Install build-time system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies into wheels directory
COPY requirements.txt /tmp/requirements.txt
RUN pip wheel \
    --no-cache-dir \
    --no-deps \
    --wheel-dir /wheels \
    -r /tmp/requirements.txt

# Optional face-aware framing (MediaPipe). Off by default: the image is
# unchanged unless built with --build-arg INSTALL_VISION=true.
ARG INSTALL_VISION=false
COPY requirements-vision.txt /tmp/requirements-vision.txt
RUN if [ "$INSTALL_VISION" = "true" ]; then \
        pip wheel --no-cache-dir --no-deps --wheel-dir /wheels -r /tmp/requirements-vision.txt; \
    fi

# ── Runtime stage ───────────────────────────────────────────────────────────

FROM python:3.11-slim AS runner

ARG APP_USER=horizon
ARG APP_USER_UID=1001
ARG APP_HOME=/app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    APP_HOME=${APP_HOME}

# Install runtime system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libpq5 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# MediaPipe loads EGL/GLES even for CPU inference (cycle 5: without them every
# face analysis failed with "libEGL.so.1: cannot open shared object file").
ARG INSTALL_VISION=false
RUN if [ "$INSTALL_VISION" = "true" ]; then \
        apt-get update && apt-get install -y --no-install-recommends libegl1 libgles2 \
        && rm -rf /var/lib/apt/lists/*; \
    fi

# Copy pre-built wheels from builder stage
COPY --from=builder /wheels /wheels
RUN pip install --no-cache-dir /wheels/* && rm -rf /wheels

# Node.js is required at runtime by yt-dlp's JavaScript challenge solver.
# The frontend builder already uses an official Node 22 image, so reuse its
# binary instead of adding a second package repository to the runtime image.
COPY --from=frontend-builder /usr/local/bin/node /usr/local/bin/node

# Create non-root user with a real, writable home. `adduser --system` alone
# sets HOME=/nonexistent; libraries that cache under ~ (Hugging Face / hf_xet,
# yt-dlp) then fail with "Permission denied".
RUN addgroup --system --gid ${APP_USER_UID} ${APP_USER} \
    && adduser --system --uid ${APP_USER_UID} --gid ${APP_USER_UID} \
       --home /home/${APP_USER} ${APP_USER} \
    && mkdir -p /home/${APP_USER} \
    && chown ${APP_USER}:${APP_USER} /home/${APP_USER}

# Copy application code
COPY . ${APP_HOME}
# Built web app is served by FastAPI at the same origin.
COPY --from=frontend-builder /frontend/dist ${APP_HOME}/frontend/dist
WORKDIR ${APP_HOME}

# Ensure canonical storage directories exist and are writable
# /data/models holds the Whisper model and the Hugging Face cache (HF_HOME);
# Compose points HORIZON_WHISPER_MODEL_CACHE and HF_HOME there.
RUN mkdir -p /data/media /data/normalized /data/audio /data/transcripts \
    /data/models /data/models/hf \
    /data/clip_candidates /data/rendered_clips /data/exports \
    /data/thumbnails /data/temp /data/logs /data/metadata \
    && chown -R ${APP_USER}:${APP_USER} ${APP_HOME} /data

# Switch to non-root user
USER ${APP_USER}

# Health check: liveness probe against API health endpoint
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; exit(0 if urllib.request.urlopen('http://localhost:8000/api/v1/health/live').status == 200 else 1)"

# Default command: FastAPI server
CMD ["python", "run_api.py"]
