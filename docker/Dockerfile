# syntax=docker/dockerfile:1
#
# STUDIO-Horizon — Production Dockerfile
#
# Multi-stage build:
#   builder  — installs system build deps + wheels Python dependencies
#   runner   — minimal runtime image with ffmpeg, PostgreSQL client, and app
#
# The same image serves both the FastAPI API server and Celery workers;
# the container command determines the role (default: API server).
#
# Usage:
#   docker build -t studio-horizon:latest -f docker/Dockerfile .
#   docker run studio-horizon:latest                           # API server
#   docker run studio-horizon:latest python worker_main.py     # Celery worker
#
# Build args:
#   PYTHON_VERSION=3.11
#   APP_USER=horizon
#   APP_USER_UID=1001
#   APP_HOME=/app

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

# Copy pre-built wheels from builder stage
COPY --from=builder /wheels /wheels
RUN pip install --no-cache-dir /wheels/* && rm -rf /wheels

# Create non-root user
RUN addgroup --system --gid ${APP_USER_UID} ${APP_USER} \
    && adduser --system --uid ${APP_USER_UID} --gid ${APP_USER_UID} ${APP_USER}

# Copy application code
COPY . ${APP_HOME}
WORKDIR ${APP_HOME}

# Ensure canonical storage directories exist and are writable
RUN mkdir -p /data/media /data/normalized /data/audio /data/transcripts \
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
