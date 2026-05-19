"""
api/routers/__init__.py

API route definitions for STUDIO-Horizon.

Each router module defines endpoints for a specific resource:
  - health: Health probes (liveness, readiness, health check)
  - jobs: Job submission, status, listing, cancellation
  - clips: Clip candidate retrieval
  - artifacts: Artifact metadata and download
"""

from __future__ import annotations
