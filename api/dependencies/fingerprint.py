"""
api/dependencies/fingerprint.py

Fingerprinter dependency injection.

Provides FastAPI-compatible dependency for the media fingerprinter.
Used in job submission to generate deterministic video IDs.
"""

from __future__ import annotations

from infrastructure.fingerprint.media_fingerprinter import (
    MediaFingerprinter,
    default_fingerprinter,
)


def get_fingerprinter() -> MediaFingerprinter:
    """Dependency: inject media fingerprinter."""
    return default_fingerprinter
