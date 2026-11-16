"""Attempt history: a retry or restart never erases why a job last stopped.

Before a job is reset (user retry, or resume after a server restart), its
current outcome is appended to ``config["attempt_history"]``: final status,
the stage it stopped in, that stage's own error, the user-facing message and
the failure code. The newest ``MAX_ATTEMPTS`` entries are kept.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

MAX_ATTEMPTS = 20
HISTORY_KEY = "attempt_history"
_FAILURE_KEYS = ("failure_code", "failure_recoverable", "failure_detail")


def _iso(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.isoformat()
    return str(value)


def _stages(job: Any) -> list[dict[str, Any]]:
    try:
        stages = json.loads(job.stages_json or "[]")
    except (TypeError, ValueError):
        return []
    return [s for s in stages if isinstance(s, dict)] if isinstance(stages, list) else []


def snapshot(job: Any, config: dict[str, Any], *, reason: str) -> dict[str, Any]:
    """Describe how the job's latest attempt ended."""
    stages = _stages(job)
    stopped = next((s for s in stages if s.get("status") in ("failed", "cancelled", "running")), None)
    history = config.get(HISTORY_KEY) if isinstance(config.get(HISTORY_KEY), list) else []
    return {
        "attempt": len(history) + 1,
        "ended_status": job.status,
        "stage": (stopped or {}).get("key") or job.current_stage,
        "stage_label": (stopped or {}).get("label"),
        "stage_error": (stopped or {}).get("error"),
        "message": job.error_message,
        "failure_code": config.get("failure_code"),
        "progress": float(job.progress or 0.0),
        "ended_at": _iso(getattr(job, "updated_at", None)),
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "superseded_by": reason,
    }


def archive_attempt(job: Any, config: dict[str, Any], *, reason: str) -> dict[str, Any]:
    """Return a copy of ``config`` with the current attempt archived and the
    per-attempt failure fields cleared, ready for the next attempt."""
    updated = dict(config)
    history = list(updated.get(HISTORY_KEY) or [])
    history.append(snapshot(job, updated, reason=reason))
    updated[HISTORY_KEY] = history[-MAX_ATTEMPTS:]
    for key in _FAILURE_KEYS:
        updated.pop(key, None)
    return updated


def history_of(config: dict[str, Any]) -> list[dict[str, Any]]:
    value = config.get(HISTORY_KEY)
    return [entry for entry in value if isinstance(entry, dict)] if isinstance(value, list) else []
