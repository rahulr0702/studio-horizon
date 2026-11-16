"""Subscription plan definitions (no billing).

Plans are configuration, not database rows: a user row stores only a plan
key. Limits are recorded and reported in B2; enforcement arrives in B3.

**Every limit below is an UNCONFIRMED PLACEHOLDER** (``confirmed=False``)
pending the owner's pricing decision for the Indian market. No INR prices
live in code until a payment integration exists.

Operators can override limits without code changes::

    HORIZON_PLAN_OVERRIDES='{"free": {"monthly_processing_minutes": 90}}'

Overrides are validated strictly: unknown plans, unknown fields, wrong types
or non-positive values fail loudly at startup instead of being ignored.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, fields, replace
from datetime import datetime, timezone

FREE = "free"
STARTER = "starter"
PRO = "pro"
PLAN_KEYS: tuple[str, ...] = (FREE, STARTER, PRO)
DEFAULT_PLAN = FREE


@dataclass(frozen=True)
class PlanLimits:
    key: str
    display_name: str
    # Source-video minutes successfully processed per usage period.
    monthly_processing_minutes: int
    # Longest single source video accepted.
    max_source_minutes: int
    # Largest upload accepted (still capped by HORIZON_API_MAX_UPLOAD_SIZE_MB).
    max_upload_mb: int
    max_concurrent_jobs: int
    # Upper bound on clips per project (still capped by HORIZON_MAX_CLIP_COUNT).
    max_clips_per_job: int
    # Days before a project's media is eligible for retention cleanup.
    retention_days: int
    # False until the owner signs off on these numbers.
    confirmed: bool = False


_LIMIT_FIELDS = {
    f.name for f in fields(PlanLimits) if f.name not in ("key", "display_name", "confirmed")
}

# ── UNCONFIRMED PLACEHOLDERS ─────────────────────────────────────────────────
_BASE_PLANS: dict[str, PlanLimits] = {
    FREE: PlanLimits(
        key=FREE, display_name="Free",
        monthly_processing_minutes=60, max_source_minutes=30, max_upload_mb=500,
        max_concurrent_jobs=1, max_clips_per_job=3, retention_days=7,
    ),
    STARTER: PlanLimits(
        key=STARTER, display_name="Starter",
        monthly_processing_minutes=300, max_source_minutes=90, max_upload_mb=2048,
        max_concurrent_jobs=2, max_clips_per_job=10, retention_days=30,
    ),
    PRO: PlanLimits(
        key=PRO, display_name="Pro",
        monthly_processing_minutes=1200, max_source_minutes=180, max_upload_mb=4096,
        max_concurrent_jobs=4, max_clips_per_job=10, retention_days=90,
    ),
}


class PlanConfigError(ValueError):
    """HORIZON_PLAN_OVERRIDES is invalid."""


def load_plans(overrides_json: str | None = None) -> dict[str, PlanLimits]:
    """Build the plan table, applying validated JSON overrides."""
    plans = dict(_BASE_PLANS)
    raw = (overrides_json or "").strip()
    if not raw:
        return plans
    try:
        overrides = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise PlanConfigError(f"HORIZON_PLAN_OVERRIDES is not valid JSON: {exc}") from exc
    if not isinstance(overrides, dict):
        raise PlanConfigError("HORIZON_PLAN_OVERRIDES must be a JSON object")

    for plan_key, changes in overrides.items():
        if plan_key not in plans:
            raise PlanConfigError(f"Unknown plan {plan_key!r}; expected one of {PLAN_KEYS}")
        if not isinstance(changes, dict):
            raise PlanConfigError(f"Overrides for {plan_key!r} must be an object")
        updates: dict[str, object] = {}
        for name, value in changes.items():
            if name == "display_name":
                if not isinstance(value, str) or not value.strip():
                    raise PlanConfigError(f"{plan_key}.display_name must be a non-empty string")
                updates[name] = value.strip()[:40]
            elif name == "confirmed":
                if not isinstance(value, bool):
                    raise PlanConfigError(f"{plan_key}.confirmed must be true or false")
                updates[name] = value
            elif name in _LIMIT_FIELDS:
                # bool is an int subclass; reject it explicitly.
                if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                    raise PlanConfigError(f"{plan_key}.{name} must be a positive integer")
                updates[name] = value
            else:
                raise PlanConfigError(f"Unknown plan field {plan_key}.{name}")
        plans[plan_key] = replace(plans[plan_key], **updates)
    return plans


PLANS: dict[str, PlanLimits] = load_plans(os.getenv("HORIZON_PLAN_OVERRIDES"))


def get_plan(plan_key: str | None) -> PlanLimits:
    """Return a plan; unknown or missing keys fail closed to the Free plan."""
    return PLANS.get((plan_key or "").strip().lower(), PLANS[DEFAULT_PLAN])


def is_valid_plan(plan_key: str | None) -> bool:
    return (plan_key or "").strip().lower() in PLANS


def usage_period(moment: datetime | None = None) -> str:
    """Usage bucket ``YYYY-MM`` (UTC calendar month)."""
    value = moment or datetime.now(timezone.utc)
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).strftime("%Y-%m")
