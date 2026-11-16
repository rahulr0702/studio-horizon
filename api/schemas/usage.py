"""Schema for GET /api/v1/me/usage (stable: every event type is always present)."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class UsageMetric(BaseModel):
    quantity: float = Field(..., description="Sum of the event quantities, in `unit`.")
    unit: str = Field(..., description="job | second | clip | byte")
    event_count: int = Field(..., description="Number of recorded events.")


class UsageBreakdown(BaseModel):
    job_completed: UsageMetric
    source_seconds_processed: UsageMetric
    clip_rendered: UsageMetric
    upload_bytes: UsageMetric


class UsagePeriod(BaseModel):
    type: str = Field("calendar_month", description="Always a UTC calendar month.")
    timezone: str = "UTC"
    key: str = Field(..., description="YYYY-MM")
    start: datetime = Field(..., description="Inclusive, UTC.")
    end: datetime = Field(..., description="Exclusive, UTC.")


class UsagePlan(BaseModel):
    key: str
    name: str
    limits_enforced: bool = Field(
        False, description="Always false for now: usage is recorded, never limited.")
    limits_confirmed: bool = Field(
        ..., description="False while plan limits are unconfirmed placeholders.")


class UsageResponse(BaseModel):
    plan: UsagePlan
    period: UsagePeriod
    current_period: UsageBreakdown
    all_time: UsageBreakdown
    generated_at: datetime
    notes: list[str]
