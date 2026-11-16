"""GET /api/v1/me/usage — the signed-in user's own usage.

There is deliberately no user/account parameter: the account is always the
session's user, so no request can read someone else's usage.
"""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import Depends, Response

from api.dependencies.auth import get_current_user
from api.schemas.usage import UsageBreakdown, UsageMetric, UsagePeriod, UsagePlan, UsageResponse
from infrastructure.database.models import User
from infrastructure.database.repository import default_repository
from infrastructure.plans import get_plan
from infrastructure.usage import UsageRepository

from ..versioning import v1_router

usage_router = v1_router(tags=["Usage"])

NOTES = [
    "Plan limits are not enforced; usage is recorded for information only.",
    "Usage is recorded from the moment usage tracking was introduced; earlier "
    "activity is not reconstructed.",
    "Only successful outcomes count: failed or cancelled jobs and failed renders "
    "are never recorded.",
]


def _breakdown(totals) -> UsageBreakdown:
    return UsageBreakdown(**{
        kind: UsageMetric(quantity=metric.quantity, unit=metric.unit,
                          event_count=metric.event_count)
        for kind, metric in totals.items()
    })


@usage_router.get("/me/usage", response_model=UsageResponse, summary="Your usage")
def my_usage(response: Response, user: User = Depends(get_current_user)) -> UsageResponse:
    now = datetime.now(timezone.utc)
    summary = UsageRepository(default_repository.engine).summary(user.id, now=now)
    plan = get_plan(user.plan)
    response.headers["Cache-Control"] = "no-store"
    return UsageResponse(
        plan=UsagePlan(key=plan.key, name=plan.display_name, limits_enforced=False,
                       limits_confirmed=plan.confirmed),
        period=UsagePeriod(**summary["period"]),
        current_period=_breakdown(summary["current_period"]),
        all_time=_breakdown(summary["all_time"]),
        generated_at=now,
        notes=NOTES,
    )
