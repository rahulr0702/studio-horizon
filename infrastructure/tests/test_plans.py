"""Unit tests for infrastructure.plans."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from infrastructure import plans


def test_three_tiers_exist_and_are_ordered():
    free, starter, pro = (plans.PLANS[k] for k in ("free", "starter", "pro"))
    for field in ("monthly_processing_minutes", "max_source_minutes", "max_upload_mb",
                  "max_concurrent_jobs", "max_clips_per_job", "retention_days"):
        assert getattr(free, field) <= getattr(starter, field) <= getattr(pro, field), field


def test_all_placeholders_are_marked_unconfirmed():
    assert all(p.confirmed is False for p in plans.load_plans().values())


def test_unknown_plan_fails_closed_to_free():
    assert plans.get_plan("enterprise").key == "free"
    assert plans.get_plan(None).key == "free"
    assert plans.get_plan("  PRO ").key == "pro"
    assert plans.is_valid_plan("starter") and not plans.is_valid_plan("admin")


def test_overrides_apply():
    loaded = plans.load_plans(json.dumps({
        "free": {"monthly_processing_minutes": 90, "confirmed": True},
        "pro": {"display_name": "Pro Creator"},
    }))
    assert loaded["free"].monthly_processing_minutes == 90
    assert loaded["free"].confirmed is True
    assert loaded["pro"].display_name == "Pro Creator"
    assert loaded["starter"] == plans.load_plans()["starter"]


@pytest.mark.parametrize(
    "raw",
    [
        "{not json",
        "[]",
        json.dumps({"enterprise": {}}),
        json.dumps({"free": []}),
        json.dumps({"free": {"monthly_processing_minutes": 0}}),
        json.dumps({"free": {"monthly_processing_minutes": -5}}),
        json.dumps({"free": {"monthly_processing_minutes": "60"}}),
        json.dumps({"free": {"monthly_processing_minutes": 1.5}}),
        json.dumps({"free": {"monthly_processing_minutes": True}}),
        json.dumps({"free": {"is_admin": True}}),
        json.dumps({"free": {"key": "pro"}}),
        json.dumps({"free": {"confirmed": "yes"}}),
        json.dumps({"free": {"display_name": "  "}}),
    ],
)
def test_invalid_overrides_fail_loudly(raw):
    with pytest.raises(plans.PlanConfigError):
        plans.load_plans(raw)


def test_empty_override_means_defaults():
    assert plans.load_plans("") == plans.load_plans(None) == plans.load_plans("  ")


def test_usage_period_is_utc_month():
    assert plans.usage_period(datetime(2026, 11, 30, 23, 59, tzinfo=timezone.utc)) == "2026-11"
    ist = timezone(timedelta(hours=5, minutes=30))
    # 1 Dec 03:00 IST is still 30 Nov in UTC.
    assert plans.usage_period(datetime(2026, 12, 1, 3, 0, tzinfo=ist)) == "2026-11"
    assert plans.usage_period(datetime(2026, 1, 5)) == "2026-01"
    assert len(plans.usage_period()) == 7
