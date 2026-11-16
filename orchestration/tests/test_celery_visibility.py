"""Redis visibility timeout is derived from the hard task time limit.

Before: no broker_transport_options, so kombu's Redis default of 3600 s applied
while the hard task limit was 3900 s. A task running past an hour could be
handed to a second worker while the first was still running it.
"""

from __future__ import annotations

import pytest
from kombu.transport import redis as kombu_redis

from infrastructure.config import default_infra_config as cfg
from orchestration.celery_app import (
    VISIBILITY_MARGIN_SECONDS,
    broker_visibility_timeout,
    create_celery_app,
)


def _app(broker="redis://127.0.0.1:1/0"):  # never connected
    return create_celery_app(name="vt-test", broker_url=broker, result_backend="cache+memory://")


def test_default_is_hard_limit_plus_margin():
    assert cfg.CELERY_TASK_TIME_LIMIT == 3900 and VISIBILITY_MARGIN_SECONDS == 600
    assert broker_visibility_timeout(3900, 3600) == 4500
    assert _app().conf.broker_transport_options["visibility_timeout"] == 4500
    assert 4500 / 60 == 75  # worst-case re-delivery delay after a worker is killed (documented)


def test_value_follows_the_configured_hard_limit(monkeypatch):
    monkeypatch.setattr(cfg, "CELERY_TASK_TIME_LIMIT", 7200)
    monkeypatch.setattr(cfg, "CELERY_TASK_SOFT_TIME_LIMIT", 7000)
    app = _app()
    assert app.conf.broker_transport_options["visibility_timeout"] == 7800
    assert app.conf.task_time_limit == 7200


def test_timeout_outlasts_both_task_limits():
    app = _app()
    vt = app.conf.broker_transport_options["visibility_timeout"]
    assert app.conf.task_soft_time_limit < app.conf.task_time_limit < vt


def test_option_reaches_the_redis_transport():
    """The app's broker connection carries the option, and kombu's Redis
    channel reads an option of exactly that name."""
    with _app().connection_for_write() as conn:
        assert conn.transport_options["visibility_timeout"] == 4500
        assert issubclass(conn.transport.Channel, kombu_redis.Channel)
    assert "visibility_timeout" in kombu_redis.Channel.from_transport_options


@pytest.mark.parametrize("hard,soft", [(0, 0), (None, 3600), (-5, 0)])
def test_missing_hard_limit_is_rejected(hard, soft):
    with pytest.raises(ValueError, match="HORIZON_CELERY_TIME_LIMIT"):
        broker_visibility_timeout(hard, soft)


@pytest.mark.parametrize("hard,soft", [(3600, 3600), (3600, 4000)])
def test_soft_limit_must_be_below_the_hard_limit(hard, soft):
    with pytest.raises(ValueError, match="SOFT_TIME_LIMIT"):
        broker_visibility_timeout(hard, soft)


def test_inconsistent_limits_stop_the_app_from_being_built(monkeypatch):
    monkeypatch.setattr(cfg, "CELERY_TASK_SOFT_TIME_LIMIT", 4000)  # above the 3900 hard limit
    with pytest.raises(ValueError, match="SOFT_TIME_LIMIT"):
        _app()
