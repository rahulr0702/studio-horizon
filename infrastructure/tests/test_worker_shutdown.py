"""Worker shutdown (R1, Compose restart-recovery 2026-11-13).

Before: `docker restart worker` sent SIGTERM (warm shutdown: wait for the task),
Docker SIGKILLed after its default 10 s, and the unacknowledged task was only
redelivered after the 4500 s Redis visibility timeout: a job sat in
"transcribing" for 75 minutes after a routine restart.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

from orchestration import celery_app

REPO = Path(__file__).resolve().parents[2]


def _worker() -> dict:
    return yaml.safe_load((REPO / "docker-compose.yml").read_text(encoding="utf-8"))["services"]["worker"]


def _seconds(value: str) -> float:
    m = re.fullmatch(r"(\d+)(s|m)", str(value))
    assert m, value
    return float(m.group(1)) * (60 if m.group(2) == "m" else 1)


def test_sigterm_starts_the_soft_shutdown():
    assert _worker()["environment"]["REMAP_SIGTERM"] == "SIGQUIT"


def test_soft_shutdown_is_configured_on_the_app():
    conf = celery_app.default_celery_app.conf
    assert conf.worker_soft_shutdown_timeout == celery_app.SOFT_SHUTDOWN_SECONDS > 0
    assert conf.task_acks_late and conf.task_reject_on_worker_lost   # cancelled tasks are requeued


def test_docker_waits_longer_than_the_soft_shutdown():
    assert _seconds(_worker()["stop_grace_period"]) >= celery_app.SOFT_SHUTDOWN_SECONDS + 20


# Cycle 5: cancelling a render child at shutdown produced a core dump piped to
# /wsl-capture-crash for 25-55 s; shutdown overran the grace period, SIGKILL
# lost the requeue and the task waited 75 min. Measured with core=1: 11-12 s.

def test_workers_cannot_core_dump():
    services = yaml.safe_load((REPO / "docker-compose.yml").read_text(encoding="utf-8"))["services"]
    for name in ("worker", "worker-media"):
        assert services[name]["ulimits"]["core"] == 1, name
