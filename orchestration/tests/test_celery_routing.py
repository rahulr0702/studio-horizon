"""Celery queues: one routing key per queue, one delivery per message (D3),
and a worker-specific Compose health check (D4).

D3 background: bare ``Queue(name)`` made Celery bind all 8 stage queues to the
``horizon.default`` exchange under the single key ``horizon.default``. Routed
tasks happened to be published via the default exchange and arrived once, but
any publish to ``horizon.default`` with that key fanned out to every queue.
The delivery tests use kombu's in-memory transport, which implements the same
virtual exchange/binding logic as the Redis transport.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from kombu import Connection, Exchange, Producer

from infrastructure.config import default_infra_config as cfg
from orchestration.celery_app import create_celery_app

REPO = Path(__file__).resolve().parents[2]
STAGE_TASKS = {
    "orchestration.tasks.acquisition.acquire": cfg.QUEUE_ACQUISITION,
    "orchestration.tasks.normalization.normalise": cfg.QUEUE_NORMALIZATION,
    "orchestration.tasks.transcription.transcribe": cfg.QUEUE_TRANSCRIPTION,
    "orchestration.tasks.intelligence.run_pipeline": cfg.QUEUE_INTELLIGENCE,
    "orchestration.tasks.clip_detection.detect": cfg.QUEUE_CLIP_DETECTION,
    "orchestration.tasks.rendering.render_clips": cfg.QUEUE_RENDERING,
    "orchestration.tasks.export.export_clips": cfg.QUEUE_EXPORT,
}


@pytest.fixture
def app():
    return create_celery_app(name="routing-test", broker_url="memory://", result_backend="cache+memory://")


@pytest.fixture
def channel(app):
    with Connection("memory://") as conn:
        ch = conn.default_channel
        for queue in app.amqp.queues.values():
            queue.bind(ch).declare()
            ch.queue_purge(queue.name)
        yield ch
        for queue in app.amqp.queues.values():
            ch.queue_purge(queue.name)


def _counts(app, ch) -> dict[str, int]:
    return {name: ch.queue_declare(queue=name, passive=True).message_count for name in app.amqp.queues}


# ── routing keys ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("gpu", [False, True])
def test_every_queue_has_its_own_routing_key(monkeypatch, gpu):
    monkeypatch.setattr(cfg, "GPU_WORKER_ENABLED", gpu)
    queues = create_celery_app(broker_url="memory://", result_backend="cache+memory://").amqp.queues
    keys = [q.routing_key for q in queues.values()]
    assert len(keys) == len(set(keys)), keys
    assert all(q.routing_key == name for name, q in queues.items())
    assert {q.exchange.name for q in queues.values()} == {cfg.CELERY_TASK_DEFAULT_QUEUE}
    assert all(q.exchange.type == "direct" for q in queues.values())


# ── delivery: exactly one copy, in exactly the intended queue ─────────────────

@pytest.mark.parametrize("task_name,queue", sorted(STAGE_TASKS.items()))
def test_each_stage_task_lands_once_in_its_own_queue(app, channel, task_name, queue):
    with app.connection_for_write("memory://") as conn:
        app.send_task(task_name, args=["routing-probe"], connection=conn)
    counts = _counts(app, channel)
    assert counts[queue] == 1, counts
    assert sum(counts.values()) == 1, counts


def test_publishing_to_the_shared_exchange_reaches_only_the_keyed_queue(app, channel):
    """The case the old config got wrong: a publish to the ``horizon.default``
    exchange with a queue's key must not be copied to the other queues."""
    exchange = Exchange(cfg.CELERY_TASK_DEFAULT_QUEUE, type="direct")
    producer = Producer(channel)
    for name in app.amqp.queues:
        producer.publish({"probe": name}, exchange=exchange, routing_key=name, serializer="json")
        counts = _counts(app, channel)
        assert counts[name] == 1 and sum(counts.values()) == 1, (name, counts)
        channel.queue_purge(name)


def test_unrouted_tasks_go_only_to_the_default_queue(app, channel):
    with app.connection_for_write("memory://") as conn:
        app.send_task("routing.probe.unrouted", connection=conn)
    counts = _counts(app, channel)
    assert counts[cfg.CELERY_TASK_DEFAULT_QUEUE] == 1 and sum(counts.values()) == 1, counts


# ── D4: worker health check ───────────────────────────────────────────────────

def _compose() -> dict:
    return yaml.safe_load((REPO / "docker-compose.yml").read_text(encoding="utf-8"))


def test_worker_health_check_pings_its_own_celery_node():
    test = _compose()["services"]["worker"]["healthcheck"]["test"]
    assert test[0] == "CMD-SHELL"
    command = test[1].replace("$$", "$")   # what the container receives after Compose
    assert "inspect ping" in command
    assert '-d "celery@${HOSTNAME}"' in command            # targets THIS node only
    assert 'grep -q "celery@${HOSTNAME}: OK"' in command    # and requires its OK reply
    assert "8000" not in command and "urllib" not in command  # not the API's HTTP check


def _consumed_queues(service: dict) -> tuple[list[str], str]:
    cmd = service["command"]
    return cmd[cmd.index("--queues") + 1].split(","), cmd[cmd.index("--concurrency") + 1]


def test_every_queue_has_exactly_one_worker_and_heavy_stages_run_one_at_a_time():
    """Cycle 5: four heavy stages at once exhausted memory (OOM-killed ffmpeg,
    starved lock heartbeats). Heavy stages get their own one-process worker."""
    services = _compose()["services"]
    workers = {n: _consumed_queues(s) for n, s in services.items() if "worker_main.py" in s.get("command", [])}
    consumed = [q for queues, _ in workers.values() for q in queues]
    expected = {q.name for q in create_celery_app().conf.task_queues}
    assert sorted(consumed) == sorted(expected)              # none missing, none consumed twice
    heavy = {cfg.QUEUE_NORMALIZATION, cfg.QUEUE_TRANSCRIPTION, cfg.QUEUE_INTELLIGENCE, cfg.QUEUE_RENDERING}
    assert set(workers["worker-media"][0]) == heavy
    assert workers["worker-media"][1] == "${MEDIA_WORKER_CONCURRENCY:-1}"
    for key in ("healthcheck", "stop_grace_period", "volumes"):          # same recovery guarantees
        assert services["worker-media"][key] == services["worker"][key]
    assert services["worker-media"]["environment"]["REMAP_SIGTERM"] == "SIGQUIT"


def test_api_keeps_its_http_health_check():
    test = " ".join(_compose()["services"]["api"]["healthcheck"]["test"])
    assert "/api/v1/health/live" in test
