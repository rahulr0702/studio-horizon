"""Persistent diagnostic logs: structured, redacted, idempotent."""

from __future__ import annotations

import json
import logging

import pytest

from infrastructure.observability import log_setup
from infrastructure.observability.storage_logger import default_storage_logger


@pytest.fixture
def log_file(tmp_path):
    root = logging.getLogger()
    before_handlers, before_level = list(root.handlers), root.level
    path = log_setup.configure_logging(tmp_path / "logs")
    yield path
    for handler in list(root.handlers):
        if handler not in before_handlers:
            root.removeHandler(handler)
            handler.close()
    root.setLevel(before_level)


def _lines(path):
    for handler in logging.getLogger().handlers:
        handler.flush()
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_info_events_with_structured_fields_are_persisted(log_file):
    default_storage_logger.info("Retry refused before reset",
                                extra={"video_id": "abc123", "reason": "previous_run_stopping"})
    entry = _lines(log_file)[-1]
    assert entry["level"] == "INFO" and entry["message"] == "Retry refused before reset"
    assert entry["video_id"] == "abc123" and entry["reason"] == "previous_run_stopping"
    assert entry["ts"].endswith("+00:00")


def test_secrets_are_redacted(log_file):
    logging.getLogger("t").warning(
        "download failed for https://user:hunter2@example.com/v?id=1&token=abc123 "
        "with Cookie: SID=supersecret; and authorization=Bearer zzz",
        extra={"password": "p4ss", "session_token": "tok", "api_key": "k",
               "nested": {"cookie": "c", "url": "postgresql://a:dbpass@h/db"}},
    )
    raw = log_file.read_text(encoding="utf-8")
    for secret in ("hunter2", "abc123", "supersecret", "p4ss", "dbpass", "Bearer zzz"):
        assert secret not in raw, secret
    entry = _lines(log_file)[-1]
    assert entry["password"] == "[REDACTED]" and entry["nested"]["cookie"] == "[REDACTED]"
    assert "example.com" in entry["message"]  # context is kept, only the secret goes


def test_exceptions_are_recorded(log_file):
    try:
        raise RuntimeError("ffprobe returned error: moov atom not found")
    except RuntimeError:
        logging.getLogger("t").exception("Stage failed", extra={"video_id": "v1"})
    entry = _lines(log_file)[-1]
    assert "moov atom not found" in entry["exception"] and entry["video_id"] == "v1"


def test_configuration_is_idempotent(log_file):
    log_setup.configure_logging(log_file.parent)
    log_setup.configure_logging(log_file.parent)
    names = [h.get_name() for h in logging.getLogger().handlers]
    assert names.count(log_setup.HANDLER_NAME) == 1
    assert sum(1 for n in names if n == log_setup.CONSOLE_NAME) <= 1


def test_warnings_still_reach_the_console(log_file):
    root = logging.getLogger()
    consoles = [h for h in root.handlers
                if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)]
    assert consoles and min(h.level for h in consoles) <= logging.WARNING


def test_reentering_the_current_state_is_not_logged_as_an_error(log_file):
    import uuid

    from infrastructure.database.repository import default_repository
    from infrastructure.lifecycle.job_tracker import default_job_tracker

    vid = uuid.uuid4().hex
    default_repository.create_job(vid, "local")
    assert default_job_tracker.transition(vid, "downloading")
    assert default_job_tracker.transition(vid, "downloading")
    assert default_repository.get_job(vid).status == "downloading"
    assert not [e for e in _lines(log_file) if e["level"] == "ERROR" and vid[:12] in e["message"]]
    assert default_job_tracker.transition(vid, "queued") is False  # real invalid moves still refused


def test_reconfiguring_to_another_directory_moves_the_file_log(log_file, tmp_path):
    other = log_setup.configure_logging(tmp_path / "elsewhere")
    logging.getLogger("t").warning("after move")
    names = [h.get_name() for h in logging.getLogger().handlers]
    assert names.count(log_setup.HANDLER_NAME) == 1
    assert "after move" in other.read_text(encoding="utf-8")


# ── multi-process (Celery / Compose) mode ─────────────────────────────────────

import os  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import textwrap  # noqa: E402
from logging.handlers import RotatingFileHandler  # noqa: E402

from infrastructure.test_guard import REPO_ROOT  # noqa: E402


@pytest.fixture
def clean_root():
    root = logging.getLogger()
    before_handlers, before_level = list(root.handlers), root.level
    ours = {log_setup.HANDLER_NAME, log_setup.CONSOLE_NAME, log_setup.STDOUT_NAME}
    for handler in [h for h in root.handlers if h.get_name() in ours]:
        root.removeHandler(handler)  # e.g. installed by an earlier app startup
    yield root
    for handler in list(root.handlers):
        if handler not in before_handlers:
            root.removeHandler(handler)
    for handler in before_handlers:
        if handler not in root.handlers:
            root.addHandler(handler)
    root.setLevel(before_level)


def test_stdout_mode_never_attaches_a_file_handler(clean_root, tmp_path, capsys):
    log_setup.configure_logging(tmp_path / "logs")          # e.g. an earlier local setup
    assert any(isinstance(h, RotatingFileHandler) for h in clean_root.handlers)
    assert log_setup.configure_logging(None) is None
    assert not any(isinstance(h, RotatingFileHandler) for h in clean_root.handlers)
    log_setup.configure_logging(None)                       # idempotent
    assert [h.get_name() for h in clean_root.handlers].count(log_setup.STDOUT_NAME) == 1

    logging.getLogger("t").info("Retry queued", extra={"video_id": "v9", "token": "secret-x"})
    line = [ln for ln in capsys.readouterr().out.splitlines() if "Retry queued" in ln][-1]
    entry = json.loads(line)
    assert entry["video_id"] == "v9" and entry["token"] == "[REDACTED]"


def test_concurrent_processes_in_celery_mode_lose_no_lines_and_share_no_file(tmp_path):
    """Four processes (like the Compose worker's prefork pool) log at once."""
    child = textwrap.dedent("""
        import logging, os, sys
        from infrastructure.observability.log_setup import configure_logging
        configure_logging(None)
        log = logging.getLogger("worker")
        for i in range(300):
            log.info("stage progress", extra={"video_id": f"v{os.getpid()}", "i": i,
                                               "url": "https://u:pw@host/x?token=t"})
    """)
    env = {k: v for k, v in os.environ.items() if not k.startswith("HORIZON_")}
    env.update(PYTHONPATH=str(REPO_ROOT), HORIZON_STORAGE_BASE=str(tmp_path))
    procs = [subprocess.Popen([sys.executable, "-c", child], env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True) for _ in range(4)]
    outputs = [p.communicate(timeout=120) for p in procs]
    assert all(p.returncode == 0 for p in procs), [o[1][-500:] for o in outputs]

    lines = [json.loads(ln) for out, _ in outputs for ln in out.splitlines()]
    per_process = {}
    for entry in lines:
        per_process.setdefault(entry["video_id"], []).append(entry["i"])
    assert len(per_process) == 4
    assert all(sorted(v) == list(range(300)) for v in per_process.values())
    assert all("pw@" not in e["url"] and "token=t" not in e["url"] for e in lines)
    assert not list(tmp_path.rglob("*.log*"))  # no shared file anywhere


def test_real_celery_worker_logs_json_to_its_stream_and_writes_no_file(tmp_path):
    """Start the actual Celery app as a worker (solo pool on this OS) on scratch
    storage and an in-memory broker; its startup output must be JSON lines."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("HORIZON_")}
    env.update(
        PYTHONPATH=str(REPO_ROOT), PYTHONIOENCODING="utf-8",
        HORIZON_STORAGE_BASE=str(tmp_path), HORIZON_DATABASE_URL=f"sqlite:///{tmp_path / 'w.db'}",
        HORIZON_TASK_MODE="celery", HORIZON_CELERY_BROKER_URL="memory://",
        HORIZON_CELERY_RESULT_BACKEND="cache+memory://",
    )
    proc = subprocess.Popen(
        [sys.executable, "-m", "celery", "-A", "orchestration.celery_app:default_celery_app",
         "worker", "--pool=solo", "--loglevel=INFO", "--without-heartbeat", "--without-gossip",
         "--without-mingle"],
        env=env, cwd=str(tmp_path), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        encoding="utf-8",
    )
    lines: list[str] = []
    try:
        for line in proc.stdout:
            lines.append(line.rstrip("\n"))
            if " ready." in line or "ready" in line and "celery@" in line:
                break
            if len(lines) > 400:
                break
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
    json_lines = []
    for line in lines:
        if line.startswith("{"):
            json_lines.append(json.loads(line))
    assert any("ready" in e["message"] for e in json_lines), lines[-20:]
    assert all({"ts", "level", "logger", "message"} <= set(e) for e in json_lines)
    assert not list(tmp_path.rglob("reeliq.log*"))
