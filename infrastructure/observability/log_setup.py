"""Persistent, redacted diagnostic logs.

Until now no logging handler was configured, so Python's last-resort handler
printed only WARNING+ to stderr and every INFO event (job queued, dispatched,
cancelled, stage started) was lost. Once a failure message was replaced, there
was nothing left to investigate.

Two modes, chosen by the caller:

  * ``configure_logging(log_dir)`` (local mode, ONE process): a rotating
    JSON-lines file ``LOG_DIR/reeliq.log`` (10 MB x 5) plus a console handler
    for WARNING+.
  * ``configure_logging(None)`` (Celery mode / Compose: the API and several
    forked worker processes): JSON lines on stdout, collected by Docker. A
    rotating file is never shared between processes; when one process
    rotates it, the others keep writing into the renamed file and lines are
    lost.
  * ``use_json_format(logger)`` switches handlers someone else installed (the
    Celery worker's) to the same JSON format, so lines are not duplicated.

Each line carries the record's structured ``extra`` fields (video_id, ...).

Values that look like secrets are redacted before anything is written:
fields named like passwords/tokens/cookies/keys, credentials inside URLs,
URL query strings on known-sensitive parameters, and cookie/authorization
headers inside messages.
"""

from __future__ import annotations

import json
import logging
import re
import sys
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

HANDLER_NAME = "reeliq-file"
CONSOLE_NAME = "reeliq-console"
STDOUT_NAME = "reeliq-stdout"
LOG_FILE = "reeliq.log"
MAX_BYTES = 10 * 1024 * 1024
BACKUPS = 5
REDACTED = "[REDACTED]"

_STANDARD = set(vars(logging.LogRecord("", 0, "", 0, "", None, None))) | {"message", "asctime"}
_SECRET_KEY = re.compile(r"(?i)(pass(word)?|secret|token|cookie|authori[sz]ation|api[_-]?key|session|credential)")
_URL_CREDENTIALS = re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://)([^/\s:@]+):([^/\s@]+)@")
_SENSITIVE_QUERY = re.compile(r"(?i)([?&](?:token|key|sig|signature|password|auth|session)[^=&\s]*=)[^&\s]+")
_HEADER_SECRET = re.compile(r"(?i)\b(cookie|set-cookie|authorization|x-api-key)\s*[:=]\s*[^\s,;]+")


def redact_text(text: str) -> str:
    text = _URL_CREDENTIALS.sub(lambda m: f"{m.group(1)}{m.group(2)}:{REDACTED}@", text)
    text = _SENSITIVE_QUERY.sub(lambda m: f"{m.group(1)}{REDACTED}", text)
    return _HEADER_SECRET.sub(lambda m: f"{m.group(1)}: {REDACTED}", text)


def redact(value: Any, key: str = "") -> Any:
    if key and _SECRET_KEY.search(key):
        return REDACTED
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        return {k: redact(v, str(k)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(v) for v in value]
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return redact_text(str(value))


class JsonLineFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_text(record.getMessage()),
        }
        for key, value in vars(record).items():
            if key not in _STANDARD and not key.startswith("_"):
                entry[key] = redact(value, key)
        if record.exc_info:
            entry["exception"] = redact_text(self.formatException(record.exc_info))
        return json.dumps(entry, default=str, ensure_ascii=False)


def use_json_format(logger: logging.Logger) -> None:
    """Make every handler on ``logger`` emit redacted JSON lines."""
    for handler in logger.handlers:
        handler.setFormatter(JsonLineFormatter())


def _set_level(root: logging.Logger, level: int) -> None:
    if root.level == logging.NOTSET or root.level > level:
        root.setLevel(level)


def configure_logging(log_dir: str | Path | None, *, level: int = logging.INFO) -> Path | None:
    """Attach handlers to the root logger (idempotent).

    ``log_dir`` given: rotating file (single-process local mode only).
    ``None``: JSON lines on stdout (multi-process Celery/Compose).
    shortcut: local mode assumes one API process (run_api.py default); with
    --workers > 1 the local queue is per process anyway, so use Celery mode.
    """
    root = logging.getLogger()
    if log_dir is None:
        for existing in [h for h in root.handlers if h.get_name() == HANDLER_NAME]:
            root.removeHandler(existing)
            existing.close()
        if STDOUT_NAME not in {h.get_name() for h in root.handlers}:
            stream = logging.StreamHandler(sys.stdout)
            stream.set_name(STDOUT_NAME)
            stream.setLevel(level)
            stream.setFormatter(JsonLineFormatter())
            root.addHandler(stream)
        _set_level(root, level)
        return None

    directory = Path(log_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / LOG_FILE
    # Same directory: keep the existing handler. A different directory (a
    # reconfigured LOG_DIR): replace it rather than keep writing elsewhere.
    for existing in [h for h in root.handlers if h.get_name() == HANDLER_NAME]:
        if Path(getattr(existing, "baseFilename", "")).resolve() != path.resolve():
            root.removeHandler(existing)
            existing.close()
    names = {h.get_name() for h in root.handlers}
    if HANDLER_NAME not in names:
        handler = RotatingFileHandler(path, maxBytes=MAX_BYTES, backupCount=BACKUPS, encoding="utf-8")
        handler.set_name(HANDLER_NAME)
        handler.setLevel(level)
        handler.setFormatter(JsonLineFormatter())
        root.addHandler(handler)
    if CONSOLE_NAME not in names and not any(
        isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) for h in root.handlers
    ):
        console = logging.StreamHandler()
        console.set_name(CONSOLE_NAME)
        console.setLevel(logging.WARNING)
        console.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        root.addHandler(console)
    _set_level(root, level)
    return path
