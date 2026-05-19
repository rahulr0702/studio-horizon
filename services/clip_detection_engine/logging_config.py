"""
logging_config.py

Structured logging for the clip_detection_engine module.

Mirrors the pattern used by video_acquisition and transcription_engine.
All child loggers live under studiohorizon.clip_detection_engine.*
"""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timezone
from typing import Any


class JSONFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        log_entry: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }
        if hasattr(record, "video_id"):
            log_entry["video_id"] = record.video_id
        if hasattr(record, "source_url"):
            log_entry["source_url"] = record.source_url
        if hasattr(record, "stage"):
            log_entry["stage"] = record.stage
        if record.exc_info:
            log_entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_entry)


class HumanFormatter(logging.Formatter):
    LEVEL_COLORS = {
        "DEBUG": "\033[36m",
        "INFO": "\033[32m",
        "WARNING": "\033[33m",
        "ERROR": "\033[31m",
        "CRITICAL": "\033[35m",
    }
    RESET = "\033[0m"

    def format(self, record: logging.LogRecord) -> str:
        color = self.LEVEL_COLORS.get(record.levelname, "")
        reset = self.RESET
        ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
        base = f"{color}[{ts}] {record.levelname:<8}{reset} {record.name} — {record.getMessage()}"
        ctx_parts = []
        for attr in ("video_id", "source_url", "stage"):
            if hasattr(record, attr):
                ctx_parts.append(f"{attr}={getattr(record, attr)}")
        if ctx_parts:
            base += f"  ({', '.join(ctx_parts)})"
        if record.exc_info:
            base += "\n" + self.formatException(record.exc_info)
        return base


def configure_logging(
    level: str | None = None,
    use_json: bool | None = None,
) -> None:
    root_logger = logging.getLogger("studiohorizon")
    if root_logger.handlers:
        return
    effective_level = level or os.getenv("LOG_LEVEL", "INFO").upper()
    root_logger.setLevel(effective_level)
    if use_json is None:
        env = os.getenv("APP_ENV", "development").lower()
        use_json = env in ("production", "staging")
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JSONFormatter() if use_json else HumanFormatter())
    root_logger.addHandler(handler)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"studiohorizon.clip_detection_engine.{name}")
