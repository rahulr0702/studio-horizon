"""
orchestration/queue/serializers.py

Task serialization utilities for Celery task arguments and results.

Ensures that complex types (Paths, MediaObjects, etc.) are serialized
to JSON-compatible primitives before entering the queue.

All Celery tasks in this project use JSON serialization.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def task_serializer(obj: Any) -> str:
    """
    Serialize a task argument/result to a JSON string.

    Handles special types:
      - Path → str
      - bytes → base64-encoded string
      - Pydantic models → dict via model_dump()
    """
    return json.dumps(_serialize_value(obj), default=str)


def task_deserializer(data: str) -> Any:
    """
    Deserialize a JSON string back to task argument/result.

    Returns raw Python primitives (dicts, lists, strings, etc.).
    """
    return json.loads(data)


def _serialize_value(value: Any) -> Any:
    """Recursively serialize values for JSON transport."""
    if value is None:
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, bytes):
        return value.hex()
    if isinstance(value, dict):
        return {k: _serialize_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serialize_value(v) for v in value]
    if hasattr(value, "model_dump"):
        return _serialize_value(value.model_dump())
    if hasattr(value, "__dict__"):
        return _serialize_value(value.__dict__)
    return str(value)
