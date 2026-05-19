"""
Tests for task serialization utilities.
"""

from __future__ import annotations

from pathlib import Path

from orchestration.queue.serializers import task_serializer, task_deserializer


class TestTaskSerialization:
    """Verify serialization roundtrip for various types."""

    def test_roundtrip_primitives(self):
        data = {"video_id": "abc123", "success": True, "count": 42, "rate": 3.14}
        serialized = task_serializer(data)
        deserialized = task_deserializer(serialized)
        assert deserialized == data

    def test_roundtrip_path(self):
        data = {"path": Path("/tmp/video.mp4")}
        serialized = task_serializer(data)
        deserialized = task_deserializer(serialized)
        expected = str(Path("/tmp/video.mp4"))
        assert deserialized["path"] == expected

    def test_roundtrip_nested(self):
        data = {
            "video_id": "abc",
            "paths": [Path("/a"), Path("/b")],
            "meta": {"key": "value"},
        }
        expected_paths = [str(Path("/a")), str(Path("/b"))]
        serialized = task_serializer(data)
        deserialized = task_deserializer(serialized)
        assert deserialized["video_id"] == "abc"
        assert deserialized["paths"] == expected_paths

    def test_roundtrip_none(self):
        serialized = task_serializer(None)
        deserialized = task_deserializer(serialized)
        assert deserialized is None

    def test_serialize_list(self):
        data = [1, 2, 3]
        serialized = task_serializer(data)
        deserialized = task_deserializer(serialized)
        assert deserialized == [1, 2, 3]
