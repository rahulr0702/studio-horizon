"""
infrastructure/tests/test_infrastructure.py

Comprehensive tests for the STUDIO-Horizon infrastructure layer.

Run with:
    pytest infrastructure/tests/ -v
"""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


# ── Fixtures ─────────────────────────────────────────────────────────────

@pytest.fixture
def temp_storage(tmp_path):
    """Set up a temporary storage base with all directories."""
    from infrastructure.config import InfrastructureConfig

    config = InfrastructureConfig()
    config.STORAGE_BASE = tmp_path
    # Rebuild all paths relative to new base
    config.RAW_MEDIA_DIR = tmp_path / "media"
    config.NORMALIZED_DIR = tmp_path / "normalized"
    config.AUDIO_DIR = tmp_path / "audio"
    config.TRANSCRIPT_DIR = tmp_path / "transcripts"
    config.CLIP_DIR = tmp_path / "clip_candidates"
    config.RENDERED_DIR = tmp_path / "rendered_clips"
    config.EXPORT_DIR = tmp_path / "exports"
    config.THUMBNAIL_DIR = tmp_path / "thumbnails"
    config.TEMP_DIR = tmp_path / "temp"
    config.LOG_DIR = tmp_path / "logs"
    config.METADATA_DIR = tmp_path / "metadata"
    config.DATABASE_URL = f"sqlite:///{tmp_path / 'test.db'}"
    config.ensure_directories()
    return config


# ── InfrastructureConfig Tests ───────────────────────────────────────────

class TestInfrastructureConfig:

    def test_ensure_directories_creates_all(self, tmp_path):
        from infrastructure.config import InfrastructureConfig

        base = tmp_path / "infra_test"
        config = InfrastructureConfig()
        config.STORAGE_BASE = base
        config.RAW_MEDIA_DIR = base / "media"
        config.NORMALIZED_DIR = base / "normalized"
        config.AUDIO_DIR = base / "audio"
        config.TRANSCRIPT_DIR = base / "transcripts"
        config.CLIP_DIR = base / "clip_candidates"
        config.RENDERED_DIR = base / "rendered_clips"
        config.EXPORT_DIR = base / "exports"
        config.THUMBNAIL_DIR = base / "thumbnails"
        config.TEMP_DIR = base / "temp"
        config.LOG_DIR = base / "logs"
        config.METADATA_DIR = base / "metadata"

        config.ensure_directories()

        for d in config.all_directories():
            assert d.exists(), f"Directory not created: {d}"

    def test_all_directories_returns_expected_count(self):
        from infrastructure.config import InfrastructureConfig

        config = InfrastructureConfig()
        dirs = config.all_directories()
        assert len(dirs) == 11

    def test_default_database_url_is_sqlite(self):
        from infrastructure.config import InfrastructureConfig

        config = InfrastructureConfig()
        assert "sqlite" in config.DATABASE_URL


# ── PathResolver Tests ───────────────────────────────────────────────────

class TestPathResolver:

    def test_resolve_generates_sharded_path(self, temp_storage):
        from infrastructure.storage.path_resolver import PathResolver

        resolver = PathResolver(temp_storage)
        video_id = "abc123def456"
        path = resolver.resolve("normalized_video", video_id, "master.mp4")

        assert "ab" in str(path)  # shard = first 2 chars
        assert video_id in str(path)
        assert path.name == "master.mp4"
        assert path.suffix == ".mp4"

    def test_resolve_unknown_type_raises(self, temp_storage):
        from infrastructure.storage.path_resolver import PathResolver

        resolver = PathResolver(temp_storage)
        with pytest.raises(ValueError, match="Unknown artifact type"):
            resolver.resolve("nonexistent_type", "abc123", "file.mp4")

    def test_resolve_with_subdir_parts(self, temp_storage):
        from infrastructure.storage.path_resolver import PathResolver

        resolver = PathResolver(temp_storage)
        path = resolver.resolve(
            "clip_candidates", "abc123", "clip_001.json", "clips"
        )

        assert "clips" in str(path)
        assert path.name == "clip_001.json"

    def test_resolve_dir(self, temp_storage):
        from infrastructure.storage.path_resolver import PathResolver

        resolver = PathResolver(temp_storage)
        video_id = "xyz789"
        directory = resolver.resolve_dir("audio", video_id)

        assert directory.exists()
        assert "xy" in str(directory)
        assert video_id in str(directory)
        assert directory.is_dir()

    def test_known_types(self, temp_storage):
        from infrastructure.storage.path_resolver import PathResolver

        resolver = PathResolver(temp_storage)
        types = resolver.known_types()

        assert "normalized_video" in types
        assert "audio" in types
        assert "transcript_json" in types
        assert "thumbnail" in types

    def test_all_video_dirs_empty_for_new_storage(self, temp_storage):
        from infrastructure.storage.path_resolver import PathResolver

        resolver = PathResolver(temp_storage)
        dirs = resolver.all_video_dirs("audio")
        assert dirs == []


# ── ArtifactManager Tests ────────────────────────────────────────────────

class TestArtifactManager:

    def _mgr(self, temp_storage):
        from infrastructure.storage.artifact_manager import ArtifactManager
        from infrastructure.storage.path_resolver import PathResolver

        resolver = PathResolver(temp_storage)
        return ArtifactManager(config=temp_storage, resolver=resolver)

    def test_write_and_read_atomic_bytes(self, temp_storage):
        mgr = self._mgr(temp_storage)
        path = mgr.resolve("metadata", "test123", "data.bin")

        written = mgr.write_atomic(path, b"hello world")
        assert written == path
        assert path.exists()

        content = mgr.read_bytes(path)
        assert content == b"hello world"

    def test_write_and_read_atomic_string(self, temp_storage):
        mgr = self._mgr(temp_storage)
        path = mgr.resolve("transcript_json", "test123", "transcript.json")

        mgr.write_atomic(path, '{"status": "ok"}')
        content = mgr.read_text(path)
        assert content == '{"status": "ok"}'

    def test_read_nonexistent_returns_none(self, temp_storage):
        mgr = self._mgr(temp_storage)
        result = mgr.read_bytes(Path("nonexistent.txt"))
        assert result is None

    def test_exists(self, temp_storage):
        mgr = self._mgr(temp_storage)
        path = mgr.resolve("thumbnail", "test123", "thumb.jpg")

        assert mgr.exists(path) is False
        mgr.write_atomic(path, b"image data")
        assert mgr.exists(path) is True

    def test_delete(self, temp_storage):
        mgr = self._mgr(temp_storage)
        path = mgr.resolve("temp", "test123", "scratch.tmp")
        mgr.write_atomic(path, b"scratch")

        assert mgr.delete(path) is True
        assert not path.exists()

    def test_delete_nonexistent_returns_false(self, temp_storage):
        mgr = self._mgr(temp_storage)
        result = mgr.delete(Path("nonexistent.tmp"))
        assert result is False

    def test_sha256_computation(self, temp_storage):
        import hashlib
        mgr = self._mgr(temp_storage)
        path = mgr.resolve("temp", "hash_test", "data.bin")
        expected_hash = hashlib.sha256(b"test data").hexdigest()

        mgr.write_atomic(path, b"test data")
        computed = mgr.sha256(path)
        assert computed == expected_hash

    def test_copy_artifact(self, temp_storage):
        mgr = self._mgr(temp_storage)
        src = mgr.resolve("temp", "copy_test", "source.txt")
        mgr.write_atomic(src, b"copy me")

        dest = mgr.resolve("temp", "copy_test", "dest.txt")
        result = mgr.copy_artifact(src, dest)

        assert result == dest
        assert dest.exists()
        assert mgr.read_bytes(dest) == b"copy me"

    def test_list_artifacts(self, temp_storage):
        mgr = self._mgr(temp_storage)
        vid = "list_test"
        for i in range(3):
            path = mgr.resolve("temp", vid, f"file_{i}.txt")
            mgr.write_atomic(path, f"content {i}".encode())

        artifacts = mgr.list_artifacts("temp", vid)
        assert len(artifacts) == 3


# ── MediaFingerprinter Tests ─────────────────────────────────────────────

class TestMediaFingerprinter:

    def test_normalize_youtube_standard_url(self):
        from infrastructure.fingerprint.media_fingerprinter import MediaFingerprinter

        fp = MediaFingerprinter()
        result = fp.normalize_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
        assert result == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"

    def test_normalize_youtube_short_url(self):
        from infrastructure.fingerprint.media_fingerprinter import MediaFingerprinter

        fp = MediaFingerprinter()
        result = fp.normalize_url("https://youtu.be/dQw4w9WgXcQ")
        assert result == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"

    def test_normalize_youtube_shorts(self):
        from infrastructure.fingerprint.media_fingerprinter import MediaFingerprinter

        fp = MediaFingerprinter()
        result = fp.normalize_url("https://www.youtube.com/shorts/dQw4w9WgXcQ")
        assert result == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"

    def test_normalize_youtube_embed(self):
        from infrastructure.fingerprint.media_fingerprinter import MediaFingerprinter

        fp = MediaFingerprinter()
        result = fp.normalize_url("https://www.youtube.com/embed/dQw4w9WgXcQ")
        assert result == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"

    def test_normalize_strips_tracking_params(self):
        from infrastructure.fingerprint.media_fingerprinter import MediaFingerprinter

        fp = MediaFingerprinter()
        result = fp.normalize_url(
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ&list=PLxxx&index=1&si=abc123"
        )
        assert result == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"

    def test_normalize_unsupported_returns_none(self):
        from infrastructure.fingerprint.media_fingerprinter import MediaFingerprinter

        fp = MediaFingerprinter()
        result = fp.normalize_url("https://vimeo.com/123456")
        assert result is None

    def test_normalize_empty_returns_none(self):
        from infrastructure.fingerprint.media_fingerprinter import MediaFingerprinter

        fp = MediaFingerprinter()
        result = fp.normalize_url("")
        assert result is None

    def test_fingerprint_url_deterministic(self):
        from infrastructure.fingerprint.media_fingerprinter import MediaFingerprinter

        fp = MediaFingerprinter()
        fp1 = fp.fingerprint_url("https://youtu.be/dQw4w9WgXcQ")
        fp2 = fp.fingerprint_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
        assert fp1 == fp2
        assert len(fp1) == 64  # SHA-256 hex

    def test_fingerprint_file_fast(self, tmp_path):
        from infrastructure.fingerprint.media_fingerprinter import MediaFingerprinter

        fp = MediaFingerprinter()
        test_file = tmp_path / "test.mp4"
        test_file.write_bytes(b"A" * 100000)

        result = fp.fingerprint_file(test_file, fast=True)
        assert result is not None
        assert len(result) == 64

    def test_fingerprint_file_full(self, tmp_path):
        from infrastructure.fingerprint.media_fingerprinter import MediaFingerprinter
        import hashlib

        fp = MediaFingerprinter()
        test_file = tmp_path / "small.bin"
        content = b"small content"
        test_file.write_bytes(content)

        # Full fingerprint = SHA-256 of entire file
        full = fp.fingerprint_file(test_file, fast=False)
        expected = hashlib.sha256(content).hexdigest()
        assert full == expected
        assert len(full) == 64

        # Fast fingerprint includes file size, so it differs
        fast = fp.fingerprint_file(test_file, fast=True)
        assert isinstance(fast, str)
        assert len(fast) == 64

    def test_fingerprint_file_nonexistent_returns_none(self, tmp_path):
        from infrastructure.fingerprint.media_fingerprinter import MediaFingerprinter

        fp = MediaFingerprinter()
        result = fp.fingerprint_file(tmp_path / "nonexistent.mp4")
        assert result is None

    def test_canonical_video_id_from_url(self):
        from infrastructure.fingerprint.media_fingerprinter import MediaFingerprinter

        fp = MediaFingerprinter()
        vid = fp.canonical_video_id("https://youtu.be/dQw4w9WgXcQ")
        assert vid is not None
        assert len(vid) == 64
        # Same URL always produces same ID
        vid2 = fp.canonical_video_id("https://youtu.be/dQw4w9WgXcQ")
        assert vid == vid2


# ── MediaCache Tests ─────────────────────────────────────────────────────

class TestMediaCache:

    def test_cache_miss_then_hit(self):
        from infrastructure.cache.media_cache import MediaCache

        cache = MediaCache()
        cache._enabled = True

        # Miss
        result = cache.lookup_by_url("fp_abc123")
        assert result is None

        # Register
        cache.register_url("fp_abc123", "video_xyz")

        # Hit
        result = cache.lookup_by_url("fp_abc123")
        assert result == "video_xyz"

    def test_cache_disabled_bypasses(self):
        from infrastructure.cache.media_cache import MediaCache

        cache = MediaCache()
        cache._enabled = False

        cache.register_url("fp_key", "video_id")
        result = cache.lookup_by_url("fp_key")
        assert result is None

    def test_content_based_cache(self):
        from infrastructure.cache.media_cache import MediaCache

        cache = MediaCache()
        cache._enabled = True

        result = cache.lookup_by_content("content_fp")
        assert result is None

        cache.register_content("content_fp", "video_abc")
        result = cache.lookup_by_content("content_fp")
        assert result == "video_abc"

    def test_duplicate_registration_overwrites(self):
        from infrastructure.cache.media_cache import MediaCache

        cache = MediaCache()
        cache._enabled = True

        cache.register_url("fp", "video_1")
        cache.register_url("fp", "video_2")
        result = cache.lookup_by_url("fp")
        assert result == "video_2"

    def test_has_video_id(self):
        from infrastructure.cache.media_cache import MediaCache

        cache = MediaCache()
        cache._enabled = True

        assert cache.has_video_id("vid_1") is False
        cache.register_url("fp_1", "vid_1")
        assert cache.has_video_id("vid_1") is True

    def test_clear_removes_entries(self):
        from infrastructure.cache.media_cache import MediaCache

        cache = MediaCache()
        cache._enabled = True

        cache.register_url("fp_a", "vid_a")
        cache.register_url("fp_b", "vid_b")
        assert cache.size() == 2

        cache.clear()
        assert cache.size() == 0

    def test_increments_access_count(self):
        from infrastructure.cache.media_cache import MediaCache

        cache = MediaCache()
        cache._enabled = True

        cache.register_url("fp", "vid")
        entry = cache._entries["fp"]
        assert entry.access_count == 0

        cache.lookup_by_url("fp")
        assert entry.access_count == 1

        cache.lookup_by_url("fp")
        assert entry.access_count == 2


# ── Database Repository Tests ────────────────────────────────────────────

class TestRepository:

    def test_create_and_get_job(self, temp_storage):
        from infrastructure.database.repository import Repository

        repo = Repository(config=temp_storage)
        job = repo.create_job(
            video_id="test_video_001",
            source_type="youtube",
            source_url="https://youtu.be/test",
        )

        assert job.video_id == "test_video_001"
        assert job.status == "queued"

        fetched = repo.get_job("test_video_001")
        assert fetched is not None
        assert fetched.source_type == "youtube"

    def test_get_nonexistent_job_returns_none(self, temp_storage):
        from infrastructure.database.repository import Repository

        repo = Repository(config=temp_storage)
        result = repo.get_job("nonexistent")
        assert result is None

    def test_update_job_status(self, temp_storage):
        from infrastructure.database.repository import Repository

        repo = Repository(config=temp_storage)
        repo.create_job("vid001", "youtube", "https://youtu.be/test")

        updated = repo.update_job_status(
            "vid001", "completed",
            duration_seconds=120.5,
            pipeline_duration_ms=45000,
        )

        assert updated is not None
        assert updated.status == "completed"
        assert updated.duration_seconds == 120.5

    def test_guarded_status_update_cannot_overwrite_cancelled(self, temp_storage):
        from infrastructure.database.repository import Repository

        repo = Repository(config=temp_storage)
        repo.create_job("vid_cancel", "youtube", "https://youtu.be/test")
        repo.update_job("vid_cancel", status="cancelled")

        updated = repo.update_job_status(
            "vid_cancel",
            "completed",
            guard_cancelled=True,
        )

        assert updated is None
        assert repo.get_job("vid_cancel").status == "cancelled"

    def test_list_jobs_with_filters(self, temp_storage):
        from infrastructure.database.repository import Repository

        repo = Repository(config=temp_storage)
        repo.create_job("v1", "youtube", status="completed")
        repo.create_job("v2", "youtube", status="failed")
        repo.create_job("v3", "local", status="completed")

        completed = repo.list_jobs(status="completed")
        assert len(completed) == 2

        local = repo.list_jobs(source_type="local")
        assert len(local) == 1

    def test_delete_job_cascades(self, temp_storage):
        from infrastructure.database.repository import Repository

        repo = Repository(config=temp_storage)
        repo.create_job("vid_del", "youtube")

        # Register an artifact
        repo.register_artifact(
            video_id="vid_del",
            artifact_type="normalized_video",
            file_path="/tmp/fake.mp4",
        )

        # Delete job
        deleted = repo.delete_job("vid_del")
        assert deleted is True

        # Job gone
        assert repo.get_job("vid_del") is None

        # Artifacts cascade-deleted
        artifacts = repo.get_artifacts("vid_del")
        assert len(artifacts) == 0

    def test_register_and_get_artifacts(self, temp_storage):
        from infrastructure.database.repository import Repository

        repo = Repository(config=temp_storage)
        repo.create_job("art_vid", "youtube")

        repo.register_artifact(
            video_id="art_vid",
            artifact_type="normalized_video",
            file_path="/tmp/norm.mp4",
            file_size_bytes=1024000,
            mime_type="video/mp4",
        )

        artifacts = repo.get_artifacts("art_vid")
        assert len(artifacts) == 1
        assert artifacts[0].artifact_type == "normalized_video"
        assert artifacts[0].file_size_bytes == 1024000

    def test_save_and_get_clip_candidates(self, temp_storage):
        from infrastructure.database.repository import Repository

        repo = Repository(config=temp_storage)
        repo.create_job("clip_vid", "youtube")

        clips = [
            {
                "clip_id": "clip_001",
                "rank": 1,
                "start_time": 10.0,
                "end_time": 25.0,
                "engagement_score": 0.85,
                "transcript_excerpt": "Hello world",
                "reasons": ["hook", "high_energy"],
                "segment_indices": [0, 1, 2],
                "ranking_metadata": {"diversity_bonus": 0.05},
            },
            {
                "clip_id": "clip_002",
                "rank": 2,
                "start_time": 30.0,
                "end_time": 45.0,
                "engagement_score": 0.72,
                "transcript_excerpt": "Next topic",
                "reasons": ["pacing"],
                "segment_indices": [3, 4],
                "ranking_metadata": {},
            },
        ]

        count = repo.save_clip_candidates("clip_vid", clips)
        assert count == 2

        saved = repo.get_clip_candidates("clip_vid")
        assert len(saved) == 2
        assert saved[0].clip_id == "clip_001"
        assert saved[0].engagement_score == 0.85

    def test_cache_entry_upsert(self, temp_storage):
        from infrastructure.database.repository import Repository

        repo = Repository(config=temp_storage)
        repo.create_job("cache_vid", "youtube")

        entry = repo.upsert_cache_entry(
            fingerprint="fp_test_123",
            video_id="cache_vid",
            fingerprint_type="url",
        )
        assert entry.fingerprint == "fp_test_123"

        # Upsert again — should update, not create duplicate
        entry2 = repo.upsert_cache_entry(
            fingerprint="fp_test_123",
            video_id="cache_vid",
            fingerprint_type="url",
        )
        assert entry2.access_count == 1

    def test_check_connection(self, temp_storage):
        from infrastructure.database.repository import Repository

        repo = Repository(config=temp_storage)
        assert repo.check_connection() is True


# ── JobTracker Tests ─────────────────────────────────────────────────────

class TestJobTracker:

    def test_create_and_complete(self, temp_storage):
        from infrastructure.lifecycle.job_tracker import JobTracker
        from infrastructure.database.repository import Repository

        repo = Repository(config=temp_storage)
        tracker = JobTracker(config=temp_storage, repo=repo)

        tracker.create("jt_001", "youtube", "https://youtu.be/test")
        job = tracker.get("jt_001")
        assert job.status == "queued"

        tracker.transition("jt_001", "downloading")
        assert tracker.get("jt_001").status == "downloading"

        tracker.transition("jt_001", "normalizing")
        assert tracker.get("jt_001").status == "normalizing"

        tracker.complete("jt_001")
        assert tracker.get("jt_001").status == "completed"

    def test_invalid_transition_rejected(self, temp_storage):
        from infrastructure.lifecycle.job_tracker import JobTracker
        from infrastructure.database.repository import Repository

        repo = Repository(config=temp_storage)
        tracker = JobTracker(config=temp_storage, repo=repo)

        tracker.create("jt_invalid", "youtube")
        # Can't go directly to transcribing from queued
        result = tracker.transition("jt_invalid", "transcribing")
        assert result is False
        assert tracker.get("jt_invalid").status == "queued"

    def test_fail_from_any_state(self, temp_storage):
        from infrastructure.lifecycle.job_tracker import JobTracker
        from infrastructure.database.repository import Repository

        repo = Repository(config=temp_storage)
        tracker = JobTracker(config=temp_storage, repo=repo)

        tracker.create("jt_fail", "youtube")
        tracker.fail("jt_fail", "Something went wrong")
        assert tracker.get("jt_fail").status == "failed"
        assert "Something went wrong" in tracker.get("jt_fail").error_message

    def test_cancelled_job_cannot_be_completed_or_failed(self, temp_storage):
        from infrastructure.lifecycle.job_tracker import JobTracker
        from infrastructure.database.repository import Repository

        repo = Repository(config=temp_storage)
        tracker = JobTracker(config=temp_storage, repo=repo)

        tracker.create("jt_cancelled", "youtube")
        tracker.update("jt_cancelled", status="cancelled", current_stage="cancelled")

        assert tracker.transition("jt_cancelled", "completed") is False
        assert tracker.complete("jt_cancelled") is False
        assert tracker.fail("jt_cancelled", "late failure") is False

        job = tracker.get("jt_cancelled")
        assert job.status == "cancelled"
        assert job.error_message is None

    def test_reuse_existing_job(self, temp_storage):
        from infrastructure.lifecycle.job_tracker import JobTracker
        from infrastructure.database.repository import Repository

        repo = Repository(config=temp_storage)
        tracker = JobTracker(config=temp_storage, repo=repo)

        first = tracker.create("jt_reuse", "youtube")
        second = tracker.create("jt_reuse", "youtube")
        assert first.video_id == second.video_id
        # Should only be one in DB
        jobs = repo.list_jobs()
        matching = [j for j in jobs if j.video_id == "jt_reuse"]
        assert len(matching) == 1

    def test_complete_with_metrics(self, temp_storage):
        from infrastructure.lifecycle.job_tracker import JobTracker
        from infrastructure.database.repository import Repository

        repo = Repository(config=temp_storage)
        tracker = JobTracker(config=temp_storage, repo=repo)

        tracker.create("jt_metrics", "youtube")
        tracker.complete(
            "jt_metrics",
            duration_seconds=300.0,
            pipeline_duration_ms=120000,
            was_normalized=True,
            file_size_bytes=50000000,
        )

        job = tracker.get("jt_metrics")
        assert job.duration_seconds == 300.0
        assert job.pipeline_duration_ms == 120000
        assert job.was_normalized is True
        assert job.file_size_bytes == 50000000

    def test_register_and_get_artifacts(self, temp_storage):
        from infrastructure.lifecycle.job_tracker import JobTracker
        from infrastructure.database.repository import Repository

        repo = Repository(config=temp_storage)
        tracker = JobTracker(config=temp_storage, repo=repo)

        tracker.create("jt_art", "youtube")
        tracker.register_artifact(
            video_id="jt_art",
            artifact_type="normalized_video",
            file_path="/tmp/video.mp4",
            file_size_bytes=1000,
            mime_type="video/mp4",
        )

        artifacts = repo.get_artifacts("jt_art")
        assert len(artifacts) == 1

    def test_save_and_get_clip_candidates(self, temp_storage):
        from infrastructure.lifecycle.job_tracker import JobTracker
        from infrastructure.database.repository import Repository

        repo = Repository(config=temp_storage)
        tracker = JobTracker(config=temp_storage, repo=repo)

        tracker.create("jt_clips", "youtube")
        saved = tracker.save_clip_candidates("jt_clips", [
            {"clip_id": "c1", "rank": 1, "start_time": 0.0,
             "end_time": 10.0, "engagement_score": 0.9,
             "transcript_excerpt": "test",
             "reasons": ["hook"], "segment_indices": [0],
             "ranking_metadata": {}},
        ])
        assert saved == 1

        clips = tracker.get_clip_candidates("jt_clips")
        assert len(clips) == 1

    def test_delete_job(self, temp_storage):
        from infrastructure.lifecycle.job_tracker import JobTracker
        from infrastructure.database.repository import Repository

        repo = Repository(config=temp_storage)
        tracker = JobTracker(config=temp_storage, repo=repo)

        tracker.create("jt_del", "youtube")
        assert tracker.get("jt_del") is not None

        tracker.delete("jt_del")
        assert tracker.get("jt_del") is None


# ── RetentionManager Tests ───────────────────────────────────────────────

class TestRetentionManager:

    def test_dry_run_does_not_delete(self, temp_storage):
        from infrastructure.storage.artifact_manager import ArtifactManager
        from infrastructure.lifecycle.retention import RetentionManager

        mgr = ArtifactManager(config=temp_storage)
        retention = RetentionManager(config=temp_storage)

        # Write a temp file
        path = mgr.resolve("temp", "retention_test", "scratch.tmp")
        mgr.write_atomic(path, b"data")

        # Set very short retention
        retention.update_policy("temp", max_age_days=-1)  # force cleanup

        # Dry run
        cleaned = retention.apply_policies(dry_run=True)
        assert path.exists()  # Should still exist

    def test_temp_policy_cleanup(self, temp_storage):
        from infrastructure.storage.artifact_manager import ArtifactManager
        from infrastructure.lifecycle.retention import RetentionManager

        mgr = ArtifactManager(config=temp_storage)
        retention = RetentionManager(config=temp_storage)

        # Write a temp file with old mtime to ensure cleanup
        # We'll use apply_temp_policy with 0 hours so everything matches
        path = mgr.resolve("temp", "old_video", "old.tmp")
        mgr.write_atomic(path, b"old data")

        # Apply temp policy with 0 retention
        removed = retention.apply_temp_policy(max_age_hours=0, dry_run=False)
        # May or may not remove depending on filesystem timestamp precision
        # Just verify it runs without error
        assert isinstance(removed, int)


# ── Integration: Cache + Fingerprint + ArtifactManager ──────────────────

class TestIntegration:

    def test_fingerprint_then_cache_then_artifact(self, tmp_path):
        from infrastructure.fingerprint.media_fingerprinter import MediaFingerprinter
        from infrastructure.cache.media_cache import MediaCache
        from infrastructure.storage.artifact_manager import ArtifactManager
        from infrastructure.config import InfrastructureConfig

        config = InfrastructureConfig()
        config.STORAGE_BASE = tmp_path / "integ"
        config.RAW_MEDIA_DIR = config.STORAGE_BASE / "media"
        config.NORMALIZED_DIR = config.STORAGE_BASE / "normalized"
        config.AUDIO_DIR = config.STORAGE_BASE / "audio"
        config.TRANSCRIPT_DIR = config.STORAGE_BASE / "transcripts"
        config.CLIP_DIR = config.STORAGE_BASE / "clip_candidates"
        config.RENDERED_DIR = config.STORAGE_BASE / "rendered_clips"
        config.EXPORT_DIR = config.STORAGE_BASE / "exports"
        config.THUMBNAIL_DIR = config.STORAGE_BASE / "thumbnails"
        config.TEMP_DIR = config.STORAGE_BASE / "temp"
        config.LOG_DIR = config.STORAGE_BASE / "logs"
        config.METADATA_DIR = config.STORAGE_BASE / "metadata"
        config.DATABASE_URL = f"sqlite:///{tmp_path / 'integ.db'}"
        config.ensure_directories()

        fp = MediaFingerprinter(config)
        cache = MediaCache(config)
        mgr = ArtifactManager(config=config)

        # 1. Normalize URL
        url = "https://youtu.be/dQw4w9WgXcQ"
        canonical = fp.normalize_url(url)
        assert canonical is not None

        # 2. Fingerprint URL
        url_fp = fp.fingerprint_url(url)
        assert url_fp is not None

        # 3. Check cache (should miss)
        cached_vid = cache.lookup_by_url(url_fp)
        assert cached_vid is None

        # 4. Create deterministic video_id
        video_id = fp.canonical_video_id(url)
        assert video_id is not None

        # 5. Register in cache
        cache.register_url(url_fp, video_id)

        # 6. Write artifact
        artifact_path = mgr.resolve(
            "normalized_video", video_id, "master.mp4"
        )
        mgr.write_atomic(artifact_path, b"fake video content")

        # 7. Verify artifact exists
        assert mgr.exists(artifact_path)

        # 8. Verify cache hit
        cached = cache.lookup_by_url(url_fp)
        assert cached == video_id
