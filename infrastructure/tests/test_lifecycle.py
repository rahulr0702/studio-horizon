from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from infrastructure.config import InfrastructureConfig
from infrastructure.storage.path_resolver import PathResolver
from infrastructure.storage.artifact_manager import ArtifactManager


@pytest.fixture
def storage_config(tmp_path):
    """Set up a temporary storage base with all directories."""
    config = InfrastructureConfig()
    config.STORAGE_BASE = tmp_path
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


def _write_test_artifact(config, artifact_type, video_id, filename, content=b"data"):
    from infrastructure.storage.path_resolver import PathResolver

    resolver = PathResolver(config)
    mgr = ArtifactManager(config=config, resolver=resolver)
    path = mgr.resolve(artifact_type, video_id, filename)
    mgr.write_atomic(path, content)
    return path


class TestAssetRegistry:
    def test_scan_video_returns_all_artifacts(self, storage_config):
        from infrastructure.lifecycle.asset_registry import AssetRegistry

        registry = AssetRegistry(config=storage_config)
        vid = "abc123def456"

        _write_test_artifact(storage_config, "temp", vid, "scratch.tmp")
        _write_test_artifact(storage_config, "metadata", vid, "meta.json")

        assets = registry.scan_video(vid)
        types = {a.artifact_type.value for a in assets}
        assert "temp" in types
        assert "metadata" in types
        assert len(assets) == 2

    def test_scan_video_empty_returns_empty_list(self, storage_config):
        from infrastructure.lifecycle.asset_registry import AssetRegistry

        registry = AssetRegistry(config=storage_config)
        assets = registry.scan_video("nonexistent")
        assert assets == []

    def test_scan_all_returns_all_videos(self, storage_config):
        from infrastructure.lifecycle.asset_registry import AssetRegistry

        registry = AssetRegistry(config=storage_config)
        _write_test_artifact(storage_config, "temp", "vid1", "f1.tmp")
        _write_test_artifact(storage_config, "temp", "vid2", "f2.tmp")

        assets = registry.scan_all()
        vid_ids = {a.video_id for a in assets if a.artifact_type.value == "temp"}
        assert "vid1" in vid_ids
        assert "vid2" in vid_ids

    def test_scan_type_returns_only_that_type(self, storage_config):
        from infrastructure.lifecycle.asset_registry import AssetRegistry
        from infrastructure.lifecycle.models import AssetType

        registry = AssetRegistry(config=storage_config)
        vid = "type_test"
        _write_test_artifact(storage_config, "temp", vid, "f.tmp")
        _write_test_artifact(storage_config, "thumbnail", vid, "thumb.jpg")

        temps = registry.scan_type(AssetType.TEMP)
        assert all(a.artifact_type == AssetType.TEMP for a in temps)
        assert len(temps) == 1

    def test_find_asset_returns_descriptor(self, storage_config):
        from infrastructure.lifecycle.asset_registry import AssetRegistry
        from infrastructure.lifecycle.models import AssetType

        registry = AssetRegistry(config=storage_config)
        vid = "find_test"
        _write_test_artifact(storage_config, "temp", vid, "target.tmp", b"hello")

        desc = registry.find_asset(AssetType.TEMP, vid, "target.tmp")
        assert desc is not None
        assert desc.filename == "target.tmp"
        assert desc.size_bytes == 5
        assert desc.video_id == vid

    def test_find_asset_nonexistent_returns_none(self, storage_config):
        from infrastructure.lifecycle.asset_registry import AssetRegistry
        from infrastructure.lifecycle.models import AssetType

        registry = AssetRegistry(config=storage_config)
        desc = registry.find_asset(AssetType.TEMP, "no_vid", "nope.tmp")
        assert desc is None

    def test_asset_exists(self, storage_config):
        from infrastructure.lifecycle.asset_registry import AssetRegistry
        from infrastructure.lifecycle.models import AssetType

        registry = AssetRegistry(config=storage_config)
        vid = "exist_test"
        _write_test_artifact(storage_config, "temp", vid, "exists.tmp")

        assert registry.asset_exists(AssetType.TEMP, vid, "exists.tmp") is True
        assert registry.asset_exists(AssetType.TEMP, vid, "missing.tmp") is False

    def test_get_video_ids(self, storage_config):
        from infrastructure.lifecycle.asset_registry import AssetRegistry
        from infrastructure.lifecycle.models import AssetType

        registry = AssetRegistry(config=storage_config)
        _write_test_artifact(storage_config, "temp", "vid_a", "f.tmp")
        _write_test_artifact(storage_config, "temp", "vid_b", "f.tmp")

        ids = registry.get_video_ids(AssetType.TEMP)
        assert "vid_a" in ids
        assert "vid_b" in ids

    def test_count_by_type(self, storage_config):
        from infrastructure.lifecycle.asset_registry import AssetRegistry
        from infrastructure.lifecycle.models import AssetType

        registry = AssetRegistry(config=storage_config)
        _write_test_artifact(storage_config, "temp", "v1", "f.tmp")
        _write_test_artifact(storage_config, "temp", "v2", "f.tmp")
        _write_test_artifact(storage_config, "temp", "v3", "f.tmp")

        assert registry.count_by_type(AssetType.TEMP) == 3


class TestAssetModels:
    def test_asset_type_enum_values(self):
        from infrastructure.lifecycle.models import AssetType

        assert AssetType.RAW_MEDIA.value == "raw_media"
        assert AssetType.NORMALIZED_VIDEO.value == "normalized_video"
        assert AssetType.RENDERED_CLIP.value == "rendered_clip"
        assert AssetType.EXPORT.value == "export"
        assert len(AssetType) == 13

    def test_asset_descriptor_creation(self):
        from infrastructure.lifecycle.models import AssetDescriptor, AssetType

        desc = AssetDescriptor(
            artifact_type=AssetType.NORMALIZED_VIDEO,
            video_id="test123",
            filename="master.mp4",
            path=Path("/tmp/master.mp4"),
            size_bytes=1024,
            sha256="abc123",
        )
        assert desc.artifact_type == AssetType.NORMALIZED_VIDEO
        assert desc.video_id == "test123"
        assert desc.size_bytes == 1024

    def test_all_asset_relationships(self):
        from infrastructure.lifecycle.models import ALL_ASSET_RELATIONSHIPS, AssetType

        deps = {r.dependent.value: r.dependency.value for r in ALL_ASSET_RELATIONSHIPS}
        assert deps["rendered_clip"] == "clip_candidates"
        assert deps["normalized_video"] == "raw_media"
        assert len(ALL_ASSET_RELATIONSHIPS) == 11

    def test_cleanup_result_aggregation(self):
        from infrastructure.lifecycle.models import CleanupResult, CleanupAction, AssetDescriptor, AssetType
        from pathlib import Path

        desc = AssetDescriptor(
            artifact_type=AssetType.TEMP,
            video_id="v1",
            filename="f.tmp",
            path=Path("/tmp/f.tmp"),
        )

        result = CleanupResult(
            total_found=1,
            total_removed=1,
            dry_run=False,
            actions=[CleanupAction(asset=desc, reason="deleted", dry_run=False)],
        )
        assert result.total_removed == 1
        assert result.total_found == 1
        assert result.dry_run is False

    def test_storage_summary_aggregation(self):
        from infrastructure.lifecycle.models import AssetType, StorageSummary

        summary = StorageSummary(
            artifact_type=AssetType.TEMP,
            file_count=5,
            total_size_bytes=10000,
            video_count=2,
        )
        assert summary.file_count == 5
        assert summary.total_size_bytes == 10000

    def test_dependency_validation_result(self):
        from infrastructure.lifecycle.models import DependencyValidationResult, AssetType

        result = DependencyValidationResult(
            asset_type=AssetType.RAW_MEDIA,
            video_id="test",
            has_dependents=True,
            dependent_types=[AssetType.NORMALIZED_VIDEO],
            is_valid=False,
            message="Has dependents",
        )
        assert result.is_valid is False
        assert result.has_dependents is True


class TestDependencyValidator:
    def test_get_dependents_rendered_clip(self):
        from infrastructure.lifecycle.dependency_validator import DependencyValidator
        from infrastructure.lifecycle.models import AssetType

        validator = DependencyValidator()
        deps = validator.get_dependents(AssetType.NORMALIZED_VIDEO)
        assert AssetType.RENDERED_CLIP in deps
        assert AssetType.AUDIO in deps
        assert AssetType.CLIP_CANDIDATES in deps
        assert AssetType.THUMBNAIL in deps

    def test_get_dependencies(self):
        from infrastructure.lifecycle.dependency_validator import DependencyValidator
        from infrastructure.lifecycle.models import AssetType

        validator = DependencyValidator()
        deps = validator.get_dependencies(AssetType.RENDERED_CLIP)
        assert AssetType.NORMALIZED_VIDEO in deps
        assert AssetType.CLIP_CANDIDATES in deps

    def test_validate_deletion_no_dependents(self, storage_config):
        from infrastructure.lifecycle.dependency_validator import DependencyValidator
        from infrastructure.lifecycle.models import AssetType
        from infrastructure.lifecycle.asset_registry import AssetRegistry

        registry = AssetRegistry(config=storage_config)
        validator = DependencyValidator(registry=registry)
        vid = "no_dep"

        result = validator.validate_deletion(AssetType.TEMP, vid)
        assert result.is_valid is True
        assert result.has_dependents is False

    def test_validate_deletion_with_dependents(self, storage_config):
        from infrastructure.lifecycle.dependency_validator import DependencyValidator
        from infrastructure.lifecycle.models import AssetType
        from infrastructure.lifecycle.asset_registry import AssetRegistry

        registry = AssetRegistry(config=storage_config)
        validator = DependencyValidator(registry=registry)
        vid = "has_dep"

        _write_test_artifact(storage_config, "rendered_clip", vid, "clip.mp4")

        # rendered_clip depends on clip_candidates — so deleting clip_candidates
        # should be blocked when rendered_clip exists
        result = validator.validate_deletion(AssetType.CLIP_CANDIDATES, vid)
        assert result.is_valid is False
        assert result.has_dependents is True
        assert AssetType.RENDERED_CLIP in result.dependent_types

        _write_test_artifact(storage_config, "clip_candidates", vid, "clip.json")
        _write_test_artifact(storage_config, "normalized_video", vid, "master.mp4")

        # normalized_video has rendered_clip and clip_candidates as dependents
        result = validator.validate_deletion(AssetType.NORMALIZED_VIDEO, vid)
        assert result.has_dependents is True
        assert AssetType.RENDERED_CLIP in result.dependent_types
        assert AssetType.CLIP_CANDIDATES in result.dependent_types


class TestCleanupEngine:
    def test_delete_asset_dry_run(self, storage_config):
        from infrastructure.lifecycle.cleanup_engine import CleanupEngine
        from infrastructure.lifecycle.asset_registry import AssetRegistry
        from infrastructure.lifecycle.models import AssetType

        registry = AssetRegistry(config=storage_config)
        engine = CleanupEngine(registry=registry)
        vid = "dry_test"
        path = _write_test_artifact(storage_config, "temp", vid, "scratch.tmp")

        desc = registry.find_asset(AssetType.TEMP, vid, "scratch.tmp")
        assert desc is not None

        action = engine.delete_asset(desc, dry_run=True)
        assert action.dry_run is True
        assert path.exists()

    def test_delete_asset_actual(self, storage_config):
        from infrastructure.lifecycle.cleanup_engine import CleanupEngine
        from infrastructure.lifecycle.asset_registry import AssetRegistry
        from infrastructure.lifecycle.models import AssetType

        registry = AssetRegistry(config=storage_config)
        engine = CleanupEngine(registry=registry)
        vid = "real_del"
        path = _write_test_artifact(storage_config, "temp", vid, "delete.tmp")

        desc = registry.find_asset(AssetType.TEMP, vid, "delete.tmp")
        assert desc is not None

        action = engine.delete_asset(desc, dry_run=False)
        assert action.dry_run is False
        assert action.reason == "deleted"
        assert not path.exists()

    def test_delete_video_assets(self, storage_config):
        from infrastructure.lifecycle.cleanup_engine import CleanupEngine
        from infrastructure.lifecycle.asset_registry import AssetRegistry
        from infrastructure.lifecycle.models import AssetType

        registry = AssetRegistry(config=storage_config)
        engine = CleanupEngine(registry=registry)
        vid = "vid_del"

        _write_test_artifact(storage_config, "temp", vid, "a.tmp")
        _write_test_artifact(storage_config, "temp", vid, "b.tmp")

        result = engine.delete_video_assets(vid, dry_run=False)
        assert result.total_found == 2
        assert result.total_removed == 2

    def test_delete_video_directory_dry_run(self, storage_config):
        from infrastructure.lifecycle.cleanup_engine import CleanupEngine
        from infrastructure.lifecycle.asset_registry import AssetRegistry
        from infrastructure.lifecycle.models import AssetType

        registry = AssetRegistry(config=storage_config)
        engine = CleanupEngine(registry=registry)
        vid = "dir_dry"
        _write_test_artifact(storage_config, "temp", vid, "f.tmp")

        result = engine.delete_video_directory(vid, AssetType.TEMP, dry_run=True)
        assert result.dry_run is True

        # Directory should still exist
        from infrastructure.storage.path_resolver import PathResolver
        resolver = PathResolver(storage_config)
        dir_path = resolver.resolve_dir("temp", vid)
        assert dir_path.exists()

    def test_purge_video_dry_run(self, storage_config):
        from infrastructure.lifecycle.cleanup_engine import CleanupEngine
        from infrastructure.lifecycle.asset_registry import AssetRegistry

        registry = AssetRegistry(config=storage_config)
        engine = CleanupEngine(registry=registry)
        vid = "purge_dry"
        _write_test_artifact(storage_config, "temp", vid, "f1.tmp")
        _write_test_artifact(storage_config, "temp", vid, "f2.tmp")

        result = engine.purge_video(vid, dry_run=True)
        assert result.total_found >= 2
        assert result.total_removed == 0

    def test_purge_video_actual(self, storage_config):
        from infrastructure.lifecycle.cleanup_engine import CleanupEngine
        from infrastructure.lifecycle.asset_registry import AssetRegistry

        registry = AssetRegistry(config=storage_config)
        engine = CleanupEngine(registry=registry)
        vid = "purge_real"
        _write_test_artifact(storage_config, "temp", vid, "f1.tmp")
        _write_test_artifact(storage_config, "temp", vid, "f2.tmp")

        result = engine.purge_video(vid, dry_run=False)
        assert result.total_found >= 2
        assert result.total_removed >= 2


class TestStorageStatistics:
    def test_summarize_by_type(self, storage_config):
        from infrastructure.lifecycle.storage_statistics import StorageStatistics
        from infrastructure.lifecycle.asset_registry import AssetRegistry
        from infrastructure.lifecycle.models import AssetType

        registry = AssetRegistry(config=storage_config)
        stats = StorageStatistics(registry=registry)
        vid = "stat_test"

        _write_test_artifact(storage_config, "temp", vid, "f1.tmp", b"12345")
        _write_test_artifact(storage_config, "temp", vid, "f2.tmp", b"67890")

        summary = stats.summarize_by_type(AssetType.TEMP)
        assert summary.file_count == 2
        assert summary.total_size_bytes == 10
        assert summary.video_count == 1

    def test_summarize_all(self, storage_config):
        from infrastructure.lifecycle.storage_statistics import StorageStatistics
        from infrastructure.lifecycle.asset_registry import AssetRegistry

        registry = AssetRegistry(config=storage_config)
        stats = StorageStatistics(registry=registry)

        _write_test_artifact(storage_config, "temp", "v1", "f.tmp")
        _write_test_artifact(storage_config, "thumbnail", "v1", "t.jpg")

        summaries = stats.summarize_all()
        assert "temp" in summaries
        assert "thumbnail" in summaries

    def test_total_storage(self, storage_config):
        from infrastructure.lifecycle.storage_statistics import StorageStatistics
        from infrastructure.lifecycle.asset_registry import AssetRegistry

        registry = AssetRegistry(config=storage_config)
        stats = StorageStatistics(registry=registry)

        _write_test_artifact(storage_config, "temp", "v1", "f.tmp", b"AAAAA")

        total = stats.total_storage()
        assert total >= 5

    def test_summarize_video(self, storage_config):
        from infrastructure.lifecycle.storage_statistics import StorageStatistics
        from infrastructure.lifecycle.asset_registry import AssetRegistry

        registry = AssetRegistry(config=storage_config)
        stats = StorageStatistics(registry=registry)
        vid = "summ_vid"

        _write_test_artifact(storage_config, "temp", vid, "f.tmp")
        _write_test_artifact(storage_config, "metadata", vid, "m.json")

        summaries = stats.summarize_video(vid)
        assert "temp" in summaries
        assert "metadata" in summaries

    def test_get_largest_assets(self, storage_config):
        from infrastructure.lifecycle.storage_statistics import StorageStatistics
        from infrastructure.lifecycle.asset_registry import AssetRegistry

        registry = AssetRegistry(config=storage_config)
        stats = StorageStatistics(registry=registry)

        _write_test_artifact(storage_config, "temp", "v1", "small.tmp", b"1")
        _write_test_artifact(storage_config, "temp", "v2", "large.tmp", b"X" * 100)

        largest = stats.get_largest_assets(n=5)
        assert len(largest) >= 2
        # largest should be first
        assert largest[0][1] >= largest[-1][1]
