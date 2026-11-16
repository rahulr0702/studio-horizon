from __future__ import annotations

import hashlib
from datetime import datetime
from pathlib import Path
from typing import Optional

from ..config import InfrastructureConfig, default_infra_config
from ..observability.storage_logger import StorageLogger, default_storage_logger
from ..storage.path_resolver import PathResolver, default_resolver
from .models import AssetDescriptor, AssetType


class AssetRegistry:
    def __init__(
        self,
        config: InfrastructureConfig = default_infra_config,
        resolver: Optional[PathResolver] = None,
        logger: StorageLogger = default_storage_logger,
    ) -> None:
        self._config = config
        self._resolver = resolver or PathResolver(config)
        self._logger = logger

    def scan_video(
        self,
        video_id: str,
        artifact_types: Optional[list[AssetType]] = None,
        compute_hash: bool = False,
    ) -> list[AssetDescriptor]:
        types = artifact_types or list(AssetType)
        assets: list[AssetDescriptor] = []

        for at in types:
            try:
                dir_path = self._resolver.resolve_dir(at.value, video_id)
            except ValueError:
                continue

            if not dir_path.exists():
                continue

            for file_path in sorted(dir_path.iterdir()):
                if not file_path.is_file():
                    continue
                desc = self._build_descriptor(at, video_id, file_path, compute_hash)
                if desc is not None:
                    assets.append(desc)

        return assets

    def scan_all(
        self,
        artifact_types: Optional[list[AssetType]] = None,
        compute_hash: bool = False,
    ) -> list[AssetDescriptor]:
        types = artifact_types or list(AssetType)
        all_assets: list[AssetDescriptor] = []

        for at in types:
            try:
                video_dirs = self._resolver.all_video_dirs(at.value)
            except ValueError:
                continue

            for video_dir in video_dirs:
                if not video_dir.exists():
                    continue
                video_id = video_dir.name
                for file_path in sorted(video_dir.iterdir()):
                    if not file_path.is_file():
                        continue
                    desc = self._build_descriptor(at, video_id, file_path, compute_hash)
                    if desc is not None:
                        all_assets.append(desc)

        return all_assets

    def scan_type(
        self,
        artifact_type: AssetType,
        compute_hash: bool = False,
    ) -> list[AssetDescriptor]:
        return self.scan_all(artifact_types=[artifact_type], compute_hash=compute_hash)

    def get_video_ids(self, artifact_type: AssetType) -> list[str]:
        try:
            dirs = self._resolver.all_video_dirs(artifact_type.value)
        except ValueError:
            return []
        return [d.name for d in dirs if d.is_dir()]

    def find_asset(
        self,
        artifact_type: AssetType,
        video_id: str,
        filename: str,
    ) -> Optional[AssetDescriptor]:
        try:
            path = self._resolver.resolve(artifact_type.value, video_id, filename)
        except ValueError:
            return None
        if not path.exists():
            return None
        return self._build_descriptor(artifact_type, video_id, path, compute_hash=False)

    def asset_exists(self, artifact_type: AssetType, video_id: str, filename: str) -> bool:
        try:
            path = self._resolver.resolve(artifact_type.value, video_id, filename)
        except ValueError:
            return False
        return path.exists()

    def count_by_type(self, artifact_type: AssetType) -> int:
        return len(self.get_video_ids(artifact_type))

    def _build_descriptor(
        self,
        artifact_type: AssetType,
        video_id: str,
        file_path: Path,
        compute_hash: bool,
    ) -> Optional[AssetDescriptor]:
        try:
            stat = file_path.stat()
            sha = None
            if compute_hash:
                try:
                    h = hashlib.sha256()
                    with open(file_path, "rb") as f:
                        for chunk in iter(lambda: f.read(65536), b""):
                            h.update(chunk)
                    sha = h.hexdigest()
                except Exception:
                    pass

            return AssetDescriptor(
                artifact_type=artifact_type,
                video_id=video_id,
                filename=file_path.name,
                path=file_path,
                size_bytes=stat.st_size,
                sha256=sha,
                modified_at=datetime.fromtimestamp(stat.st_mtime) if hasattr(stat, "st_mtime") else None,
            )
        except Exception:
            return None


# Module-level default
default_asset_registry = AssetRegistry()


