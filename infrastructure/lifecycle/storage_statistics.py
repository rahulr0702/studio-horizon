from __future__ import annotations

from typing import Optional

from ..config import InfrastructureConfig, default_infra_config
from ..observability.storage_logger import StorageLogger, default_storage_logger
from .asset_registry import AssetRegistry, default_asset_registry
from .models import AssetType, StorageSummary


class StorageStatistics:
    def __init__(
        self,
        registry: AssetRegistry = default_asset_registry,
        logger: StorageLogger = default_storage_logger,
        config: InfrastructureConfig = default_infra_config,
    ) -> None:
        self._registry = registry
        self._logger = logger
        self._config = config

    def summarize_by_type(self, artifact_type: AssetType) -> StorageSummary:
        assets = self._registry.scan_type(artifact_type)
        video_ids = set()

        total_size = 0
        for a in assets:
            total_size += a.size_bytes
            video_ids.add(a.video_id)

        return StorageSummary(
            artifact_type=artifact_type,
            file_count=len(assets),
            total_size_bytes=total_size,
            video_count=len(video_ids),
        )

    def summarize_all(self) -> dict[str, StorageSummary]:
        summaries: dict[str, StorageSummary] = {}
        for at in AssetType:
            summary = self.summarize_by_type(at)
            summaries[at.value] = summary
        return summaries

    def total_storage(self) -> int:
        summaries = self.summarize_all()
        return sum(s.total_size_bytes for s in summaries.values())

    def summarize_video(self, video_id: str) -> dict[str, StorageSummary]:
        summaries: dict[str, StorageSummary] = {}
        for at in AssetType:
            assets = self._registry.scan_video(video_id, artifact_types=[at])
            if not assets:
                continue
            total_size = sum(a.size_bytes for a in assets)
            summaries[at.value] = StorageSummary(
                artifact_type=at,
                file_count=len(assets),
                total_size_bytes=total_size,
                video_count=1,
            )
        return summaries

    def get_largest_assets(
        self,
        n: int = 10,
        artifact_type: Optional[AssetType] = None,
    ) -> list[tuple]:
        if artifact_type:
            assets = self._registry.scan_type(artifact_type)
        else:
            assets = self._registry.scan_all()

        sorted_assets = sorted(assets, key=lambda a: a.size_bytes, reverse=True)
        return [
            (a.path, a.size_bytes, a.artifact_type.value, a.video_id)
            for a in sorted_assets[:n]
        ]


# Module-level default
default_storage_statistics = StorageStatistics()
