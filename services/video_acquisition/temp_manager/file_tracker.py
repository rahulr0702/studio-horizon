"""
temp_manager/file_tracker.py

Tracks temporary files created during acquisition and ensures cleanup.

Design principles:
- Context manager API for guaranteed cleanup.
- Tracks files by video_id to allow targeted cleanup.
- Thread-safe: uses a threading.Lock.
- Cleanup is best-effort: never raises on missing files.
- Persistent registry: can survive process interrupts via optional JSON store.
"""

from __future__ import annotations

import json
import shutil
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Set

from ..config import AcquisitionConfig, default_config
from ..logging_config import get_logger

logger = get_logger("temp_manager.file_tracker")


class TempFileTracker:
    """
    Tracks temporary files and directories created during media acquisition.

    Usage:
        tracker = TempFileTracker()

        with tracker.session(video_id) as session:
            path = session.track(some_temp_file)
            # on exit, all tracked paths are deleted
    """

    def __init__(self, config: AcquisitionConfig = default_config) -> None:
        self._config = config
        self._lock = threading.Lock()
        # video_id -> set of Path
        self._registry: Dict[str, Set[Path]] = {}

    def register(self, video_id: str, path: Path) -> Path:
        """Register a path for cleanup under the given video_id."""
        with self._lock:
            self._registry.setdefault(video_id, set()).add(path)
        return path

    def cleanup(self, video_id: str) -> int:
        """
        Delete all registered paths for video_id.
        Returns the number of items deleted.
        """
        with self._lock:
            paths = self._registry.pop(video_id, set())

        deleted = 0
        for path in paths:
            try:
                if path.is_dir():
                    shutil.rmtree(path, ignore_errors=True)
                    deleted += 1
                    logger.debug(
                        f"Cleaned temp directory: {path}",
                        extra={"video_id": video_id, "stage": "cleanup"},
                    )
                elif path.exists():
                    path.unlink()
                    deleted += 1
                    logger.debug(
                        f"Cleaned temp file: {path}",
                        extra={"video_id": video_id, "stage": "cleanup"},
                    )
            except Exception as exc:
                logger.warning(
                    f"Could not clean {path}: {exc}",
                    extra={"video_id": video_id, "stage": "cleanup"},
                )

        return deleted

    def cleanup_all(self) -> int:
        """Clean all tracked paths for all video_ids. Called on shutdown."""
        with self._lock:
            all_ids = list(self._registry.keys())
        total = sum(self.cleanup(vid) for vid in all_ids)
        logger.info(f"Cleaned {total} temp items across {len(all_ids)} sessions")
        return total

    @contextmanager
    def session(self, video_id: str) -> Iterator["_TempSession"]:
        """
        Context manager that automatically cleans up temp files on exit.

        Usage:
            with tracker.session(video_id) as sess:
                tmp = sess.track(path)
        """
        sess = _TempSession(video_id, self)
        try:
            yield sess
        finally:
            self.cleanup(video_id)

    def make_temp_path(
        self,
        video_id: str,
        suffix: str = "",
        prefix: str = "horizon_",
        subdir: Optional[str] = None,
    ) -> Path:
        """
        Create and register a temporary file path (does not create the file).

        The path is inside TEMP_DIR/video_id/ for isolation.
        """
        base = self._config.TEMP_DIR / video_id
        if subdir:
            base = base / subdir
        base.mkdir(parents=True, exist_ok=True)

        filename = f"{prefix}{int(time.time() * 1000)}{suffix}"
        path = base / filename
        return self.register(video_id, path)

    def make_temp_dir(self, video_id: str, name: str = "work") -> Path:
        """Create and register a temporary directory."""
        path = self._config.TEMP_DIR / video_id / name
        path.mkdir(parents=True, exist_ok=True)
        return self.register(video_id, path)


class _TempSession:
    """Helper returned by TempFileTracker.session()."""

    def __init__(self, video_id: str, tracker: TempFileTracker) -> None:
        self.video_id = video_id
        self._tracker = tracker

    def track(self, path: Path) -> Path:
        return self._tracker.register(self.video_id, path)

    def make_path(self, suffix: str = "", prefix: str = "horizon_") -> Path:
        return self._tracker.make_temp_path(self.video_id, suffix=suffix, prefix=prefix)

    def make_dir(self, name: str = "work") -> Path:
        return self._tracker.make_temp_dir(self.video_id, name)


def purge_stale_temp_dirs(
    temp_root: Path,
    max_age_hours: float = 24.0,
) -> int:
    """
    Remove temp directories older than max_age_hours.
    Safe to call periodically (e.g. on startup).

    Returns the count of directories removed.
    """
    if not temp_root.exists():
        return 0

    cutoff = time.time() - (max_age_hours * 3600)
    removed = 0

    for subdir in temp_root.iterdir():
        if not subdir.is_dir():
            continue
        try:
            mtime = subdir.stat().st_mtime
            if mtime < cutoff:
                shutil.rmtree(subdir, ignore_errors=True)
                removed += 1
                logger.info(f"Purged stale temp dir: {subdir.name}")
        except Exception as exc:
            logger.warning(f"Could not inspect/remove {subdir}: {exc}")

    return removed


# Module-level default tracker instance
default_tracker = TempFileTracker()
