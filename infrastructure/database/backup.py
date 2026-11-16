"""Verified SQLite backups and restores.

Procedure (``snapshot``), designed so the source database is never opened:

1. Hash the source ``.db`` / ``-wal`` / ``-shm`` files, copy them byte-for-byte
   into ``<backup>/raw/``, and hash again. Any mismatch (a concurrent writer)
   aborts the backup.
2. Open a *scratch copy* of the raw files (never the original, never the raw
   copy itself) and use SQLite's online backup API to produce one
   self-contained ``<name>.consolidated.db`` with the WAL folded in.
3. Verify: ``PRAGMA integrity_check`` and ``foreign_key_check``, per-table row
   counts and schema identical to the scratch copy.
4. Restore drill: copy the consolidated file to a fresh location, open it,
   and re-check integrity, row counts and schema.
5. Write ``manifest.json`` (hashes, counts, results) and mark every backup file
   read-only. A backup directory is created with ``exist_ok=False``, so an
   existing backup is never overwritten.

PostgreSQL deployments use ``pg_dump`` instead; see ``docs/DATABASE_BACKUP.md``.

CLI -- run the file directly, NOT with ``-m``. Importing the
``infrastructure.database`` package builds the default repository, which
opens and migrates the configured database before a backup could run. This
file imports only the standard library::

    python infrastructure/database/backup.py snapshot data/reeliq/horizon.db
    python infrastructure/database/backup.py restore <backup.db> <new-target.db>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import stat
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

_SIDE_SUFFIXES = ("-wal", "-shm")


class BackupError(RuntimeError):
    """The backup could not be produced or failed verification."""


@dataclass
class BackupResult:
    backup_dir: Path
    consolidated: Path
    source: Path
    created_at: str
    source_hashes: dict[str, str]
    raw_hashes: dict[str, str]
    consolidated_sha256: str
    table_counts: dict[str, int]
    integrity: str
    foreign_key_violations: int
    restore_verified: bool
    notes: list[str] = field(default_factory=list)

    def to_json(self) -> dict:
        data = asdict(self)
        for key in ("backup_dir", "consolidated", "source"):
            data[key] = str(data[key])
        return data


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_files(db_path: Path) -> list[Path]:
    files = [db_path]
    for suffix in _SIDE_SUFFIXES:
        side = db_path.with_name(db_path.name + suffix)
        if side.exists():
            files.append(side)
    return files


def _hash_all(files: list[Path]) -> dict[str, str]:
    return {f.name: sha256_file(f) for f in files}


def inspect_database(path: Path) -> tuple[str, int, dict[str, int], list[str]]:
    """Return (integrity, fk_violations, row counts, normalised schema)."""
    conn = sqlite3.connect(str(path))
    try:
        integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
        fk_violations = len(conn.execute("PRAGMA foreign_key_check").fetchall())
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
        ]
        counts = {
            t: conn.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0] for t in tables
        }
        schema = sorted(
            row[0]
            for row in conn.execute(
                "SELECT sql FROM sqlite_master WHERE sql IS NOT NULL"
            )
        )
        return integrity, fk_violations, counts, schema
    finally:
        conn.close()


def _make_read_only(path: Path) -> None:
    os.chmod(path, stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)


def snapshot(db_path: Path, backup_root: Path, *, label: str = "") -> BackupResult:
    db_path = Path(db_path).resolve()
    if not db_path.is_file():
        raise BackupError(f"Database not found: {db_path}")
    created = datetime.now(timezone.utc)
    stamp = created.strftime("%Y%m%dT%H%M%S%fZ")
    name = f"{db_path.stem}-{stamp}" + (f"-{label}" if label else "")
    backup_dir = Path(backup_root).resolve() / name
    backup_dir.mkdir(parents=True, exist_ok=False)  # never overwrite
    raw_dir = backup_dir / "raw"
    raw_dir.mkdir()

    # 1. Byte-exact raw copy, bracketed by hashes.
    files = _source_files(db_path)
    before = _hash_all(files)
    for f in files:
        shutil.copy2(f, raw_dir / f.name)
    after = _hash_all(files)
    raw_hashes = _hash_all([raw_dir / f.name for f in files])
    if before != after or before != raw_hashes:
        raise BackupError(
            "Source database changed during backup (is the app running?). "
            "Stop all API/worker processes and retry."
        )

    consolidated = backup_dir / f"{db_path.stem}.consolidated.db"
    with tempfile.TemporaryDirectory(prefix="reeliq-backup-") as tmp:
        # 2. Consolidate from a scratch copy so neither source nor raw is opened.
        work = Path(tmp) / db_path.name
        for f in files:
            shutil.copy2(raw_dir / f.name, Path(tmp) / f.name)
        src = sqlite3.connect(str(work))
        dst = sqlite3.connect(str(consolidated))
        try:
            src.backup(dst)
            dst.execute("PRAGMA journal_mode=DELETE")
            dst.commit()
        finally:
            dst.close()
            src.close()

        # 3. Verify the consolidated file against the scratch copy.
        ref_integrity, _, ref_counts, ref_schema = inspect_database(work)
        integrity, fk_violations, counts, schema = inspect_database(consolidated)
        if integrity != "ok" or ref_integrity != "ok":
            raise BackupError(f"Integrity check failed: backup={integrity} source={ref_integrity}")
        if counts != ref_counts or schema != ref_schema:
            raise BackupError("Backup does not match the source (row counts or schema differ)")

        # 4. Restore drill into a fresh location.
        drill = Path(tmp) / "restore-drill.db"
        shutil.copy2(consolidated, drill)
        r_integrity, _, r_counts, r_schema = inspect_database(drill)
        restore_ok = r_integrity == "ok" and r_counts == counts and r_schema == schema
        if not restore_ok:
            raise BackupError("Restore drill failed")

    notes = []
    if fk_violations:
        notes.append(f"{fk_violations} pre-existing foreign-key violations (data unchanged)")
    result = BackupResult(
        backup_dir=backup_dir,
        consolidated=consolidated,
        source=db_path,
        created_at=created.isoformat(),
        source_hashes=before,
        raw_hashes=raw_hashes,
        consolidated_sha256=sha256_file(consolidated),
        table_counts=counts,
        integrity=integrity,
        foreign_key_violations=fk_violations,
        restore_verified=restore_ok,
        notes=notes,
    )
    manifest = backup_dir / "manifest.json"
    manifest.write_text(json.dumps(result.to_json(), indent=2), encoding="utf-8")

    # 5. Read-only, so later tooling cannot silently overwrite the backup.
    for path in [*raw_dir.iterdir(), consolidated, manifest]:
        _make_read_only(path)
    return result


def restore(backup_file: Path, target: Path) -> dict[str, int]:
    """Copy a consolidated backup to a NEW path and verify it.

    Refuses to overwrite an existing file; move the damaged database aside
    yourself first, so recovery never destroys evidence.
    """
    backup_file = Path(backup_file).resolve()
    target = Path(target).resolve()
    if not backup_file.is_file():
        raise BackupError(f"Backup not found: {backup_file}")
    for candidate in [target, *(target.with_name(target.name + s) for s in _SIDE_SUFFIXES)]:
        if candidate.exists():
            raise BackupError(f"Refusing to overwrite existing file: {candidate}")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(backup_file, target)  # copyfile: the copy is writable
    integrity, _, counts, _ = inspect_database(target)
    if integrity != "ok":
        raise BackupError(f"Restored database failed integrity check: {integrity}")
    return counts


def _main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="python infrastructure/database/backup.py")
    sub = parser.add_subparsers(dest="command", required=True)
    snap = sub.add_parser("snapshot", help="verified backup of a SQLite database")
    snap.add_argument("database", type=Path)
    snap.add_argument("--dest", type=Path, default=Path("data/backups"))
    snap.add_argument("--label", default="")
    rest = sub.add_parser("restore", help="restore a backup to a new path")
    rest.add_argument("backup", type=Path)
    rest.add_argument("target", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "snapshot":
            result = snapshot(args.database, args.dest, label=args.label)
            print(json.dumps(result.to_json(), indent=2))
        else:
            print(json.dumps(restore(args.backup, args.target), indent=2))
    except BackupError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
