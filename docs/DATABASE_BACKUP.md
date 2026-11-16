# Database backup, restore and migration runbook

Schema migrations run automatically at API/worker startup (`init_db`). They
are additive only (new tables, columns, indexes and constraints) and
idempotent. Take a backup before upgrading anyway.

## SQLite (local development)

**Automatic:** before applying pending migrations to an existing SQLite
database, startup takes a verified snapshot into
`$HORIZON_STORAGE_BASE/backups/<name>-<timestamp>-auto-pre-migration/`. If the
backup fails, the migration is not applied and startup stops with
`MigrationBackupError`. Disable with `HORIZON_DB_AUTO_BACKUP=false` only after
taking a manual backup.

**Manual** (stop the API and workers first). Run the file directly: importing
the `infrastructure.database` package opens and migrates the database.

```bash
python infrastructure/database/backup.py snapshot data/reeliq/horizon.db --dest data/backups --label before-upgrade
```

The snapshot never opens the source database. It copies the `.db`, `-wal`
and `-shm` files byte for byte (hash-checked before and after the copy), folds
the WAL into one consolidated file from a scratch copy, checks
`integrity_check`, row counts and schema, runs a restore drill, then writes
`manifest.json` and marks every file read-only. An existing backup
directory is never reused.

**Restore** into a new path. Restore refuses to overwrite an existing file,
so move the damaged database aside first:

```bash
python infrastructure/database/backup.py restore data/backups/<dir>/horizon.consolidated.db data/reeliq/horizon.db
```

## PostgreSQL (docker compose)

Backup (logical dump, safe while running):

```bash
docker compose exec -T postgres pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB" -Fc > backup-$(date -u +%Y%m%dT%H%M%SZ).pg_dump
```

Restore into an empty database:

```bash
docker compose exec -T postgres createdb -U "$POSTGRES_USER" restored
docker compose exec -T postgres pg_restore -U "$POSTGRES_USER" -d restored --no-owner < backup.pg_dump
```

Verify a restore by comparing `SELECT count(*)` for each table, and ideally a
content hash, e.g.
`SELECT md5(string_agg(t::text, '|' ORDER BY t::text)) FROM media_jobs t;`.

On PostgreSQL every startup takes a transaction-scoped advisory lock before
schema work, so the API and workers starting together cannot race. A failed
migration rolls back completely, because PostgreSQL DDL is transactional.

## Notes

- SQLite DDL is not transactional under the default driver. If a migration
  is interrupted, the database stays readable by the old code, and the next
  startup completes the remaining steps. This is covered by tests.
- Foreign keys are enforced on SQLite (`PRAGMA foreign_keys=ON`) as well as
  PostgreSQL.
