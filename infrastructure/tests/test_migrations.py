"""Unit tests for safe additive schema migrations."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from infrastructure.database import models


class _FakeConnection:
    def __init__(self, statements: list[str]) -> None:
        self._statements = statements

    def execute(self, statement) -> None:
        self._statements.append(str(statement))


class _FakeBegin:
    def __init__(self, statements: list[str]) -> None:
        self._statements = statements

    def __enter__(self) -> _FakeConnection:
        return _FakeConnection(self._statements)

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


class _FakeEngine:
    def __init__(self, dialect_name: str) -> None:
        self.dialect = SimpleNamespace(name=dialect_name)
        self.statements: list[str] = []

    def begin(self) -> _FakeBegin:
        return _FakeBegin(self.statements)


class _FakeInspector:
    def get_table_names(self) -> list[str]:
        return ["media_jobs", "clip_candidate_records"]

    def get_columns(self, table: str) -> list[dict]:
        if table == "media_jobs":
            return [{"name": "video_id"}, {"name": "title"}]
        return [{"name": "clip_id"}, {"name": "render_status"}]


def test_postgres_migration_only_adds_missing_columns(
    monkeypatch: pytest.MonkeyPatch,
):
    engine = _FakeEngine("postgresql")
    monkeypatch.setattr(models, "inspect", lambda _engine: _FakeInspector())

    models._migrate_postgres(engine)

    sql = "\n".join(engine.statements)
    assert "ALTER TABLE \"media_jobs\" ADD COLUMN IF NOT EXISTS \"progress\"" in sql
    assert "ALTER TABLE \"media_jobs\" ADD COLUMN IF NOT EXISTS \"archived\"" in sql
    assert "ADD COLUMN IF NOT EXISTS \"render_error\"" in sql
    # Existing columns are left untouched.
    assert "\"title\"" not in sql
    assert "\"render_status\"" not in sql
    assert "DROP" not in sql.upper()
    assert "ALTER COLUMN" not in sql.upper()


def test_postgres_migration_is_a_noop_for_other_dialects():
    engine = _FakeEngine("sqlite")

    models._migrate_postgres(engine)

    assert engine.statements == []
