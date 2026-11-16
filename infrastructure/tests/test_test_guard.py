"""The test guard must make real application data unreachable from tests.

Several cases run a child Python process, so the check happens exactly as it
would in a fresh test run: at import time, before any conftest.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import pytest

from infrastructure import test_guard
from infrastructure.test_guard import REAL_DATA_DIR, REPO_ROOT, RealDataAccessError

REAL_DB = REAL_DATA_DIR / "reeliq" / "horizon.db"


def _clean_env(**overrides: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("HORIZON_")}
    env["PYTHONPATH"] = str(REPO_ROOT)
    env.update(overrides)
    return env


def _run(code: str, env: dict[str, str], cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        env=env, cwd=str(cwd or REPO_ROOT), capture_output=True, text=True, timeout=120,
    )


def _real_db_fingerprint() -> tuple:
    """Size and mtime of the real dev DB files (stat only; never opened)."""
    out = []
    for suffix in ("", "-wal", "-shm"):
        path = Path(f"{REAL_DB}{suffix}")
        out.append((suffix, path.stat().st_size, path.stat().st_mtime_ns) if path.exists() else (suffix, None))
    return tuple(out)


# ── child-process checks (the real failure modes) ─────────────────────────────

@pytest.mark.parametrize("module", [
    "infrastructure.config",
    "infrastructure.database.repository",
    "services.transcription_engine.config",
    "services.video_acquisition.config",
])
def test_default_real_storage_is_refused_when_pytest_is_loaded(module):
    result = _run(f"import pytest\nimport {module}\n", _clean_env())
    assert result.returncode != 0
    assert "RealDataAccessError" in result.stderr
    assert "Refusing to run tests" in result.stderr


def test_explicit_real_storage_path_is_refused():
    env = _clean_env(HORIZON_STORAGE_BASE=str(REAL_DATA_DIR / "reeliq"))
    result = _run("import pytest\nimport infrastructure.config\n", env)
    assert result.returncode != 0 and "RealDataAccessError" in result.stderr


def test_real_sqlite_database_is_refused_even_with_temp_storage(tmp_path):
    env = _clean_env(
        HORIZON_STORAGE_BASE=str(tmp_path),
        HORIZON_DATABASE_URL=f"sqlite:///{REAL_DB}",
    )
    result = _run("import pytest\nimport infrastructure.config\n", env)
    assert result.returncode != 0 and "SQLite database" in result.stderr


def test_undesignated_network_database_is_refused(tmp_path):
    env = _clean_env(
        HORIZON_STORAGE_BASE=str(tmp_path),
        HORIZON_DATABASE_URL="postgresql://horizon:s3cret@postgres:5432/studiohorizon",
    )
    result = _run("import pytest\nimport infrastructure.config\n", env)
    assert result.returncode != 0 and "RealDataAccessError" in result.stderr
    assert "s3cret" not in result.stderr  # the password is redacted


def test_pytest_plugin_that_imports_the_repository_is_blocked(tmp_path):
    """The 2026-11-12 incident: `pytest -p plugin` loads before conftest.

    The child run has no isolating conftest at all (its own rootdir), so the
    guard is the only protection. It must stop the run and the real database
    must not change.
    """
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    (plugin_dir / "leaky_plugin.py").write_text(
        "from infrastructure.database.repository import default_repository\n"
        "default_repository.list_jobs()\n",
        encoding="utf-8",
    )
    project = tmp_path / "project"
    project.mkdir()
    (project / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    (project / "test_noop.py").write_text("def test_noop():\n    pass\n", encoding="utf-8")

    before = _real_db_fingerprint()
    env = _clean_env(PYTHONPATH=os.pathsep.join([str(plugin_dir), str(REPO_ROOT)]))
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "leaky_plugin",
         "--rootdir", str(project), str(project)],
        env=env, cwd=str(project), capture_output=True, text=True, timeout=180,
    )
    assert result.returncode != 0
    assert "RealDataAccessError" in (result.stdout + result.stderr)
    assert "1 passed" not in result.stdout
    assert _real_db_fingerprint() == before


def test_application_outside_pytest_is_unaffected(tmp_path):
    """Without pytest loaded the guard is inert (the real app must still start)."""
    result = _run("import sys\nimport infrastructure.config\n"
                  "assert 'pytest' not in sys.modules\nprint('ok')\n", _clean_env())
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


# ── in-process checks of the rules ────────────────────────────────────────────

def test_this_run_is_isolated():
    from infrastructure.config import default_infra_config as cfg
    storage = Path(cfg.STORAGE_BASE).resolve()
    assert not str(storage).startswith(str(REAL_DATA_DIR))
    assert str(storage).startswith(str(Path(tempfile.gettempdir()).resolve()))
    db_path = test_guard.sqlite_path(cfg.DATABASE_URL)
    if db_path is not None and db_path != ":memory:":
        assert not str(Path(db_path).resolve()).startswith(str(REAL_DATA_DIR))


@pytest.mark.parametrize("path", [
    REAL_DATA_DIR, REAL_DATA_DIR / "reeliq", REAL_DATA_DIR / "backups" / "x", REAL_DATA_DIR / "cookies",
    REPO_ROOT, Path.home(),
])
def test_storage_rules_reject_real_or_non_temp_paths(path):
    with pytest.raises(RealDataAccessError):
        test_guard.check_storage_path(path)


def test_storage_rules_accept_temp_paths(tmp_path):
    test_guard.check_storage_path(tmp_path)
    test_guard.check_database_url(f"sqlite:///{tmp_path / 'x.db'}")
    test_guard.check_database_url("sqlite:///:memory:")
    test_guard.check_database_url("sqlite://")


def test_network_database_must_be_the_designated_one(monkeypatch):
    monkeypatch.setenv("HORIZON_TEST_DATABASE_URL", "postgresql://u:p@127.0.0.1:55433/t")
    test_guard.check_database_url("postgresql://u:p@127.0.0.1:55433/t")
    with pytest.raises(RealDataAccessError):
        test_guard.check_database_url("postgresql://u:p@127.0.0.1:5432/studiohorizon")
