"""Repository-wide pytest configuration.

Tests must never touch the product database, storage directories, or dispatch
real pipeline work.  Environment variables are set before any project module
is imported so module-level configuration singletons pick up the isolated
paths.

Celery mode with an in-memory broker is used deliberately: API submission
tests still exercise the dispatch code path, but no worker consumes the task,
so no download, transcription, or render is started.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

_TEST_STORAGE = Path(tempfile.mkdtemp(prefix="reeliq-tests-"))

os.environ["HORIZON_STORAGE_BASE"] = str(_TEST_STORAGE)
# HORIZON_TEST_DATABASE_URL runs the whole suite against another database
# (e.g. an empty, throwaway PostgreSQL database). Never point it at real data.
os.environ["HORIZON_DATABASE_URL"] = (
    os.getenv("HORIZON_TEST_DATABASE_URL")
    or f"sqlite:///{_TEST_STORAGE / 'tests.db'}"
)
os.environ["HORIZON_TASK_MODE"] = "celery"
os.environ["HORIZON_CELERY_BROKER_URL"] = "memory://"
os.environ["HORIZON_CELERY_RESULT_BACKEND"] = "cache+memory://"
os.environ["HORIZON_APP_ENV"] = "test"
os.environ["HORIZON_DATABASE_ECHO"] = "false"
# Cheapest accepted scrypt cost keeps auth tests fast; production defaults to
# the OWASP minimum (asserted in infrastructure/tests/test_auth_passwords.py).
os.environ["HORIZON_PASSWORD_HASH_LOG2_N"] = "14"


def pytest_configure(config):  # noqa: ANN001 - pytest hook
    """Abort the run unless configuration resolved to this run's temp storage.

    The config modules already refuse real data at import time
    (``infrastructure/test_guard.py``). This is the second, independent check:
    the live configuration must point at exactly the isolated locations above.
    """
    import pytest

    from infrastructure.config import default_infra_config as cfg
    from infrastructure.test_guard import check_database_url, check_storage_path

    expected_storage = _TEST_STORAGE.resolve()
    actual_storage = Path(cfg.STORAGE_BASE).resolve()
    if actual_storage != expected_storage:
        pytest.exit(
            f"Test isolation failed: storage resolved to {actual_storage}, "
            f"expected {expected_storage}. Refusing to run.",
            returncode=3,
        )
    if cfg.DATABASE_URL != os.environ["HORIZON_DATABASE_URL"]:
        pytest.exit("Test isolation failed: unexpected database URL. Refusing to run.",
                    returncode=3)
    check_storage_path(actual_storage)
    check_database_url(cfg.DATABASE_URL)
