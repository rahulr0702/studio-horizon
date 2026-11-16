"""Fail-closed guard: tests can never use real application data.

Every configuration module that resolves storage paths or a database URL calls
these checks at import time. When pytest is loaded in the process, a
configuration is only accepted if:

  * storage lives inside the operating system's temporary directory and not
    inside the repository's ``data/`` directory (the real development data,
    backups and credentials);
  * a SQLite database file lives inside the temporary directory too (or is in
    memory);
  * any other database URL is exactly the one explicitly designated for
    tests through ``HORIZON_TEST_DATABASE_URL``.

Anything else raises :class:`RealDataAccessError` before a single file or
connection is opened. The check runs at import time on purpose: pytest loads
``-p`` plugins and other early imports *before* the root ``conftest.py`` sets
the isolated environment, which is how real data was once reached.

Outside pytest these functions do nothing. The module is stdlib-only so any
config module can import it without side effects.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from urllib.parse import unquote, urlsplit

REPO_ROOT = Path(__file__).resolve().parent.parent
REAL_DATA_DIR = (REPO_ROOT / "data").resolve()


class RealDataAccessError(RuntimeError):
    """A test process tried to use real application data."""


def running_under_pytest() -> bool:
    return "pytest" in sys.modules or "_pytest" in sys.modules


def _temp_root() -> Path:
    return Path(tempfile.gettempdir()).resolve()


def _inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _fail(what: str, value: str) -> None:
    raise RealDataAccessError(
        f"Refusing to run tests against {what} {value!r}. Tests must use a "
        f"temporary directory (inside {_temp_root()}) and never the real data "
        f"directory {REAL_DATA_DIR}. Run tests with plain `pytest` so the "
        f"root conftest.py isolates them, and do not load project modules "
        f"before it (for example through `pytest -p <plugin>`)."
    )


def check_storage_path(path: str | os.PathLike[str], *, source: str = "storage") -> None:
    """Raise if ``path`` is not an isolated temporary location (under pytest)."""
    if not running_under_pytest():
        return
    resolved = Path(path).expanduser().resolve()
    if _inside(resolved, REAL_DATA_DIR) or not _inside(resolved, _temp_root()):
        _fail(source, str(resolved))


def sqlite_path(url: str) -> str | None:
    """Filesystem path of a SQLite URL, ``":memory:"``, or None for other engines."""
    parts = urlsplit(url)
    if not parts.scheme.startswith("sqlite"):
        return None
    raw = unquote(url.split(":///", 1)[1]) if ":///" in url else ""
    raw = raw.split("?", 1)[0]
    return raw or ":memory:"


def check_database_url(url: str) -> None:
    """Raise if ``url`` could be a real database (under pytest)."""
    if not running_under_pytest():
        return
    path = sqlite_path(url)
    if path is not None:
        if path == ":memory:" or path.startswith("file::memory:"):
            return
        check_storage_path(path.removeprefix("file:"), source="SQLite database")
        return
    designated = os.getenv("HORIZON_TEST_DATABASE_URL") or os.getenv("HORIZON_TEST_POSTGRES_URL")
    if not designated or url != designated:
        _fail("database", _redact(url))


def _redact(url: str) -> str:
    parts = urlsplit(url)
    if parts.password:
        netloc = parts.netloc.replace(f":{parts.password}@", ":***@")
        return parts._replace(netloc=netloc).geturl()
    return url
