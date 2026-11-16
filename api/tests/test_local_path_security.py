"""Regression tests: server-side path submission must not read arbitrary files.

Before this guard, ``POST /api/v1/jobs`` with ``source_type="local"`` accepted
any path on the server, so an unauthenticated caller could have the pipeline
probe, transcribe and render any readable media file on the host.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.app import create_app
from infrastructure.config import default_infra_config as cfg
from infrastructure.database.repository import default_repository

from .conftest import make_admin, register


@pytest.fixture
def client() -> TestClient:
    """An administrator: server-path submission is admin-only (B2 stage 4)."""
    c = TestClient(create_app(), headers={"X-ReelIQ-Client": "web"})
    c.user = register(c)
    make_admin(c.user["id"])
    return c


@pytest.fixture
def non_admin() -> TestClient:
    c = TestClient(create_app(), headers={"X-ReelIQ-Client": "web"})
    c.user = register(c)
    return c


@pytest.fixture
def import_dir(tmp_path, monkeypatch) -> Path:
    directory = (tmp_path / "imports").resolve()
    directory.mkdir()
    monkeypatch.setattr(cfg, "ALLOW_LOCAL_PATH_SUBMISSION", True, raising=False)
    monkeypatch.setattr(cfg, "LOCAL_IMPORT_DIR", directory, raising=False)
    return directory


def _submit(client: TestClient, path: str):
    return client.post(
        "/api/v1/jobs",
        json={"source_type": "local", "local_file_path": path},
    )


def test_disabled_by_default_even_for_paths_inside_storage(client, monkeypatch):
    monkeypatch.setattr(cfg, "ALLOW_LOCAL_PATH_SUBMISSION", False, raising=False)
    inside = Path(cfg.RAW_MEDIA_DIR) / "some.mp4"
    response = _submit(client, str(inside))
    assert response.status_code == 403


def test_path_outside_import_dir_is_rejected(client, import_dir, tmp_path):
    outside = tmp_path / "secret.mp4"
    outside.write_bytes(b"\x00" * 16)
    response = _submit(client, str(outside))
    assert response.status_code == 403
    assert "import directory" in response.text


def test_traversal_out_of_import_dir_is_rejected(client, import_dir, tmp_path):
    (tmp_path / "secret.mp4").write_bytes(b"\x00" * 16)
    response = _submit(client, str(import_dir / ".." / "secret.mp4"))
    assert response.status_code == 403


def test_relative_traversal_is_rejected(client, import_dir):
    response = _submit(client, "../../etc/passwd.mp4")
    assert response.status_code == 403


def test_non_video_extension_is_rejected(client, import_dir):
    target = import_dir / "notes.txt"
    target.write_text("hello")
    response = _submit(client, str(target))
    assert response.status_code == 403
    assert "Unsupported file type" in response.text


def test_symlink_escaping_import_dir_is_rejected(client, import_dir, tmp_path):
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"\x00" * 16)
    link = import_dir / "link.mp4"
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not permitted in this environment")
    response = _submit(client, str(link))
    assert response.status_code == 403


def test_file_inside_import_dir_is_accepted_and_stored_resolved(client, import_dir):
    target = import_dir / "talk.mp4"
    target.write_bytes(b"\x00" * 4096)
    response = _submit(client, "talk.mp4")  # relative to the import dir
    assert response.status_code == 201, response.text
    job = default_repository.get_job(response.json()["job_id"])
    assert job is not None
    assert Path(job.source_url) == target.resolve()


def test_non_admin_is_refused_even_when_enabled_and_path_is_valid(non_admin, import_dir):
    target = import_dir / "talk.mp4"
    target.write_bytes(b"\x00" * 4096)
    response = _submit(non_admin, "talk.mp4")
    assert response.status_code == 403
    assert "administrator" in response.text


def test_anonymous_local_submission_is_unauthorised(import_dir):
    anon = TestClient(create_app(), headers={"X-ReelIQ-Client": "web"})
    assert _submit(anon, "talk.mp4").status_code == 401


def test_admin_local_project_is_owned_by_the_admin(client, import_dir):
    (import_dir / "talk.mp4").write_bytes(b"\x00" * 4096)
    response = _submit(client, "talk.mp4")
    assert response.status_code == 201
    job = default_repository.get_job(response.json()["job_id"])
    assert job.owner_id == client.user["id"]
