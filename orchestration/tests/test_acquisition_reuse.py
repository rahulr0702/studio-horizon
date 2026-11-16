"""A retry must not download a YouTube video the job already has (cycle 5): the
reconciler's automatic retry failed on YouTube HTTP 403 with the media on disk."""

from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest

from infrastructure.database.repository import default_repository
from infrastructure.storage.path_resolver import default_resolver
from orchestration.local_pipeline import fresh_stages
from orchestration.tasks import acquisition


@pytest.fixture
def job(tmp_path, monkeypatch):
    vid = uuid.uuid4().hex
    default_repository.create_job(vid, "youtube", source_url="https://youtu.be/x", stages=fresh_stages(),
                                  config={"source_width": 1920, "source_height": 1080})
    default_repository.update_job(vid, duration_seconds=549.9, title="lecture")
    files = {"normalized_video": tmp_path / f"{vid}_normalised.mp4", "audio": tmp_path / f"{vid}.wav"}
    for kind, path in files.items():
        path.write_bytes(b"x" * 100)
        default_repository.register_artifact(video_id=vid, artifact_type=kind, file_path=str(path),
                                             file_size_bytes=100, mime_type="video/mp4")
    downloads, sent = [], []
    monkeypatch.setattr(acquisition, "acquire_from_youtube", lambda **kw: downloads.append(kw) or _refused())
    monkeypatch.setattr(acquisition, "dispatch_next", lambda task, **kw: sent.append(kw))
    return vid, files, downloads, sent


def _refused():
    return SimpleNamespace(status="failed", error_message="YouTube refused the download (HTTP 403)",
                           error_code="youtube_forbidden", error_recoverable=True)


def _run(vid):
    return acquisition.acquire_media.run(video_id=vid, source_url="https://youtu.be/x", source_type="youtube")


def test_a_retry_reuses_the_downloaded_media_instead_of_downloading_again(job):
    vid, files, downloads, sent = job
    result = _run(vid)
    assert result["success"] and downloads == []
    assert sent and sent[0]["video_path"] == str(files["normalized_video"])
    assert sent[0]["audio_path"] == str(files["audio"])
    assert default_repository.get_job(vid).status == "normalizing"


def test_a_changed_file_is_downloaded_again(job):
    vid, files, downloads, _ = job
    files["normalized_video"].write_bytes(b"truncated")          # size no longer matches the record
    assert not _run(vid)["success"] and len(downloads) == 1


def test_missing_audio_is_downloaded_again(job):
    vid, files, downloads, _ = job
    files["audio"].unlink()
    assert not _run(vid)["success"] and len(downloads) == 1


def test_normalisations_own_output_is_never_fed_back_in(job):
    vid, files, downloads, _ = job
    files["normalized_video"].unlink()                            # only normalization's master.mp4 remains
    master = default_resolver.resolve("normalized_video", vid, "master.mp4")
    master.parent.mkdir(parents=True, exist_ok=True)
    master.write_bytes(b"y" * 50)
    default_repository.register_artifact(video_id=vid, artifact_type="normalized_video", file_path=str(master),
                                         file_size_bytes=50, mime_type="video/mp4")
    assert not _run(vid)["success"] and len(downloads) == 1
