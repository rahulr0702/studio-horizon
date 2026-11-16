"""Normalisation reusing an existing artifact must still advance the job
(R3 crash-recovery run, 2026-11-13): it left the job in "normalizing", so
rendering's transition to "exporting" failed and export was never dispatched."""

from __future__ import annotations

import uuid

from infrastructure.database.repository import default_repository
from orchestration.local_pipeline import fresh_stages
from orchestration.tasks import normalization


def test_reused_artifact_advances_the_job_and_dispatches_transcription(monkeypatch):
    vid = uuid.uuid4().hex
    default_repository.create_job(vid, "local", status="normalizing", stages=fresh_stages())
    artifact = normalization.default_path_resolver.resolve("normalized_video", vid, "master.mp4")
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_bytes(b"already normalised")
    sent = []
    monkeypatch.setattr(normalization, "dispatch_next", lambda task, **kw: sent.append(kw))

    result = normalization.normalise_media.run(video_id=vid, video_path=str(artifact))

    assert result["success"] and result["was_normalized"] is False
    assert default_repository.get_job(vid).status == "transcribing"
    assert sent and sent[0]["video_path"] == str(artifact)
