"""Caption API: persistence, versioned saves, three scopes, reset, render hand-off."""

from __future__ import annotations

import uuid
from pathlib import Path
from types import SimpleNamespace as W

import pytest

from infrastructure.config import default_infra_config as cfg
from infrastructure.database.repository import default_repository
from infrastructure.lifecycle.job_tracker import default_job_tracker

WORDS = [W(word=w, start=10 + i * 0.5, end=10 + i * 0.5 + 0.4)
         for i, w in enumerate("Action comes first. Motivation follows. Start before you feel ready.".split())]


@pytest.fixture(autouse=True)
def _words(monkeypatch):
    monkeypatch.setattr("api.routers.captions._words", lambda video_id: WORDS)


def _project(client, n_clips=3, style="youtube_shorts"):  # youtube_shorts -> karaoke preset
    video_id = uuid.uuid4().hex
    default_job_tracker.create(
        video_id=video_id, source_type="local",
        source_url=str(Path(cfg.RAW_MEDIA_DIR) / "uploads" / "s.mp4"), title="Captions",
        config={"profile": "tiktok"}, owner_id=client.user["id"],
    )
    default_job_tracker.update(video_id, status="completed", duration_seconds=120.0)
    clips = [uuid.uuid4().hex[:16] for _ in range(n_clips)]
    default_job_tracker.save_clip_candidates(video_id, [
        {"clip_id": cid, "rank": i + 1, "start_time": 10.0, "end_time": 16.0, "engagement_score": 0.5,
         "transcript_excerpt": "x", "reasons": [], "caption_style": style, "profile": "tiktok"}
        for i, cid in enumerate(clips)])
    return video_id, clips


def test_first_open_builds_a_document_without_saving(client):
    _, (clip, *_) = _project(client, 1)
    state = client.get(f"/api/v1/clips/{clip}/captions").json()
    assert state["version"] == 0 and state["effective_style"]["preset"] == "karaoke"
    assert [t["text"] for t in state["document"]["tokens"]][:3] == ["Action", "comes", "first."]
    assert "captions" not in (default_repository.get_clip(clip).edits_json or "")


def test_saved_edits_persist_and_mark_the_clip_for_re_render(client):
    _, (clip, *_) = _project(client, 1)
    state = client.get(f"/api/v1/clips/{clip}/captions").json()
    doc = state["document"]
    doc["tokens"][0]["text"] = "ACTION"
    r = client.put(f"/api/v1/clips/{clip}/captions",
                   json={"version": 0, "document": doc, "style_overrides": {"fill": "#FFAA00"}})
    assert r.status_code == 200, r.text
    again = client.get(f"/api/v1/clips/{clip}/captions").json()  # e.g. after a browser refresh
    assert again["version"] == 1 and again["document"]["tokens"][0]["text"] == "ACTION"
    assert again["effective_style"]["fill"] == "#FFAA00" and again["overridden"] == ["fill"]
    assert default_repository.get_clip(clip).render_status == "stale"


def test_a_stale_save_is_refused_instead_of_overwriting(client):
    _, (clip, *_) = _project(client, 1)
    doc = client.get(f"/api/v1/clips/{clip}/captions").json()["document"]
    assert client.put(f"/api/v1/clips/{clip}/captions", json={"version": 0, "document": doc}).status_code == 200
    assert client.put(f"/api/v1/clips/{clip}/captions", json={"version": 0, "document": doc}).status_code == 409


def test_invalid_style_and_document_are_rejected(client):
    _, (clip, *_) = _project(client, 1)
    state = client.get(f"/api/v1/clips/{clip}/captions").json()
    bad = client.put(f"/api/v1/clips/{clip}/captions", json={"version": 0, "style_overrides": {"fill": "red"}})
    assert bad.status_code == 422
    doc = state["document"]; doc["tokens"][0]["end"] = 999
    assert client.put(f"/api/v1/clips/{clip}/captions", json={"version": 0, "document": doc}).status_code == 422


def test_scopes_clip_selected_and_project_keep_custom_clips(client):
    video_id, (a, b, c) = _project(client, 3)
    url = f"/api/v1/jobs/{video_id}/caption-style"
    assert client.patch(url, json={"scope": "clip", "clip_ids": [a], "patch": {"fill": "#00FF00"}}).status_code == 200
    r = client.patch(url, json={"scope": "selected", "clip_ids": [a, b], "patch": {"font": {"size": 0.06}}})
    assert r.json()["updated_clips"] == [a, b]
    r = client.patch(url, json={"scope": "project", "project_version": 0, "patch": {"fill": "#FF0000"}}).json()
    assert r["clips_keeping_own_value"] == [a]          # the creator is told, nothing is destroyed
    fill = lambda cid: client.get(f"/api/v1/clips/{cid}/captions").json()["effective_style"]["fill"]
    assert (fill(a), fill(b), fill(c)) == ("#00FF00", "#FF0000", "#FF0000")
    size = lambda cid: client.get(f"/api/v1/clips/{cid}/captions").json()["effective_style"]["font"]["size"]
    assert (size(a), size(b), size(c)) == (0.06, 0.06, 0.052)

    # explicit: also apply to customised clips
    r = client.patch(url, json={"scope": "project", "project_version": 1, "patch": {"fill": "#0000FF"},
                                "apply_to_customised": True}).json()
    assert r["clips_keeping_own_value"] == [] and fill(a) == "#0000FF"
    assert size(a) == 0.06                             # other customisations untouched
    stale = client.patch(url, json={"scope": "project", "project_version": 0, "patch": {"fill": "#FFFFFF"}})
    assert stale.status_code == 409


def test_reset_to_project_defaults(client):
    video_id, (a,) = _project(client, 1)
    client.patch(f"/api/v1/jobs/{video_id}/caption-style", json={"scope": "clip", "clip_ids": [a], "patch": {"fill": "#00FF00"}})
    state = client.post(f"/api/v1/clips/{a}/captions/reset-style").json()
    assert state["style_overrides"] == {} and state["effective_style"]["fill"] == "#FFFFFF"


def test_other_users_cannot_read_or_edit_captions(client, anon_client):
    video_id, (a,) = _project(client, 1)
    assert anon_client.get(f"/api/v1/clips/{a}/captions").status_code in (401, 403)
    from api.tests.conftest import register
    register(anon_client)
    assert anon_client.get(f"/api/v1/clips/{a}/captions").status_code == 404


def test_render_uses_the_saved_document_and_project_style(client):
    from orchestration.tasks import rendering
    from services.video_rendering_engine.profiles.registry import ProfileRegistry

    video_id, (a,) = _project(client, 1)
    doc = client.get(f"/api/v1/clips/{a}/captions").json()["document"]
    doc["tokens"][0]["text"] = "ACT"
    client.put(f"/api/v1/clips/{a}/captions", json={"version": 0, "document": doc})
    client.patch(f"/api/v1/jobs/{video_id}/caption-style",
                 json={"scope": "project", "project_version": 0, "patch": {"preset": "creator_bold"}})
    clip = rendering._editable_clip_from_record(
        default_repository.get_clip(a), video_id, ProfileRegistry().get("tiktok"),
        transcript=W(segments=[W(words=WORDS)]),
        project_caption_style=rendering._project_caption_style(video_id),
    )
    sub = clip.subtitle_overrides
    assert sub.caption_timing_source == "caption_document"
    assert sub.caption_document["tokens"][0]["text"] == "ACT"
    assert sub.caption_style["font"]["family"] == "Anton" and clip.render_settings.subtitle_enabled


def test_project_style_reaches_clips_never_opened_in_the_editor(client):
    # Found by watching real exports: a project-wide preset change rendered only
    # on clips that had a saved caption document.
    from orchestration.tasks import rendering
    from services.video_rendering_engine.profiles.registry import ProfileRegistry

    video_id, (a,) = _project(client, 1)
    client.patch(f"/api/v1/jobs/{video_id}/caption-style",
                 json={"scope": "project", "project_version": 0, "patch": {"preset": "creator_bold"}})
    clip = rendering._editable_clip_from_record(
        default_repository.get_clip(a), video_id, ProfileRegistry().get("tiktok"),
        transcript=W(segments=[W(words=WORDS)]),
        project_caption_style=rendering._project_caption_style(video_id),
    )
    sub = clip.subtitle_overrides
    assert sub.caption_timing_source == "caption_document"
    assert sub.caption_style["font"]["family"] == "Anton"
    assert [t["text"] for t in sub.caption_document["tokens"]][:2] == ["Action", "comes"]


def _render_input(video_id, clip_id):
    from orchestration.tasks import rendering
    from services.video_rendering_engine.profiles.registry import ProfileRegistry
    return rendering._editable_clip_from_record(
        default_repository.get_clip(clip_id), video_id, ProfileRegistry().get("tiktok"),
        transcript=W(segments=[W(words=WORDS)]), project_caption_style=rendering._project_caption_style(video_id),
    )


def test_untouched_clips_render_what_the_editor_previews(client):
    # Found in the browser: the editor previewed karaoke while the export used
    # the older "Bold" theme for clips nobody had edited.
    video_id, (a,) = _project(client, 1, style="tiktok")
    preview = client.get(f"/api/v1/clips/{a}/captions").json()
    sub = _render_input(video_id, a).subtitle_overrides
    assert sub.caption_timing_source == "caption_document"
    assert preview["effective_style"]["preset"] == sub.caption_style["preset"] == "creator_bold"
    assert preview["effective_style"] == sub.caption_style
    assert preview["document"]["cues"] == sub.caption_document["cues"]


def test_no_captions_and_hand_edited_copy_keep_the_older_render_path(client):
    video_id, (off,) = _project(client, 1, style="none")
    assert client.get(f"/api/v1/clips/{off}/captions").json()["captions_enabled"] is False
    clip = _render_input(video_id, off)
    assert clip.subtitle_overrides is None and not clip.render_settings.subtitle_enabled

    video_id, (typed,) = _project(client, 1)
    default_repository.update_clip(typed, caption_text="Typed by hand")
    sub = _render_input(video_id, typed).subtitle_overrides
    assert sub.caption_document is None and sub.text == "Typed by hand"


def test_grouping_applied_to_selected_clips_regroups_a_saved_document(client):
    # Found in the browser: clip with a saved document kept phrase cues after
    # "word" was applied to selected clips, while the export showed words.
    video_id, (a, b) = _project(client, 2)
    doc = client.get(f"/api/v1/clips/{a}/captions").json()["document"]
    phrase_cues = len(doc["cues"])
    client.put(f"/api/v1/clips/{a}/captions", json={"version": 0, "document": doc})
    client.patch(f"/api/v1/jobs/{video_id}/caption-style",
                 json={"scope": "selected", "clip_ids": [a, b], "patch": {"grouping": "word"}})
    state = client.get(f"/api/v1/clips/{a}/captions").json()
    assert state["document"]["grouping"] == "word"
    assert len(state["document"]["cues"]) == len(WORDS) > phrase_cues


def test_a_project_preset_change_reports_clips_keeping_their_own_font(client):
    video_id, (a, b) = _project(client, 2)
    url = f"/api/v1/jobs/{video_id}/caption-style"
    client.patch(url, json={"scope": "clip", "clip_ids": [a], "patch": {"font": {"family": "Lato", "weight": 700}}})
    r = client.patch(url, json={"scope": "project", "project_version": 0, "patch": {"preset": "creator_bold"}}).json()
    assert r["clips_keeping_own_value"] == [a]
    font = lambda cid: client.get(f"/api/v1/clips/{cid}/captions").json()["effective_style"]["font"]["family"]
    assert (font(a), font(b)) == ("Lato", "Anton")
