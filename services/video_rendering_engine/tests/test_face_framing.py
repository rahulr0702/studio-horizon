"""Face-aware framing: when to crop on a face, keep the centre crop, or fit with blur."""

from services.video_rendering_engine.crop.face_framing import decide
from services.video_rendering_engine.profiles.registry import default_profile_registry

W, H, TW, TH = 1920, 1080, 1080, 1920   # 16:9 source, 9:16 export: the crop keeps 31.6 % of the width


def face(cx, w=0.12, score=0.9):
    return (cx, 0.4, w, 0.25, score)


def test_a_speaker_on_the_right_third_gets_a_crop_that_holds_the_face():
    # real vlog (cycle 4): face centre ~0.68-0.71, centre crop cut it in 50 of 51 frames
    frames = [[face(0.68 + 0.01 * (k % 3))] for k in range(40)]
    d = decide(frames, W, H, TW, TH)
    assert d["mode"] == "face"
    crop = d["crop"]
    assert (crop["width"], crop["height"]) == (608, 1080)
    assert crop["x"] <= 0.68 * W - 0.06 * W and crop["x"] + crop["width"] >= 0.70 * W + 0.06 * W
    assert d["evidence"]["centre_crop_holds_face"] == 0.0


def test_a_centred_speaker_keeps_the_centre_crop():
    d = decide([[face(0.5)] for _ in range(20)], W, H, TW, TH)
    assert d["mode"] == "centre"


def test_two_people_far_apart_get_the_blurred_fit_not_a_crop_that_drops_one():
    frames = [[face(0.25), face(0.75)] for _ in range(20)]
    assert decide(frames, W, H, TW, TH)["mode"] == "fit_blur"


def test_two_people_close_together_can_share_one_crop():
    frames = [[face(0.62, w=0.08), face(0.72, w=0.08)] for _ in range(20)]
    assert decide(frames, W, H, TW, TH)["mode"] in ("face", "centre")


def test_a_moving_subject_or_scene_change_falls_back_to_the_blurred_fit():
    frames = [[face(0.2)] for _ in range(10)] + [[face(0.8)] for _ in range(10)]  # cut to the other side
    d = decide(frames, W, H, TW, TH)
    assert d["mode"] == "fit_blur" and "moves" in d["reason"]


def test_too_few_faces_means_no_opinion():
    frames = [[face(0.7)] for _ in range(4)] + [[] for _ in range(16)]
    d = decide(frames, W, H, TW, TH)
    assert d["mode"] is None and "20%" in d["reason"]
    low = [[face(0.7, score=0.3)] for _ in range(20)]  # low-confidence detections do not count
    assert decide(low, W, H, TW, TH)["mode"] is None


def test_the_renderer_uses_the_decision_and_survives_a_failing_analysis(monkeypatch):
    from services.video_rendering_engine.contracts.editable_clip import EditableClip
    from services.video_rendering_engine.rendering import orchestrator as orch

    profile = default_profile_registry.get("tiktok")
    monkeypatch.setattr(orch, "choose_layout", lambda *a, **k: ("fill", {}))
    monkeypatch.setattr(orch.FaceDetector, "_get_source_dimensions", staticmethod(lambda p: (1920, 1080)))
    decision = {"mode": "face", "reason": "r", "evidence": {}, "crop": {"x": 1010, "y": 0, "width": 608, "height": 1080}}
    monkeypatch.setattr(orch, "face_framing", lambda *a, **k: dict(decision))
    clip = EditableClip(clip_id="c1", video_id="v1", start_time=1.0, end_time=6.0)
    cmd = " ".join(orch.RenderOrchestrator()._build_command("in.mp4", "out.mp4", clip, profile))
    assert "crop=608:1080:1010:0" in cmd and clip.render_settings.framing["source"] == [1920, 1080]

    monkeypatch.setattr(orch, "face_framing", lambda *a, **k: {"mode": "fit_blur", "reason": "r", "evidence": {}})
    clip = EditableClip(clip_id="c2", video_id="v1", start_time=1.0, end_time=6.0)
    orch.RenderOrchestrator()._build_command("in.mp4", "out.mp4", clip, profile)
    assert clip.render_settings.layout == "fit_blur"

    def boom(*a, **k):
        raise RuntimeError("detector crashed")
    monkeypatch.setattr(orch, "face_framing", boom)
    clip = EditableClip(clip_id="c3", video_id="v1", start_time=1.0, end_time=6.0)
    orch.RenderOrchestrator()._build_command("in.mp4", "out.mp4", clip, profile)
    assert clip.render_settings.layout == "fill" and clip.render_settings.framing is None


def test_tiles_map_faces_back_to_the_frame_and_merge_overlap_duplicates(monkeypatch):
    # Real wide two-shot podcast (cycle 5): the short-range model saw no face in
    # the whole frame; square tiles find both people. A face in the overlap of two
    # tiles is reported once.
    from types import SimpleNamespace as S

    import numpy as np

    from services.video_rendering_engine.crop import face_framing as ff

    def det(x, w=20):
        return S(bounding_box=S(origin_x=x, origin_y=100, width=w, height=w), categories=[S(score=0.9)])

    # 640x360 frame, tiles at x0 = 0, 140, 280; faces at frame x 40 and 560;
    # the face at 300 lies in tiles 140 and 280.
    by_tile = {0: [det(40)], 140: [det(160)], 280: [det(20), det(280)]}
    calls = iter([0, 140, 280])
    monkeypatch.setattr(ff, "detect_faces", lambda d, tile: S(detections=by_tile[next(calls)]))
    faces = ff._faces(None, np.zeros((360, 640, 3), np.uint8), [0, 140, 280])
    assert sorted(round(f[0] * 640) for f in faces) == [50, 310, 570]


def test_a_presenter_inset_low_in_the_corner_keeps_the_whole_picture():
    # Real lecture (cycle 5): a small presenter overlay bottom-right over slides;
    # a face crop would keep him and drop the slide.
    inset = (0.85, 0.78, 0.08, 0.14, 0.9)
    d = decide([[inset]] * 20, W, H, TW, TH)
    assert d["mode"] == "fit_blur" and "inset" in d["reason"]
