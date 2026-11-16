"""Measured media evidence: bounded, explained, never cuts a word."""

from types import SimpleNamespace as NS

from services.clip_detection_engine.contracts.clip_contracts import ClipCandidate, make_clip_id
from services.clip_detection_engine.evidence import (
    MediaEvidence,
    align_windows_to_shots,
    apply_evidence,
    snap_to_shot_changes,
)


def _clip(start, end, score=0.5):
    return ClipCandidate(clip_id=make_clip_id("v", start, end), video_id="v",
                         start_time=start, end_time=end, transcript_excerpt="", engagement_score=score)


def _ev(**kw):
    base = dict(duration=100.0, energy=[(t * 0.5, -30.0 + (t % 10)) for t in range(200)])
    base.update(kw)
    return MediaEvidence(**base)


def test_flash_of_previous_shot_is_trimmed_but_words_are_never_cut():
    ev = _ev(scene_cuts=[10.4, 29.7], words=[(10.5, 10.9), (29.0, 29.6)])
    clip = _clip(10.0, 30.0)
    note = snap_to_shot_changes(clip, ev)
    assert (clip.start_time, clip.end_time) == (10.4, 29.7)
    assert "shot change" in note

    blocked = _ev(scene_cuts=[10.4], words=[(10.2, 10.6)])  # cut lands inside a word
    clip = _clip(10.0, 30.0)
    assert snap_to_shot_changes(clip, blocked) is None and clip.start_time == 10.0


def test_mostly_silent_speech_clip_is_lowered_with_a_reason():
    ev = _ev(speech=[(0.0, 4.0)])
    [clip] = apply_evidence([_clip(0.0, 20.0)], ev)
    assert clip.engagement_score < 0.5
    assert any("no speech" in r for r in clip.reasons)


def test_dead_air_rule_does_not_apply_to_music():
    ev = _ev(speech=[(0.0, 4.0)], is_music=True)
    [clip] = apply_evidence([_clip(0.0, 20.0)], ev)
    assert not any("no speech" in r for r in clip.reasons)


def test_chorus_lines_lift_the_clip_that_contains_them():
    hook = "Last Christmas I gave you my heart"
    lines = [(t, t + 4, hook) for t in (20, 60, 100, 140)] + [(40, 44, "verse one"), (80, 84, "verse two")]
    ev = _ev(lines=lines, is_music=True, energy=[])
    ranked = apply_evidence([_clip(38.0, 46.0, 0.5), _clip(18.0, 26.0, 0.48)], ev)
    assert ranked[0].start_time == 18.0
    assert any('hook "last christmas i gave you my heart" (sung 4 times)' in r for r in ranked[0].reasons)


def test_energy_adjustment_is_bounded_and_explained_in_db():
    # Typical speech at -30 dB, one shouted section at -18 dB.
    loud = _ev(energy=[(t, -30.0) for t in range(80)] + [(t, -18.0) for t in range(80, 100)])
    [clip] = apply_evidence([_clip(82.0, 98.0, 0.5)], loud)
    assert clip.engagement_score == 0.5 * 1.15
    # Integrated (power-average) levels, as a loudness meter compares them: the
    # shouted section is +6.0 dB above the whole video, which it also raises.
    assert any("+6.0 dB above the video's overall level" in r for r in clip.reasons)


def test_an_evenly_loud_speaker_gets_no_loudness_remark():
    # Real 100 s video: every section within 1 dB; percentiles said "quieter than 85 %".
    even = _ev(energy=[(t * 0.5, -23.5 + (0.4 if t % 3 else -0.5)) for t in range(200)], speech=[(0.0, 100.0)])
    for start in (0.0, 40.0, 80.0):
        [clip] = apply_evidence([_clip(start, start + 15.0, 0.5)], even)
        assert not any("quieter" in r or "louder" in r for r in clip.reasons)
        assert abs(clip.engagement_score - 0.5) < 0.5 * 0.03


def test_missing_vig_layers_change_nothing():
    ev = MediaEvidence.from_brain(NS(), NS(segments=[], duration_seconds=30.0))
    [clip] = apply_evidence([_clip(0.0, 20.0)], ev)
    assert clip.engagement_score == 0.5 and clip.reasons == []


def test_time_windows_move_to_nearby_shot_changes():
    assert align_windows_to_shots([(0.0, 30.0), (30.0, 60.0)], [27.5, 64.0]) == [(0.0, 27.5), (27.5, 64.0)]
    assert align_windows_to_shots([(0.0, 30.0)], [50.0]) == [(0.0, 30.0)]


def test_speech_loudness_is_compared_with_speech_not_with_a_loud_music_bed():
    # Loud music intro (0-50 s), then normal speech whose loudness varies.
    energy = [(t, -5.0) for t in range(0, 50)] + [(t, -30.0 + (t % 10)) for t in range(50, 100)]
    ev = _ev(energy=energy, speech=[(50.0, 100.0)])
    [clip] = apply_evidence([_clip(60.0, 80.0)], ev)
    assert not any("quieter" in r for r in clip.reasons)
    assert 0.5 * 0.9 < clip.engagement_score < 0.5 * 1.1


def test_pauses_inside_a_speech_clip_do_not_make_it_look_quiet():
    # Found on a real 100 s video: every clip read "quieter than ~88 % of the speech"
    # because the clip mean included its silent pauses and the reference did not.
    energy, speech = [], []
    for k in range(20):                      # 20 sentences: 4 s speech, 1 s pause
        s = k * 5.0
        speech.append((s, s + 4.0))
        energy += [(s + i * 0.5, -20.0 - (k % 5)) for i in range(8)]   # speech
        energy += [(s + 4.0, -60.0), (s + 4.5, -60.0)]                 # pause
    ev = _ev(energy=energy, speech=speech)
    reasons = [r for start in range(0, 90, 15) for r in apply_evidence([_clip(start, start + 14.0)], ev)[0].reasons]
    assert not any("quieter than 8" in r or "quieter than 9" in r for r in reasons)


def test_pauses_between_words_do_not_make_a_clip_sound_quieter():
    # Real 100 s video, fresh upload: clips with more short pauses inside the
    # speech were labelled "-4.8 dB quieter" while ffmpeg measured every clip
    # at -19.7..-19.9 LUFS. Averaging dB values lets near-silent frames drag
    # the figure down; loudness is a power average.
    def speech(t, gap_every):
        return -60.0 if int(t * 4) % gap_every == 0 else -20.0  # same voice level, more or fewer gaps
    energy = [(t / 4, speech(t / 4, 9 if t < 200 else 3)) for t in range(400)]
    ev = _ev(energy=energy, speech=[(0.0, 100.0)])
    [pausy] = apply_evidence([_clip(60.0, 80.0, 0.5)], ev)
    assert not any("quieter" in r or "louder" in r for r in pausy.reasons), pausy.reasons
