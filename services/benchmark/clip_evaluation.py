"""Per-clip quality evaluation: measure what can be measured, leave the rest to a reviewer.

Every dimension returns ``{"status", "evidence"}`` with status one of
``pass`` / ``warn`` / ``fail`` / ``unmeasured`` / ``unrated``. There is no
blended score and no virality estimate: hook strength, narrative coherence
and overall usefulness are human judgements and stay ``unrated`` until a
reviewer rates them (1-5). The verdict says why a clip passes, fails or needs
review, in words.

Used by the real-video benchmark (docs/VIDEO_INTELLIGENCE_EVALUATION.md).
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Optional, Sequence

_SENTENCE_END = re.compile(r"[.?!][\"')\]’”]*$")
_WORD = re.compile(r"[a-z0-9']+")
# Openings that usually lean on something said before the clip.
DANGLING_OPENERS = {"and", "but", "so", "because", "which", "then", "also", "or", "that's", "it's", "this", "that",
                    "it", "he", "she", "they", "them", "these", "those", "there"}

# Sentences that announce what comes next ("Here is a practical example.").
SET_UP = re.compile(r"^(here(?:'s| is| are)|let me|let's|imagine|picture this|for example|consider this|"
                    r"the (?:answer|reason|secret|trick) is)\b[^.!?]{0,60}[.!:]?$", re.IGNORECASE)
# People referred to as if already introduced.
_PERSON_PRONOUN = re.compile(r"\b(she|he|her|him|they|them)\b", re.IGNORECASE)

# Duration ranges a creator would accept per category (seconds), not a target.
CATEGORY_PROFILES: dict[str, dict[str, Any]] = {
    "speech": {"duration": (15.0, 60.0), "sentences": True},       # motivational, vlog, education, podcast
    "conversation": {"duration": (15.0, 60.0), "sentences": True},  # interview, multi-speaker
    "music": {"duration": (10.0, 45.0), "sentences": False},       # lyric lines, chorus
    "screen_recording": {"duration": (15.0, 90.0), "sentences": True},
    "no_speech": {"duration": (5.0, 60.0), "sentences": False},
}
HUMAN_ONLY = ("hook_strength", "narrative_coherence", "overall_usefulness")
DIMENSIONS = (
    "hook_strength", "context_completeness", "narrative_coherence", "beginning_quality", "ending_quality",
    "speech_completeness", "caption_accuracy", "caption_sync", "visual_framing", "audio_quality",
    "scene_continuity", "duration_suitability", "overall_usefulness",
)


def _r(status: str, evidence: str) -> dict:
    return {"status": status, "evidence": evidence}


def normalise_words(texts: Iterable[str]) -> list[str]:
    return [w for t in texts for w in _WORD.findall(str(t).lower())]


def word_error_rate(reference: Sequence[str], hypothesis: Sequence[str]) -> float:
    """Levenshtein distance over words / reference length."""
    ref, hyp = list(reference), list(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1] / len(ref)


def _inside(words: Sequence[Any], start: float, end: float) -> list[Any]:
    return [w for w in words if start - 1e-6 <= w.start < end]


def evaluate_clip(
    start: float,
    end: float,
    words: Sequence[Any],
    *,
    category: str = "speech",
    quality: Optional[dict] = None,
    scene_cuts: Sequence[float] = (),
    reference_words: Optional[Sequence[Any]] = None,
    loudness: Optional[dict] = None,
    human: Optional[dict] = None,
) -> dict:
    """Evaluate one clip [start, end) of a video (absolute seconds).

    words: transcript words of the whole video (``.word``, ``.start``, ``.end``).
    quality: the export quality report (services/video_rendering_engine/quality.py).
    reference_words: ground-truth words for caption accuracy, when known.
    loudness: {"integrated_lufs", "true_peak_dbtp"} measured on the exported clip.
    human: {"hook_strength": 1-5, "narrative_coherence": 1-5, "overall_usefulness": 1-5, "notes": str}.
    """
    profile = CATEGORY_PROFILES.get(category, CATEGORY_PROFILES["speech"])
    words = sorted(words, key=lambda w: w.start)
    inside = _inside(words, start, end)
    before = [w for w in words if w.end <= start + 1e-6]
    out: dict[str, dict] = {}
    texts = [str(w.word).strip() for w in inside]

    # ── edges ─────────────────────────────────────────────────────────────
    cut_start = [w.word for w in words if w.start + 0.05 < start < w.end - 0.05]
    cut_end = [w.word for w in words if w.start + 0.05 < end < w.end - 0.05]
    lead = (inside[0].start - start) if inside else None
    tail = (end - inside[-1].end) if inside else None
    if cut_start:
        out["beginning_quality"] = _r("fail", f"starts inside the word {cut_start[0]!r}")
    elif lead is not None and lead > 1.5:
        out["beginning_quality"] = _r("warn", f"{lead:.1f}s before the first word")
    else:
        out["beginning_quality"] = _r("pass", "starts between words" + (f", {lead:.2f}s lead-in" if lead is not None else ""))
    if cut_end:
        out["ending_quality"] = _r("fail", f"ends inside the word {cut_end[0]!r}")
    elif tail is not None and tail > 2.0:
        out["ending_quality"] = _r("warn", f"{tail:.1f}s after the last word")
    else:
        out["ending_quality"] = _r("pass", "ends between words" + (f", {tail:.2f}s tail" if tail is not None else ""))

    # ── speech completeness and context ───────────────────────────────────
    if not inside:
        out["speech_completeness"] = _r("unmeasured" if not profile["sentences"] else "warn", "no transcript words in the clip")
        out["context_completeness"] = _r("unmeasured", "no words to check")
    elif profile["sentences"]:
        # with nothing before it, a lowercase first word means the source itself starts mid-sentence
        starts_sentence = (texts[0][:1].isupper() or not texts[0][:1].isalpha()) if not before             else bool(_SENTENCE_END.search(str(before[-1].word).strip()))
        ends_sentence = bool(_SENTENCE_END.search(texts[-1]))
        sentences = sum(1 for t in texts if _SENTENCE_END.search(t))
        problems = [p for p, bad in (("starts mid-sentence", not starts_sentence), ("ends mid-sentence", not ends_sentence)) if bad]
        out["speech_completeness"] = _r("warn" if problems else "pass",
                                        f"{sentences} sentence end(s); " + ("; ".join(problems) if problems else "whole sentences"))
        first = normalise_words(texts[:1])
        dangling = first and first[0] in DANGLING_OPENERS
        sentence_ends = [i for i, t in enumerate(texts) if _SENTENCE_END.search(t)]
        first_sentence = " ".join(texts[: (sentence_ends[0] + 1) if sentence_ends else len(texts)])
        pronoun = _PERSON_PRONOUN.search(first_sentence)
        if dangling:
            out["context_completeness"] = _r("warn", f"opens with {texts[0]!r}, which may lean on earlier context")
        elif pronoun:
            out["context_completeness"] = _r("warn", f"first sentence refers to {pronoun.group(0)!r} without saying who")
        else:
            out["context_completeness"] = _r("pass", f"opens with {texts[0]!r}")
        last_start = (sentence_ends[-2] + 1) if len(sentence_ends) > 1 else 0
        last_sentence = " ".join(texts[last_start:])
        after = [w for w in words if w.start >= end - 1e-6]
        if SET_UP.match(last_sentence) and after and after[0].start - inside[-1].end <= 3.0:
            out["ending_quality"] = _r("warn", f"ends on a set-up ({last_sentence!r}); its payoff is after the clip")
    else:  # music: lyric lines; a line edge is a pause before/after
        gap_before = inside[0].start - (before[-1].end if before else 0.0)
        after = [w for w in words if w.start >= end - 1e-6]
        gap_after = (after[0].start if after else end + 9) - inside[-1].end
        ok = gap_before >= 0.3 and gap_after >= 0.3
        sung = min(1.0, sum(min(w.end, end) - max(w.start, start) for w in inside) / max(0.01, end - start))
        out["speech_completeness"] = _r("pass" if ok and sung >= 0.4 else "warn",
                                        f"lyric-line edges: {gap_before:.2f}s pause before, {gap_after:.2f}s after; "
                                        f"vocals in {sung:.0%} of the clip" + ("" if sung >= 0.4 else " (mostly instrumental or fade)"))
        out["context_completeness"] = _r("unmeasured", "lyrics: context judged by a reviewer")

    # ── duration ──────────────────────────────────────────────────────────
    lo, hi = profile["duration"]
    length = end - start
    out["duration_suitability"] = _r("pass" if lo <= length <= hi else "warn",
                                     f"{length:.1f}s (accepted {lo:.0f}-{hi:.0f}s for {category})")

    # ── captions ──────────────────────────────────────────────────────────
    if reference_words is not None:
        ref = normalise_words(w.word for w in _inside(reference_words, start, end))
        wer = word_error_rate(ref, normalise_words(texts))
        out["caption_accuracy"] = _r("pass" if wer <= 0.10 else "warn" if wer <= 0.25 else "fail",
                                     f"word error rate {wer:.0%} against the reference ({len(ref)} words)")
    else:
        out["caption_accuracy"] = _r("unmeasured", "no reference transcript for this video")
    checks = {c["name"]: c for c in (quality or {}).get("checks", [])}
    if "audio-video sync" in checks:
        sync = checks["audio-video sync"]
        caps = checks.get("captions present")
        bad = not sync["ok"] or (caps is not None and not caps["ok"])
        out["caption_sync"] = _r("fail" if not sync["ok"] else "warn" if bad else "pass",
                                 "captions come from word timestamps; " + sync["detail"] if sync["ok"] else sync["detail"])
    else:
        out["caption_sync"] = _r("unmeasured", "no export quality report")

    # ── picture and sound ─────────────────────────────────────────────────
    if quality:
        aspect = checks.get("aspect ratio", {"ok": True})
        unsafe = checks.get("caption safe zone")
        status = "fail" if not aspect["ok"] else "warn" if unsafe and not unsafe["ok"] else "pass"
        out["visual_framing"] = _r(status, f"layout {quality.get('layout') or 'unknown'}; "
                                           + ("captions clear of platform buttons" if not unsafe or unsafe["ok"] else unsafe["detail"])
                                           + "; subject tracking not available")
    else:
        out["visual_framing"] = _r("unmeasured", "no export quality report")
    if loudness and loudness.get("integrated_lufs") is not None:
        lufs, peak = loudness["integrated_lufs"], loudness.get("true_peak_dbtp")
        loud_ok = -24.0 <= lufs <= -9.0
        peak_ok = peak is None or peak <= -1.0
        out["audio_quality"] = _r("pass" if loud_ok and peak_ok else "warn",
                                  f"{lufs:.1f} LUFS integrated" + (f", true peak {peak:.1f} dBTP" if peak is not None else "")
                                  + ("" if loud_ok else "; outside -24..-9 LUFS (platforms normalise near -14)")
                                  + ("" if peak_ok else "; peaks above -1 dBTP may clip after encoding"))
    else:
        out["audio_quality"] = _r("unmeasured", "export loudness not measured")
    if scene_cuts is not None and len(scene_cuts):
        flashes = [c for c in scene_cuts if start < c < start + 0.4 or end - 0.4 < c < end]
        out["scene_continuity"] = _r("warn" if flashes else "pass",
                                     f"shot change {min(flashes, key=lambda c: abs(c - start)):.2f}s leaves a flash frame at an edge"
                                     if flashes else f"{sum(1 for c in scene_cuts if start < c < end)} shot change(s) inside, none at the edges")
    else:
        out["scene_continuity"] = _r("unmeasured", "no shot-change data")

    # ── human judgement ───────────────────────────────────────────────────
    hook_text = " ".join(texts[:15])
    for name in HUMAN_ONLY:
        rating = (human or {}).get(name)
        if rating is None:
            out[name] = _r("unrated", f"opening: {hook_text!r}" if name == "hook_strength" and hook_text else "needs a reviewer")
        else:
            out[name] = _r("pass" if rating >= 4 else "warn" if rating == 3 else "fail", f"reviewer rating {rating}/5")

    failed = [k for k in DIMENSIONS if out[k]["status"] == "fail"]
    review = [k for k in DIMENSIONS if out[k]["status"] in ("warn", "unrated")]
    verdict = "fail" if failed else "needs_review" if review else "pass"
    why = (f"fails: {', '.join(failed)}" if failed else
           f"needs review: {', '.join(review)}" if review else "every dimension passed")
    return {"start": round(start, 3), "end": round(end, 3), "category": category, "verdict": verdict, "why": why,
            "dimensions": {k: out[k] for k in DIMENSIONS}}


def redundancy(clip_texts: Sequence[Sequence[str]], threshold: float = 0.6) -> list[Optional[int]]:
    """For each clip, the index of an earlier clip it mostly repeats (by words), else None.

    Time overlap misses a chorus sung again later: same words, different time.
    """
    sets = [set(normalise_words(t)) for t in clip_texts]
    out: list[Optional[int]] = []
    for i, s in enumerate(sets):
        dup = next((j for j in range(i) if s and sets[j] and len(s & sets[j]) / min(len(s), len(sets[j])) >= threshold), None)
        out.append(dup)
    return out


def match_reference(selected: Sequence[tuple[float, float]], reference: Sequence[tuple[float, float]],
                    min_overlap: float = 0.5) -> dict:
    """Compare selected clips with reference (human-selected) moments.

    A reference moment counts as found when one selected clip covers at least
    ``min_overlap`` of it; a selected clip is on target when it overlaps any
    reference moment by the same share of its own length.
    """
    def overlap(a, b):
        return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))

    found = [any(overlap(s, r) >= min_overlap * (r[1] - r[0]) for s in selected) for r in reference]
    on_target = [any(overlap(s, r) >= min_overlap * (s[1] - s[0]) for r in reference) for s in selected]
    return {
        "reference_found": sum(found), "reference_total": len(reference),
        "selected_on_target": sum(on_target), "selected_total": len(selected),
        "recall": round(sum(found) / len(reference), 3) if reference else None,
        "precision": round(sum(on_target) / len(selected), 3) if selected else None,
    }
