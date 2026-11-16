"""The boundary benchmark runs on a stored transcript and reports clean edges."""

import json

from services.benchmark.clip_boundaries import load_transcript, measure


def test_measure_reports_sentence_aligned_clips(tmp_path):
    sentences = [
        "Here is the secret nobody tells you about building habits.",
        "You do not rise to the level of your goals.",
        "You fall to the level of your systems every single day.",
        "So the real question is what system you are running right now.",
    ] * 4
    words, t = [], 0.0
    for sentence in sentences:
        for token in sentence.split():
            words.append({"word": token, "start": round(t, 3), "end": round(t + 0.4, 3), "confidence": 0.9})
            t += 0.5
        t += 0.3
    segments = [
        {"segment_id": f"s{n}", "index": n // 11, "start": chunk[0]["start"], "end": chunk[-1]["end"],
         "text": " ".join(w["word"] for w in chunk), "words": chunk}
        for n in range(0, len(words), 11) for chunk in [words[n:n + 11]]
    ]
    path = tmp_path / "t.json"
    path.write_text(json.dumps({
        "transcript_id": "t", "video_id": "vid", "duration_seconds": t + 1,
        "model_name": "base", "segments": segments,
    }))

    report = measure(load_transcript(path), top_n=3)

    assert report["selected"] >= 1
    assert report["midword_cuts"] == 0
    assert report["end_on_sentence"] == report["selected"]
