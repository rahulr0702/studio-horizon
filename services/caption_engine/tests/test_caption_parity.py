"""Preview/export parity: the browser and the renderer lay captions out alike.

The export layout (model.layout_cue) is written to a fixture file that the
frontend test (frontend/src/test/captionLayout.test.js) replays through the
JavaScript port. This test fails when the fixture is stale; regenerate with
``python -m services.caption_engine.tests.test_caption_parity``.
"""

import json
from pathlib import Path

from services.caption_engine.model import PRESETS, SAFE_ZONES, effective_style, layout_cue

FIXTURE = Path(__file__).resolve().parents[3] / "frontend" / "src" / "test" / "fixtures" / "caption_layout.json"

TEXTS = [
    "Discipline is not a feeling.",
    "pacing, and standalone structure to propose boundaries, and then you decide",
    "REAL IQ LOOKS AT",
    "I",
    "Supercalifragilistic words never fit nicely on vertical video screens at all",
]
OVERRIDES = [{}, {"box": {"x": 0.95, "y": 0.99, "width": 1.0}}, {"font": {"size": 0.03}, "align": "left"}]
FRAMES = [(1080, 1920, "tiktok"), (1080, 1080, "instagram_reels"), (1920, 1080, "master")]


def build_cases() -> list[dict]:
    cases = []
    for preset in PRESETS:
        for override in OVERRIDES:
            style = effective_style({"preset": preset}, override)
            for width, height, profile in FRAMES:
                for text in TEXTS:
                    words = text.split()
                    cases.append({
                        "preset": preset, "overrides": override, "aspect": width / height, "profile": profile,
                        "words": words, "expected": layout_cue(words, style, width / height, profile),
                    })
    return cases


def payload() -> dict:
    return {"presets": PRESETS, "safe_zones": SAFE_ZONES, "cases": build_cases()}


def test_fixture_matches_the_export_layout():
    assert FIXTURE.exists(), "run: python -m services.caption_engine.tests.test_caption_parity"
    assert json.loads(FIXTURE.read_text(encoding="utf-8")) == json.loads(json.dumps(payload())), (
        "Caption layout changed: regenerate the fixture and re-run the frontend parity test"
    )


if __name__ == "__main__":
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE.write_text(json.dumps(payload(), indent=1), encoding="utf-8")
    print(f"wrote {FIXTURE} ({len(build_cases())} cases)")
