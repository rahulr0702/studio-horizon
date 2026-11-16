"""Caption document, presets, style resolution and line layout.

One document per clip; times are clip-relative seconds; positions and sizes
are fractions of the output frame, so one document serves every aspect
ratio. Preview (frontend/src/lib/captionLayout.js) and export (ass.py) both
use ``layout_cue`` rules; ``tests/test_caption_parity.py`` checks they agree.
"""

from __future__ import annotations

import copy
import difflib
import re
from typing import Any, Iterable, Optional

DOC_VERSION = 1

# ── Fonts (bundled in assets/fonts, OFL 1.1, served to the browser too) ──────
# (family, weight) -> (libass font name, bold flag, file)
FONTS: dict[tuple[str, int], tuple[str, bool, str]] = {
    ("Poppins", 400): ("Poppins", False, "Poppins-Regular.ttf"),
    ("Poppins", 600): ("Poppins SemiBold", False, "Poppins-SemiBold.ttf"),
    ("Poppins", 700): ("Poppins", True, "Poppins-Bold.ttf"),
    ("Poppins", 800): ("Poppins ExtraBold", False, "Poppins-ExtraBold.ttf"),
    ("Poppins", 900): ("Poppins Black", False, "Poppins-Black.ttf"),
    ("Lato", 400): ("Lato", False, "Lato-Regular.ttf"),
    ("Lato", 700): ("Lato", True, "Lato-Bold.ttf"),
    ("Lato", 900): ("Lato Black", False, "Lato-Black.ttf"),
    ("Anton", 400): ("Anton", False, "Anton-Regular.ttf"),
}


def resolve_font(family: str, weight: int) -> tuple[str, bool, str]:
    """Closest bundled weight of the family (Poppins if the family is unknown)."""
    if not any(f == family for f, _ in FONTS):
        family = "Poppins"
    options = [w for f, w in FONTS if f == family]
    best = min(options, key=lambda w: (abs(w - int(weight)), -w))
    return FONTS[(family, best)]


# ── Presets: genuinely different rendering behaviour ─────────────────────────
PRESETS: dict[str, dict[str, Any]] = {
    "clean": {  # sentence subtitles on a soft box, no emphasis
        "grouping": "sentence", "max_chars": 34, "uppercase": False,  # two lines at 9:16
        "font": {"family": "Lato", "weight": 700, "size": 0.040, "line_height": 1.25},
        "fill": "#FFFFFF", "outline": {"color": "#000000", "width": 0.0},
        "shadow": {"color": "#000000", "opacity": 0.0, "offset": 0.0},
        "background": {"color": "#000000", "opacity": 0.6, "padding": 0.012},
        "box": {"x": 0.5, "y": 0.74, "width": 0.84}, "align": "center",
        "highlight": {"mode": "none", "color": "#FFD400"}, "animation": "fade",
    },
    "karaoke": {  # phrase on screen, the spoken word lights up in time
        "grouping": "phrase", "max_chars": 26, "uppercase": False,
        "font": {"family": "Poppins", "weight": 800, "size": 0.052, "line_height": 1.15},
        "fill": "#FFFFFF", "outline": {"color": "#000000", "width": 0.0045},
        "shadow": {"color": "#000000", "opacity": 0.5, "offset": 0.003},
        "background": {"color": "#000000", "opacity": 0.0, "padding": 0.0},
        "box": {"x": 0.5, "y": 0.66, "width": 0.86}, "align": "center",
        "highlight": {"mode": "active_word", "color": "#FFD400"}, "animation": "none",
    },
    "creator_bold": {  # short punchy chunks, display face, keyword colour, pop-in
        "grouping": "phrase", "max_chars": 16, "uppercase": True,
        "font": {"family": "Anton", "weight": 400, "size": 0.075, "line_height": 1.05},
        "fill": "#FFFFFF", "outline": {"color": "#000000", "width": 0.006},
        "shadow": {"color": "#000000", "opacity": 0.6, "offset": 0.004},
        "background": {"color": "#000000", "opacity": 0.0, "padding": 0.0},
        "box": {"x": 0.5, "y": 0.6, "width": 0.88}, "align": "center",
        "highlight": {"mode": "keywords", "color": "#22D3EE"}, "animation": "pop",
    },
}
DEFAULT_PRESET = "karaoke"

# Where captions may sit (frame fractions), clear of each platform's own UI.
SAFE_ZONES: dict[str, dict[str, float]] = {
    "tiktok": {"left": 0.06, "right": 0.84, "top": 0.12, "bottom": 0.78},
    "instagram_reels": {"left": 0.06, "right": 0.88, "top": 0.12, "bottom": 0.80},
    "youtube_shorts": {"left": 0.06, "right": 0.86, "top": 0.10, "bottom": 0.80},
    "master": {"left": 0.05, "right": 0.95, "top": 0.05, "bottom": 0.92},
}

_STOPWORDS = set("""a an and are as at be but by for from had has have he her his i if in into is it its
just me my no not of on or our she so than that the their them then there they this to too up us was we
were what when which who will with you your i'm it's don't that's you're""".split())
_SENTENCE_END = re.compile(r"[.!?][\"')\]’”]*$")
_PHRASE_BREAK = re.compile(r"[,;:.!?][\"')\]’”]*$")
PHRASE_PAUSE = 0.35


# ── Style resolution ─────────────────────────────────────────────────────────
# Caption style chosen at project creation (older theme names) -> preset, so a
# clip nobody has edited previews and renders with the same caption engine.
LEGACY_STYLE_PRESETS = {"default": "clean", "tiktok": "creator_bold", "youtube_shorts": "karaoke",
                        "instagram": "karaoke", "instagram_reels": "karaoke"}


def captions_off(style_name: Optional[str]) -> bool:
    return (style_name or "").strip().lower() in ("none", "off")


def with_creation_preset(project: Optional[dict], style_name: Optional[str]) -> dict:
    """Project style whose preset defaults to the one picked when the project was created."""
    return {"preset": LEGACY_STYLE_PRESETS.get(style_name or "", DEFAULT_PRESET), **(project or {})}


def deep_merge(base: dict, patch: Optional[dict]) -> dict:
    out = copy.deepcopy(base)
    for key, value in (patch or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def effective_style(project: Optional[dict], clip_overrides: Optional[dict]) -> dict:
    """Preset <- project overrides <- clip overrides. Nothing is deleted."""
    project = project or {}
    clip_overrides = clip_overrides or {}
    preset = clip_overrides.get("preset") or project.get("preset") or DEFAULT_PRESET
    base = copy.deepcopy(PRESETS.get(preset, PRESETS[DEFAULT_PRESET]))
    style = deep_merge(base, {k: v for k, v in project.items() if k != "preset"})
    style = deep_merge(style, {k: v for k, v in clip_overrides.items() if k != "preset"})
    style["preset"] = preset
    return style


def overridden_keys(clip_overrides: Optional[dict], prefix: str = "") -> set[str]:
    keys = set()
    for key, value in (clip_overrides or {}).items():
        path = f"{prefix}{key}"
        keys |= overridden_keys(value, path + ".") if isinstance(value, dict) else {path}
    return keys


# ── Document ─────────────────────────────────────────────────────────────────
def _norm(text: str) -> str:
    return re.sub(r"[^\w']+", "", text.lower())


def build_document(words: Iterable[Any], clip_start: float, clip_end: float, grouping: str = "phrase") -> dict:
    """Tokens from transcript words that start inside the clip (clip-relative)."""
    tokens = []
    for w in sorted(words, key=lambda w: w.start):
        text = " ".join(str(w.word).split())
        if not text or not (clip_start - 1e-6 <= w.start < clip_end):
            continue
        start = round(max(0.0, w.start - clip_start), 3)
        end = round(min(clip_end, max(w.end, w.start + 0.05)) - clip_start, 3)
        tokens.append({"id": f"t{len(tokens)}", "text": text, "start": start, "end": max(end, start + 0.05),
                       "src": "transcript", "emph": None})
    doc = {"doc_version": DOC_VERSION, "duration": round(clip_end - clip_start, 3), "grouping": grouping,
           "clip_start": round(clip_start, 3), "clip_end": round(clip_end, 3),
           "tokens": tokens, "cues": [], "next_id": len(tokens)}
    regroup(doc, grouping)
    return doc


def rebase_document(doc: dict, words: Iterable[Any], clip_start: float, clip_end: float, max_chars: int = 26) -> dict:
    """Follow a trim: keep edited words still inside, add transcript words newly included."""
    old_start, old_end = doc.get("clip_start"), doc.get("clip_end")
    if old_start is None or (abs(old_start - clip_start) < 1e-3 and abs(old_end - clip_end) < 1e-3):
        return doc
    duration = round(clip_end - clip_start, 3)
    shift = old_start - clip_start
    kept = []
    for tok in doc["tokens"]:
        start = tok["start"] + shift
        if 0.0 <= start < duration:
            kept.append(dict(tok, start=round(start, 3), end=round(min(tok["end"] + shift, duration), 3)))
    for w in words:
        inside_new = clip_start - 1e-6 <= w.start < clip_end
        inside_old = old_start - 1e-6 <= w.start < old_end
        text = " ".join(str(w.word).split())
        if inside_new and not inside_old and text:
            doc["next_id"] = doc.get("next_id", len(doc["tokens"])) + 1
            start = round(w.start - clip_start, 3)
            kept.append({"id": f"t{doc['next_id']}", "text": text, "start": start,
                         "end": round(min(max(w.end, w.start + 0.05) - clip_start, duration), 3),
                         "src": "transcript", "emph": None})
    kept.sort(key=lambda t: t["start"])
    doc.update(tokens=kept, clip_start=round(clip_start, 3), clip_end=round(clip_end, 3), duration=duration)
    return regroup(doc, doc.get("grouping", "phrase"), max_chars)


_HEX = re.compile(r"^#[0-9A-Fa-f]{6}$")
_CHOICES = {
    "grouping": {"word", "phrase", "sentence"}, "align": {"left", "center", "right"},
    "animation": {"none", "fade", "pop"}, "highlight.mode": {"none", "active_word", "keywords"},
    "font.family": {f for f, _ in FONTS}, "preset": set(PRESETS),
}
_RANGES = {
    "font.weight": (100, 900), "font.size": (0.015, 0.15), "font.line_height": (0.8, 2.0),
    "max_chars": (4, 80), "outline.width": (0.0, 0.02), "shadow.opacity": (0.0, 1.0),
    "shadow.offset": (0.0, 0.02), "background.opacity": (0.0, 1.0), "background.padding": (0.0, 0.05),
    "box.x": (0.0, 1.0), "box.y": (0.0, 1.0), "box.width": (0.1, 1.0),
}


def validate_style_patch(patch: Any, prefix: str = "") -> None:
    """Reject unknown keys, wrong types, bad colours and out-of-range numbers."""
    if not isinstance(patch, dict):
        raise ValueError(f"{prefix or 'style'} must be an object")
    template = PRESETS[DEFAULT_PRESET]
    for key, value in patch.items():
        path = f"{prefix}{key}"
        node = template
        for part in path.split("."):
            node = node.get(part) if isinstance(node, dict) else None
        if node is None and path != "preset":
            raise ValueError(f"Unknown caption style setting: {path}")
        if isinstance(node, dict):
            validate_style_patch(value, path + ".")
        elif path in _CHOICES:
            if value not in _CHOICES[path]:
                raise ValueError(f"{path} must be one of {sorted(_CHOICES[path])}")
        elif isinstance(node, bool):
            if not isinstance(value, bool):
                raise ValueError(f"{path} must be true or false")
        elif isinstance(node, (int, float)):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{path} must be a number")
            lo, hi = _RANGES.get(path, (0.0, 1.0))
            if not lo <= value <= hi:
                raise ValueError(f"{path} must be between {lo} and {hi}")
        elif str(path).endswith("color") or path == "fill":
            if not isinstance(value, str) or not _HEX.match(value):
                raise ValueError(f"{path} must be a #RRGGBB colour")


def validate_document(doc: Any) -> None:
    """Structural checks for a document sent by the editor."""
    if not isinstance(doc, dict) or not isinstance(doc.get("tokens"), list) or not isinstance(doc.get("cues"), list):
        raise ValueError("Caption document needs tokens and cues")
    duration = float(doc.get("duration", 0))
    if len(doc["tokens"]) > 5000:
        raise ValueError("Too many caption words")
    ids = set()
    for tok in doc["tokens"]:
        text = str(tok.get("text", "")).strip()
        if not text or len(text) > 60:
            raise ValueError("Every caption word needs 1-60 characters")
        if not (0 <= float(tok["start"]) < float(tok["end"]) <= duration + 0.05):
            raise ValueError(f"Word {text!r} has timing outside the clip")
        ids.add(tok["id"])
    previous_end = 0.0
    for cue in doc["cues"]:
        if not cue.get("token_ids") or any(i not in ids for i in cue["token_ids"]):
            raise ValueError("Every caption needs words that exist in the document")
        if float(cue["start"]) + 1e-6 < previous_end or float(cue["end"]) <= float(cue["start"]):
            raise ValueError("Captions must not overlap and must end after they start")
        previous_end = float(cue["end"])


def regroup(doc: dict, grouping: str, max_chars: int = 26) -> dict:
    """Rebuild cues from tokens. word | phrase | sentence."""
    doc["grouping"] = grouping
    cues, current = [], []
    tokens = doc["tokens"]

    def close():
        if current:
            cues.append({"id": f"c{len(cues)}", "token_ids": [t["id"] for t in current],
                         "start": current[0]["start"], "end": current[-1]["end"]})
            current.clear()

    for i, tok in enumerate(tokens):
        current.append(tok)
        nxt = tokens[i + 1] if i + 1 < len(tokens) else None
        length = sum(len(t["text"]) + 1 for t in current)
        if grouping == "word":
            close()
        elif grouping == "sentence":
            # max_chars is a hard cap (two lines for the presets): a long sentence
            # is split rather than allowed to fill the frame.
            too_long = nxt is not None and length + len(nxt["text"]) > max_chars
            if _SENTENCE_END.search(tok["text"]) or (nxt and nxt["start"] - tok["end"] > 1.5) or too_long:
                close()
        else:  # phrase
            pause = nxt is not None and nxt["start"] - tok["end"] >= PHRASE_PAUSE
            too_long = nxt is not None and length + len(nxt["text"]) > max_chars
            if _PHRASE_BREAK.search(tok["text"]) or pause or too_long:
                close()
    close()
    doc["cues"] = cues
    return doc


def _tokens_by_id(doc: dict) -> dict:
    return {t["id"]: t for t in doc["tokens"]}


def cue_tokens(doc: dict, cue: dict) -> list[dict]:
    by_id = _tokens_by_id(doc)
    return [by_id[i] for i in cue["token_ids"] if i in by_id]


def edit_cue_text(doc: dict, cue_id: str, new_text: str) -> dict:
    """Replace a cue's words; matched words keep their spoken timing."""
    cue = next(c for c in doc["cues"] if c["id"] == cue_id)
    old = cue_tokens(doc, cue)
    new_words = new_text.split()
    if not new_words:
        raise ValueError("A caption cannot be empty; delete the cue instead.")
    sm = difflib.SequenceMatcher(a=[_norm(t["text"]) for t in old], b=[_norm(w) for w in new_words], autojunk=False)
    result: list[dict] = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            for k in range(i2 - i1):
                tok = dict(old[i1 + k]); tok["text"] = new_words[j1 + k]; result.append(tok)
            continue
        if j1 == j2:
            continue  # deleted words
        # inserted/replaced words share the span of what they replace
        span_start = old[i1]["start"] if i1 < len(old) else (result[-1]["end"] if result else cue["start"])
        span_end = old[i2 - 1]["end"] if i2 > i1 else (old[i1]["start"] if i1 < len(old) else cue["end"])
        if span_end - span_start < 0.05 * (j2 - j1):
            # No gap (real speech is back to back): share the neighbouring word's
            # time instead of spilling past the cue into the next one (cycle 5).
            if i2 == i1 and i1 < len(old):  # inserted before a kept word: its first half
                nb = old[i1]
                mid = round((nb["start"] + nb["end"]) / 2, 3)
                span_start, span_end = nb["start"], mid
                old[i1] = dict(nb, start=mid)
            elif result:  # appended after the last kept word: its second half
                prev = result[-1]
                mid = round((prev["start"] + prev["end"]) / 2, 3)
                span_start, span_end = mid, prev["end"]
                prev["end"] = mid
            else:
                span_end = span_start + 0.05 * (j2 - j1)
        step = (span_end - span_start) / (j2 - j1)
        for k in range(j2 - j1):
            doc["next_id"] += 1
            result.append({"id": f"t{doc['next_id']}", "text": new_words[j1 + k],
                           "start": round(span_start + k * step, 3), "end": round(span_start + (k + 1) * step, 3),
                           "src": "edited", "emph": None})
    old_ids = {t["id"] for t in old}
    first = next((n for n, t in enumerate(doc["tokens"]) if t["id"] in old_ids), len(doc["tokens"]))
    doc["tokens"] = [t for t in doc["tokens"] if t["id"] not in old_ids]
    doc["tokens"][first:first] = result
    cue["token_ids"] = [t["id"] for t in result]
    cue["start"], cue["end"] = result[0]["start"], result[-1]["end"]
    return doc


def set_cue_timing(doc: dict, cue_id: str, start: float, end: float) -> dict:
    """Move/stretch a cue; its words keep their relative rhythm."""
    idx = next(n for n, c in enumerate(doc["cues"]) if c["id"] == cue_id)
    cue = doc["cues"][idx]
    lo = doc["cues"][idx - 1]["end"] if idx > 0 else 0.0
    hi = doc["cues"][idx + 1]["start"] if idx + 1 < len(doc["cues"]) else doc["duration"]
    if not (lo - 1e-6 <= start < end <= hi + 1e-6):
        raise ValueError(f"Cue must stay between {lo:.2f}s and {hi:.2f}s and end after it starts.")
    old_s, old_e = cue["start"], cue["end"]
    scale = (end - start) / max(old_e - old_s, 1e-6)
    for tok in cue_tokens(doc, cue):
        tok["start"] = round(start + (tok["start"] - old_s) * scale, 3)
        tok["end"] = round(start + (tok["end"] - old_s) * scale, 3)
    cue["start"], cue["end"] = round(start, 3), round(end, 3)
    cue["manual"] = True
    return doc


def keyword_ids(tokens: list[dict]) -> set[str]:
    """Emphasised tokens: explicit choices, else the longest content word per cue."""
    chosen = {t["id"] for t in tokens if t.get("emph") is True}
    if any(t.get("emph") is not None for t in tokens):
        return chosen
    content = [t for t in tokens if _norm(t["text"]) not in _STOPWORDS and len(_norm(t["text"])) >= 4]
    return {max(content, key=lambda t: len(_norm(t["text"])))["id"]} if content else set()


# ── Layout shared with the preview ───────────────────────────────────────────
def chars_per_line(style: dict, aspect: float) -> int:
    """aspect = width / height of the output frame."""
    size = style["font"]["size"]  # fraction of frame height
    avg_char = 0.48 if style["font"]["family"] == "Anton" else 0.56
    return max(6, min(int(style.get("max_chars", 26)), int(style["box"]["width"] * aspect / (size * avg_char))))


def wrap(texts: list[str], limit: int) -> list[list[int]]:
    """Greedy line breaking by characters; returns token indexes per line."""
    lines, current, length = [], [], 0
    for i, text in enumerate(texts):
        add = len(text) + (1 if current else 0)
        if current and length + add > limit:
            lines.append(current); current, length = [], 0; add = len(text)
        current.append(i); length += add
    if current:
        lines.append(current)
    return lines


def balanced_wrap(texts: list[str], limit: int) -> list[list[int]]:
    """Same number of lines as greedy wrapping, longest line as short as possible.

    Exact DP over break points (captions are a few words). Ties keep the
    earlier break, so the result is deterministic; the preview mirrors this.
    """
    n_lines = len(wrap(texts, limit))
    n = len(texts)
    if n_lines < 2:
        return [list(range(n))] if n else []

    def width(i: int, j: int) -> int:  # tokens i..j-1 on one line
        return sum(len(t) for t in texts[i:j]) + (j - i - 1)

    inf = float("inf")
    best = [[inf] * (n + 1) for _ in range(n_lines + 1)]
    cut = [[0] * (n + 1) for _ in range(n_lines + 1)]
    best[0][0] = 0
    for k in range(1, n_lines + 1):
        for j in range(1, n + 1):
            for i in range(k - 1, j):
                cost = max(best[k - 1][i], width(i, j))
                if cost < best[k][j]:
                    best[k][j], cut[k][j] = cost, i
    lines, j = [], n
    for k in range(n_lines, 0, -1):
        i = cut[k][j]
        lines.append(list(range(i, j)))
        j = i
    return lines[::-1]


def clamp_to_safe_zone(style: dict, n_lines: int, profile: str) -> dict:
    zone = SAFE_ZONES.get(profile, SAFE_ZONES["master"])
    box = dict(style["box"])
    width = min(box["width"], zone["right"] - zone["left"])
    half_h = n_lines * style["font"]["size"] * style["font"]["line_height"] / 2
    box["width"] = width
    box["x"] = min(max(box["x"], zone["left"] + width / 2), zone["right"] - width / 2)
    box["y"] = min(max(box["y"], zone["top"] + half_h), zone["bottom"] - half_h)
    return box


def layout_cue(texts: list[str], style: dict, aspect: float, profile: str) -> dict:
    """Lines, their centre y and the clamped box, in frame fractions."""
    shown = [t.upper() if style.get("uppercase") else t for t in texts]
    zone = SAFE_ZONES.get(profile, SAFE_ZONES["master"])
    fitted = deep_merge(style, {"box": {"width": min(style["box"]["width"], zone["right"] - zone["left"])}})
    lines = balanced_wrap(shown, chars_per_line(fitted, aspect))
    box = clamp_to_safe_zone(style, len(lines), profile)
    step = style["font"]["size"] * style["font"]["line_height"]
    ys = [round(box["y"] + (i - (len(lines) - 1) / 2) * step, 5) for i in range(len(lines))]
    return {"lines": lines, "line_y": ys, "box": {k: round(v, 5) for k, v in box.items()}, "texts": shown}
