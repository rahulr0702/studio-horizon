"""Render a caption document to an ASS file for libass (FFmpeg subtitles=).

Every line is its own event at an explicit \\pos, so line spacing, safe-zone
clamping and wrapping are exactly the ones the browser preview computes.
libass limitation: with a background box (BorderStyle 3) the text outline is
not drawn; the preview mirrors that.
"""

from __future__ import annotations

from .model import cue_tokens, keyword_ids, layout_cue, resolve_font


def ass_color(hex_color: str, opacity: float = 1.0) -> str:
    h = hex_color.lstrip("#")
    r, g, b = h[0:2], h[2:4], h[4:6]
    alpha = max(0, min(255, round(255 * (1.0 - float(opacity)))))
    return f"&H{alpha:02X}{b}{g}{r}".upper()


def _ts(seconds: float) -> str:
    cs = max(0, round(seconds * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def _esc(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "(").replace("}", ")")


def render_ass(doc: dict, style: dict, width: int, height: int, profile: str) -> str:
    font_name, bold, _ = resolve_font(style["font"]["family"], style["font"]["weight"])
    size_px = style["font"]["size"] * height
    bg = style["background"]
    boxed = float(bg.get("opacity", 0)) > 0
    outline_px = (bg.get("padding", 0) if boxed else style["outline"]["width"]) * height
    outline_col = ass_color(bg["color"], bg["opacity"]) if boxed else ass_color(style["outline"]["color"])
    shadow = style["shadow"]
    shadow_px = 0.0 if boxed else shadow.get("offset", 0) * height
    back_col = ass_color(shadow["color"], shadow.get("opacity", 0))
    fill = ass_color(style["fill"])
    hl = ass_color(style["highlight"]["color"])
    an = {"left": 4, "center": 5, "right": 6}[style.get("align", "center")]

    out = [
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {width}", f"PlayResY: {height}",
        "ScaledBorderAndShadow: yes", "WrapStyle: 2", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, "
        "Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Cap,{font_name},{size_px:.1f},{fill},{hl},{outline_col},{back_col},{-1 if bold else 0},0,0,0,"
        f"100,100,0,0,{3 if boxed else 1},{outline_px:.1f},{shadow_px:.1f},{an},0,0,0,1",
        "", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    mode = style["highlight"]["mode"]
    for cue in doc["cues"]:
        tokens = cue_tokens(doc, cue)
        if not tokens:
            continue
        lay = layout_cue([t["text"] for t in tokens], style, width / height, profile)
        box = lay["box"]
        x = {"left": box["x"] - box["width"] / 2, "center": box["x"], "right": box["x"] + box["width"] / 2}[
            style.get("align", "center")] * width
        keys = keyword_ids(tokens) if mode == "keywords" else set()
        # karaoke: one time slice per spoken word; otherwise one slice per cue
        if mode == "active_word":
            slices = [(tok["start"] if k else cue["start"],
                       tokens[k + 1]["start"] if k + 1 < len(tokens) else cue["end"], k)
                      for k, tok in enumerate(tokens)]
        else:
            slices = [(cue["start"], cue["end"], None)]
        for n, (s, e, active) in enumerate(slices):
            if e <= s:
                continue
            anim = ""
            if style.get("animation") == "fade" and len(slices) == 1:
                anim = r"\fad(120,80)"
            elif style.get("animation") == "pop" and n == 0:
                anim = r"\fscx112\fscy112\t(0,140,\fscx100\fscy100)"
            for line_idx, y in zip(lay["lines"], lay["line_y"]):
                parts = []
                for i in line_idx:
                    word = _esc(lay["texts"][i])
                    lit = i == active or tokens[i]["id"] in keys
                    parts.append(f"{{\\1c{hl}}}{word}{{\\1c{fill}}}" if lit else word)
                text = f"{{\\an{an}\\pos({x:.1f},{y * height:.1f}){anim}}}" + " ".join(parts)
                out.append(f"Dialogue: 0,{_ts(s)},{_ts(e)},Cap,,0,0,0,,{text}")
    return "\n".join(out) + "\n"
