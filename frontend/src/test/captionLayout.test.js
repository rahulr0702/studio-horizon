import { describe, expect, it } from "vitest";
import fixture from "./fixtures/caption_layout.json";
import { cueTokens, editCueText, effectiveStyle, keywordIds, layoutCue, regroup, setCueTiming, toggleEmphasis } from "../lib/captionLayout";
import { historyReducer } from "../lib/useHistory";

describe("preview/export parity", () => {
  it(`lays out all ${fixture.cases.length} fixture cases exactly like the renderer`, () => {
    for (const c of fixture.cases) {
      const style = effectiveStyle(fixture.presets, { preset: c.preset }, c.overrides);
      const got = layoutCue(c.words, style, c.aspect, fixture.safe_zones, c.profile);
      expect(got.lines).toEqual(c.expected.lines);
      expect(got.texts).toEqual(c.expected.texts);
      got.lineY.forEach((y, i) => expect(y).toBeCloseTo(c.expected.line_y[i], 4));
      for (const key of ["x", "y", "width"]) expect(got.box[key]).toBeCloseTo(c.expected.box[key], 4);
    }
  });
});

const words = "Discipline is not a feeling. It is a decision you make again.".split(" ");
const doc = regroup({
  duration: 10,
  tokens: words.map((text, i) => ({ id: `t${i}`, text, start: i * 0.5, end: i * 0.5 + 0.4, src: "transcript", emph: null })),
  cues: [],
  next_id: words.length,
}, "sentence", 42);

describe("caption document edits", () => {
  it("keeps the spoken timing of unchanged words when the text is corrected", () => {
    const next = editCueText(doc, "c0", "Discipline is never a feeling.");
    const tokens = cueTokens(next, next.cues[0]);
    expect(tokens.map((t) => t.text)).toEqual(["Discipline", "is", "never", "a", "feeling."]);
    expect([tokens[0].start, tokens[0].end]).toEqual([0, 0.4]);
    expect(tokens[2].src).toBe("edited");
    expect(tokens[2].start).toBeGreaterThanOrEqual(1.0);
    expect(tokens[2].end).toBeLessThanOrEqual(1.4);
    expect(doc.tokens[2].text).toBe("not"); // original untouched (undo depends on it)
  });

  it("refuses timing that would overlap a neighbouring caption", () => {
    expect(() => setCueTiming(doc, "c1", 1.0, 6)).toThrow();
    const moved = setCueTiming(doc, "c1", 2.6, 6);
    expect(moved.cues[1].start).toBe(2.6);
  });

  it("toggles one word's emphasis without changing the others", () => {
    const cue = doc.cues[0];
    const autoId = [...keywordIds(cueTokens(doc, cue))][0];
    const off = toggleEmphasis(doc, cue, autoId);
    expect(keywordIds(cueTokens(off, off.cues[0])).has(autoId)).toBe(false);
    const on = toggleEmphasis(off, off.cues[0], "t1");
    expect([...keywordIds(cueTokens(on, on.cues[0]))]).toEqual(["t1"]);
  });
});

describe("undo / redo", () => {
  it("walks back and forward and drops the redo branch after a new edit", () => {
    let s = { past: [], present: 0, future: [] };
    s = historyReducer(s, { type: "set", value: 1 });
    s = historyReducer(s, { type: "set", value: (v) => v + 1 });
    expect(s.present).toBe(2);
    s = historyReducer(s, { type: "undo" });
    s = historyReducer(s, { type: "undo" });
    expect(s.present).toBe(0);
    s = historyReducer(s, { type: "redo" });
    expect(s.present).toBe(1);
    s = historyReducer(s, { type: "set", value: 9 });
    expect(s.future).toEqual([]);
    expect(historyReducer(s, { type: "redo" })).toBe(s);
    s = historyReducer(s, { type: "reset", value: 5 });
    expect(s).toEqual({ past: [], present: 5, future: [] });
  });
});

describe("editing back-to-back speech", () => {
  it("keeps added words inside their caption so the next caption is not overlapped", () => {
    // Found in the browser (cycle 5): the save failed with "Captions must not overlap".
    const tight = "interview might contain six".split(" ");
    const tokens = tight.map((text, i) => ({ id: `t${i}`, text, start: i * 0.4, end: (i + 1) * 0.4, src: "transcript", emph: null }));
    const doc = { duration: 2, next_id: 4, tokens,
      cues: [{ id: "c0", token_ids: ["t0", "t1"], start: 0, end: 0.8 }, { id: "c1", token_ids: ["t2", "t3"], start: 0.8, end: 1.6 }] };
    for (const text of ["interview might extra", "extra interview might", "interview extra might"]) {
      const next = editCueText(doc, "c0", text);
      const words = cueTokens(next, next.cues[0]);
      expect(words.map((t) => t.text)).toEqual(text.split(" "));
      expect(next.cues[0].start).toBe(0);
      expect(next.cues[0].end).toBeLessThanOrEqual(0.8);          // never into the next caption
      words.forEach((t, k) => k && expect(t.start).toBeGreaterThanOrEqual(words[k - 1].end - 1e-9));
    }
  });
});
