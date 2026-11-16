// Caption layout and document edits for the live preview.
// Mirrors services/caption_engine/model.py line for line; the parity test
// (src/test/captionLayout.test.js + services/caption_engine/tests/
// test_caption_parity.py) fails if the two drift apart.

const STOPWORDS = new Set(`a an and are as at be but by for from had has have he her his i if in into is it its
just me my no not of on or our she so than that the their them then there they this to too up us was we
were what when which who will with you your i'm it's don't that's you're`.split(/\s+/));
const SENTENCE_END = /[.!?]["')\]’”]*$/;
const PHRASE_BREAK = /[,;:.!?]["')\]’”]*$/;
const PHRASE_PAUSE = 0.35;

export const round5 = (v) => Math.round(v * 1e5) / 1e5;
const round3 = (v) => Math.round(v * 1e3) / 1e3;
export const norm = (text) => text.toLowerCase().replace(/[^\p{L}\p{N}_']+/gu, "");

export function deepMerge(base, patch) {
  const out = structuredClone(base);
  for (const [key, value] of Object.entries(patch || {})) {
    if (value && typeof value === "object" && !Array.isArray(value) && out[key] && typeof out[key] === "object") {
      out[key] = deepMerge(out[key], value);
    } else {
      out[key] = structuredClone(value);
    }
  }
  return out;
}

export function effectiveStyle(presets, project = {}, overrides = {}, fallback = "karaoke") {
  const preset = overrides?.preset || project?.preset || fallback;
  const strip = (o) => Object.fromEntries(Object.entries(o || {}).filter(([k]) => k !== "preset"));
  const style = deepMerge(deepMerge(presets[preset] || presets[fallback], strip(project)), strip(overrides));
  style.preset = preset;
  return style;
}

export function charsPerLine(style, aspect) {
  const size = style.font.size;
  const avgChar = style.font.family === "Anton" ? 0.48 : 0.56;
  return Math.max(6, Math.min(Math.trunc(style.max_chars ?? 26), Math.trunc((style.box.width * aspect) / (size * avgChar))));
}

export function wrap(texts, limit) {
  const lines = [];
  let current = [];
  let length = 0;
  texts.forEach((text, i) => {
    let add = text.length + (current.length ? 1 : 0);
    if (current.length && length + add > limit) {
      lines.push(current);
      current = [];
      length = 0;
      add = text.length;
    }
    current.push(i);
    length += add;
  });
  if (current.length) lines.push(current);
  return lines;
}

export function balancedWrap(texts, limit) {
  const nLines = wrap(texts, limit).length;
  const n = texts.length;
  if (nLines < 2) return n ? [texts.map((_, i) => i)] : [];
  const width = (i, j) => texts.slice(i, j).reduce((s, t) => s + t.length, 0) + (j - i - 1);
  const best = Array.from({ length: nLines + 1 }, () => Array(n + 1).fill(Infinity));
  const cut = Array.from({ length: nLines + 1 }, () => Array(n + 1).fill(0));
  best[0][0] = 0;
  for (let k = 1; k <= nLines; k += 1) {
    for (let j = 1; j <= n; j += 1) {
      for (let i = k - 1; i < j; i += 1) {
        const cost = Math.max(best[k - 1][i], width(i, j));
        if (cost < best[k][j]) {
          best[k][j] = cost;
          cut[k][j] = i;
        }
      }
    }
  }
  const lines = [];
  let j = n;
  for (let k = nLines; k > 0; k -= 1) {
    const i = cut[k][j];
    lines.push(Array.from({ length: j - i }, (_, m) => i + m));
    j = i;
  }
  return lines.reverse();
}

export function clampToSafeZone(style, nLines, zones, profile) {
  const zone = zones[profile] || zones.master;
  const box = { ...style.box };
  const width = Math.min(box.width, zone.right - zone.left);
  const halfH = (nLines * style.font.size * style.font.line_height) / 2;
  box.width = width;
  box.x = Math.min(Math.max(box.x, zone.left + width / 2), zone.right - width / 2);
  box.y = Math.min(Math.max(box.y, zone.top + halfH), zone.bottom - halfH);
  return box;
}

export function layoutCue(texts, style, aspect, zones, profile) {
  const shown = texts.map((t) => (style.uppercase ? t.toUpperCase() : t));
  const zone = zones[profile] || zones.master;
  const fitted = deepMerge(style, { box: { width: Math.min(style.box.width, zone.right - zone.left) } });
  const lines = balancedWrap(shown, charsPerLine(fitted, aspect));
  const box = clampToSafeZone(style, lines.length, zones, profile);
  const step = style.font.size * style.font.line_height;
  const lineY = lines.map((_, i) => round5(box.y + (i - (lines.length - 1) / 2) * step));
  return { lines, lineY, box: Object.fromEntries(Object.entries(box).map(([k, v]) => [k, round5(v)])), texts: shown };
}

export function keywordIds(tokens) {
  const chosen = new Set(tokens.filter((t) => t.emph === true).map((t) => t.id));
  if (tokens.some((t) => t.emph !== null && t.emph !== undefined)) return chosen;
  let best = null;
  for (const t of tokens) {
    const n = norm(t.text);
    if (STOPWORDS.has(n) || n.length < 4) continue;
    if (!best || n.length > norm(best.text).length) best = t;
  }
  return best ? new Set([best.id]) : new Set();
}

// ── Document edits (same rules as model.py) ─────────────────────────────────
export const cueTokens = (doc, cue) => {
  const byId = new Map(doc.tokens.map((t) => [t.id, t]));
  return cue.token_ids.map((id) => byId.get(id)).filter(Boolean);
};

export function regroup(doc, grouping, maxChars = 26) {
  const out = { ...doc, grouping, cues: [] };
  let current = [];
  const close = () => {
    if (current.length) {
      out.cues.push({ id: `c${out.cues.length}`, token_ids: current.map((t) => t.id), start: current[0].start, end: current[current.length - 1].end });
      current = [];
    }
  };
  doc.tokens.forEach((tok, i) => {
    current.push(tok);
    const nxt = doc.tokens[i + 1];
    const length = current.reduce((s, t) => s + t.text.length + 1, 0);
    if (grouping === "word") close();
    else if (grouping === "sentence") {
      const tooLong = nxt && length + nxt.text.length > maxChars;
      if (SENTENCE_END.test(tok.text) || (nxt && nxt.start - tok.end > 1.5) || tooLong) close(); // max_chars is a hard cap
    } else {
      const pause = nxt && nxt.start - tok.end >= PHRASE_PAUSE;
      const tooLong = nxt && length + nxt.text.length > maxChars;
      if (PHRASE_BREAK.test(tok.text) || pause || tooLong) close();
    }
  });
  close();
  return out;
}

function lcsPairs(a, b) {
  const dp = Array.from({ length: a.length + 1 }, () => Array(b.length + 1).fill(0));
  for (let i = a.length - 1; i >= 0; i -= 1)
    for (let j = b.length - 1; j >= 0; j -= 1)
      dp[i][j] = a[i] === b[j] ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1]);
  const pairs = [];
  let i = 0;
  let j = 0;
  while (i < a.length && j < b.length) {
    if (a[i] === b[j]) { pairs.push([i, j]); i += 1; j += 1; }
    else if (dp[i + 1][j] >= dp[i][j + 1]) i += 1;
    else j += 1;
  }
  return pairs;
}

/** Replace a cue's words; words that still match keep their spoken timing. */
export function editCueText(doc, cueId, newText) {
  const words = newText.split(/\s+/).filter(Boolean);
  if (!words.length) throw new Error("A caption cannot be empty.");
  const next = structuredClone(doc);
  const cue = next.cues.find((c) => c.id === cueId);
  const old = cueTokens(next, cue);
  const pairs = lcsPairs(old.map((t) => norm(t.text)), words.map(norm));
  const result = [];
  let oi = 0;
  let wj = 0;
  const flush = (oEnd, wEnd) => {
    const count = wEnd - wj;
    if (count > 0) {
      let spanStart = oi < old.length ? old[oi].start : (result.length ? result[result.length - 1].end : cue.start);
      let spanEnd = oEnd > oi ? old[oEnd - 1].end : (oi < old.length ? old[oi].start : cue.end);
      if (spanEnd - spanStart < 0.05 * count) {
        // No gap (real speech is back to back): share the neighbouring word's time
        // instead of spilling past the cue into the next one (same rule as Python).
        if (oEnd === oi && oi < old.length) {
          const nb = old[oi];
          const mid = round3((nb.start + nb.end) / 2);
          spanStart = nb.start;
          spanEnd = mid;
          old[oi] = { ...nb, start: mid };
        } else if (result.length) {
          const prev = result[result.length - 1];
          const mid = round3((prev.start + prev.end) / 2);
          spanStart = mid;
          spanEnd = prev.end;
          prev.end = mid;
        } else {
          spanEnd = spanStart + 0.05 * count;
        }
      }
      const step = (spanEnd - spanStart) / count;
      for (let k = 0; k < count; k += 1) {
        next.next_id = (next.next_id || next.tokens.length) + 1;
        result.push({ id: `t${next.next_id}`, text: words[wj + k], start: round3(spanStart + k * step), end: round3(spanStart + (k + 1) * step), src: "edited", emph: null });
      }
    }
    oi = oEnd;
    wj = wEnd;
  };
  for (const [i, j] of pairs) {
    flush(i, j);
    result.push({ ...old[i], text: words[j] });
    oi = i + 1;
    wj = j + 1;
  }
  flush(old.length, words.length);
  const oldIds = new Set(old.map((t) => t.id));
  const first = next.tokens.findIndex((t) => oldIds.has(t.id));
  next.tokens = next.tokens.filter((t) => !oldIds.has(t.id));
  next.tokens.splice(first < 0 ? next.tokens.length : first, 0, ...result);
  cue.token_ids = result.map((t) => t.id);
  cue.start = result[0].start;
  cue.end = result[result.length - 1].end;
  return next;
}

/** Move or stretch one cue inside its neighbours; its words keep their rhythm. */
export function setCueTiming(doc, cueId, start, end) {
  const next = structuredClone(doc);
  const idx = next.cues.findIndex((c) => c.id === cueId);
  const cue = next.cues[idx];
  const lo = idx > 0 ? next.cues[idx - 1].end : 0;
  const hi = idx + 1 < next.cues.length ? next.cues[idx + 1].start : next.duration;
  if (!(lo - 1e-6 <= start && start < end && end <= hi + 1e-6)) {
    throw new Error(`Keep this caption between ${lo.toFixed(2)}s and ${hi.toFixed(2)}s.`);
  }
  const scale = (end - start) / Math.max(cue.end - cue.start, 1e-6);
  const ids = new Set(cue.token_ids);
  next.tokens = next.tokens.map((t) => (ids.has(t.id)
    ? { ...t, start: round3(start + (t.start - cue.start) * scale), end: round3(start + (t.end - cue.start) * scale) }
    : t));
  Object.assign(cue, { start: round3(start), end: round3(end), manual: true });
  return next;
}

/** Flip one word's emphasis; the cue's other words keep what they show now. */
export function toggleEmphasis(doc, cue, tokenId) {
  const on = keywordIds(cueTokens(doc, cue));
  const ids = new Set(cue.token_ids);
  return {
    ...doc,
    tokens: doc.tokens.map((t) => (ids.has(t.id) ? { ...t, emph: t.id === tokenId ? !on.has(t.id) : on.has(t.id) } : t)),
  };
}
