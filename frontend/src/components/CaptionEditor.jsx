import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Loader2, Pause, Play, Redo2, RotateCcw, Undo2 } from "lucide-react";
import { api } from "../lib/api";
import {
  cueTokens,
  deepMerge,
  editCueText,
  effectiveStyle,
  keywordIds,
  layoutCue,
  regroup,
  setCueTiming,
  toggleEmphasis,
} from "../lib/captionLayout";
import { useHistory } from "../lib/useHistory";

const SAVE_DELAY_MS = 1500;
const RECOVERED = "Recovered unsaved caption changes from this browser.";
const draftKey = (clipId) => `reeliq.captions.${clipId}`;

function readDraft(clipId) {
  try {
    return JSON.parse(window.localStorage.getItem(draftKey(clipId)) || "null");
  } catch {
    return null;
  }
}
function writeDraft(clipId, value) {
  try {
    if (value) window.localStorage.setItem(draftKey(clipId), JSON.stringify(value));
    else window.localStorage.removeItem(draftKey(clipId));
  } catch {
    /* storage unavailable: autosave still protects the work */
  }
}

/** {a: {b: v}} from "a.b" */
const patchFor = (path, value) => path.split(".").reverse().reduce((acc, key) => ({ [key]: acc }), value);
const get = (obj, path) => path.split(".").reduce((o, k) => (o == null ? o : o[k]), obj);
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const hexA = (hex, alpha) => {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${alpha})`;
};

export default function CaptionEditor({ clip, clips = [], profile, onSaved, onRender }) {
  const [options, setOptions] = useState(null);
  const [server, setServer] = useState(null); // last server state
  const [loadError, setLoadError] = useState(null);
  const [status, setStatus] = useState("idle"); // idle | unsaved | saving | saved | conflict | error
  const [notice, setNotice] = useState(null);
  const [scope, setScope] = useState("clip");
  const [selectedClips, setSelectedClips] = useState([]);
  const [pending, setPending] = useState({});
  const [applyToCustomised, setApplyToCustomised] = useState(false);
  const [selectedCue, setSelectedCue] = useState(null);
  const [time, setTime] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [drag, setDrag] = useState(null);
  const history = useHistory(null);
  const videoRef = useRef(null);
  const backdropRef = useRef(null);
  const stageRef = useRef(null);
  const layoutRef = useRef(null); // last drawn caption layout (safe-zone clamped)
  const loadedRef = useRef(false);

  const width = profile?.width || 1080;
  const height = profile?.height || 1920;
  const aspect = width / height;
  const profileName = clip?.profile || "tiktok";
  // Preview the framing the export used ("auto" is decided at render time).
  const framing = clip?.quality?.layout || clip?.edits?.layout || "fill";

  const load = useCallback(async () => {
    setLoadError(null);
    try {
      const [opts, state] = await Promise.all([api.captionOptions(), api.getCaptions(clip.clip_id)]);
      setOptions(opts);
      setServer(state);
      const value = { doc: state.document, overrides: state.style_overrides || {} };
      const draft = readDraft(clip.clip_id);
      loadedRef.current = false;
      if (draft && draft.version === state.version && JSON.stringify(draft.value) !== JSON.stringify(value)) {
        history.reset(draft.value);
        setStatus("unsaved");
        setNotice(RECOVERED);
      } else {
        writeDraft(clip.clip_id, null);
        history.reset(value);
        setStatus("idle");
      }
    } catch (error) {
      setLoadError(error.message || "Could not load captions.");
    }
  }, [clip.clip_id]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    load();
  }, [load]);

  const value = history.value;
  const style = useMemo(() => {
    if (!options || !server || !value) return null;
    const project = scope === "project" ? deepMerge(server.project_style, pending) : server.project_style;
    const overrides = scope === "clip" ? value.overrides : deepMerge(value.overrides, scope === "selected" ? pending : {});
    return effectiveStyle(options.presets, project, overrides);
  }, [options, server, value, scope, pending]);

  // ── autosave + draft ──────────────────────────────────────────────────────
  const save = useCallback(async () => {
    if (!server || !value) return;
    if (status === "error") setNotice(null); // retrying: the old failure message no longer applies
    setStatus("saving");
    try {
      const state = await api.saveCaptions(clip.clip_id, {
        version: server.version,
        document: value.doc,
        style_overrides: value.overrides,
      });
      setServer(state);
      writeDraft(clip.clip_id, null);
      setStatus("saved");
      setNotice((n) => (n === RECOVERED ? null : n)); // confirmations from other actions stay readable
      onSaved?.(state);
    } catch (error) {
      setStatus(error.status === 409 ? "conflict" : "error");
      setNotice(error.status === 409
        ? "These captions were changed in another tab or window. Keep yours (replaces that version) or load theirs (discards this tab's unsaved change)."
        : error.message);
    }
  }, [clip.clip_id, server, value, onSaved, status]);

  // Conflict resolution chosen by the creator: save this tab's captions over the newer version.
  const keepMine = async () => {
    setStatus("saving");
    try {
      const latest = await api.getCaptions(clip.clip_id);
      const state = await api.saveCaptions(clip.clip_id, { version: latest.version, document: value.doc, style_overrides: value.overrides });
      setServer(state);
      writeDraft(clip.clip_id, null);
      setStatus("saved");
      setNotice(null);
      onSaved?.(state);
    } catch (error) {
      setStatus(error.status === 409 ? "conflict" : "error");
      setNotice(error.message);
    }
  };

  useEffect(() => {
    if (!value || !server) return undefined;
    if (!loadedRef.current) {
      loadedRef.current = true;
      if (status !== "unsaved") return undefined; // a recovered draft still needs saving
    }
    writeDraft(clip.clip_id, { version: server.version, value });
    if (status === "conflict") return undefined;
    setStatus("unsaved");
    const timer = window.setTimeout(save, SAVE_DELAY_MS);
    return () => window.clearTimeout(timer);
  }, [value]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    const onKey = (event) => {
      const mod = event.ctrlKey || event.metaKey;
      if (!mod || event.target.matches?.("input, textarea, select")) return;
      if (event.key.toLowerCase() === "z" && !event.shiftKey) { event.preventDefault(); history.undo(); }
      if ((event.key.toLowerCase() === "z" && event.shiftKey) || event.key.toLowerCase() === "y") { event.preventDefault(); history.redo(); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [history]);

  // ── playback limited to the clip ──────────────────────────────────────────
  const clipStart = Number(clip.start_time) || 0;
  const duration = value?.doc?.duration || Math.max(0.1, Number(clip.end_time) - clipStart);
  useEffect(() => {
    if (!playing) return undefined;
    let frame;
    const tick = () => {
      const video = videoRef.current;
      if (video) {
        const t = video.currentTime - clipStart;
        if (t >= duration) {
          video.pause();
          video.currentTime = clipStart;
          setPlaying(false);
          setTime(0);
          return;
        }
        setTime(Math.max(0, t));
      }
      frame = window.requestAnimationFrame(tick);
    };
    frame = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(frame);
  }, [playing, clipStart, duration]);

  const seek = (t) => {
    const next = clamp(t, 0, duration);
    setTime(next);
    if (videoRef.current) videoRef.current.currentTime = clipStart + next;
    if (backdropRef.current) backdropRef.current.currentTime = clipStart + next;
  };
  const togglePlay = () => {
    const video = videoRef.current;
    if (!video) return;
    const backdrop = backdropRef.current;
    if (playing) { video.pause(); backdrop?.pause(); setPlaying(false); }
    else {
      if (backdrop) backdrop.currentTime = video.currentTime;
      video.play().then(() => { setPlaying(true); backdrop?.play().catch(() => {}); }).catch(() => setPlaying(false));
    }
  };

  // ── edits ─────────────────────────────────────────────────────────────────
  const setStyle = (path, val) => {
    let patch = patchFor(path, val);
    if (path === "font.family") {
      // Keep a weight the new family ships, or preview and export would each synthesise one.
      const weights = (options.fonts[val] || []).map((f) => f.weight);
      const target = style.font.weight;
      const nearest = weights.reduce((a, w) => (Math.abs(w - target) < Math.abs(a - target) ? w : a), weights[0]);
      if (nearest !== undefined) patch = { font: { family: val, weight: nearest } };
    }
    if (scope === "clip") {
      history.set((current) => {
        let doc = current.doc;
        if (path === "grouping" || path === "preset") {
          const next = effectiveStyle(options.presets, server.project_style, deepMerge(current.overrides, patch));
          doc = regroup(doc, next.grouping, next.max_chars);
        }
        return { ...current, doc, overrides: deepMerge(current.overrides, patch) };
      });
    } else {
      setPending((p) => deepMerge(p, patch));
    }
  };

  const applyScope = async () => {
    try {
      const result = await api.patchCaptionStyle(clip.video_id, {
        scope,
        patch: pending,
        clip_ids: scope === "selected" ? Array.from(new Set([clip.clip_id, ...selectedClips])) : [clip.clip_id],
        apply_to_customised: applyToCustomised,
        project_version: server.project_version,
      });
      setPending({});
      const kept = result.clips_keeping_own_value || [];
      setNotice(scope === "project"
        ? `Project style updated.${kept.length ? ` ${kept.length} clip${kept.length === 1 ? " keeps" : "s keep"} its own value for these settings.` : ""}`
        : `Applied to ${result.updated_clips.length} clip${result.updated_clips.length === 1 ? "" : "s"}.`);
      await load();
    } catch (error) {
      setNotice(error.message);
    }
  };

  const resetClip = async () => {
    try {
      const state = await api.resetCaptionStyle(clip.clip_id);
      setServer(state);
      history.reset({ doc: value.doc, overrides: {} });
      setNotice("This clip now follows the project caption style.");
    } catch (error) {
      setNotice(error.message);
    }
  };

  // Validate now, not inside the history reducer: a throw there happens during
  // React's render, escapes this try/catch and blanks the page.
  const commitDoc = (edit) => {
    try {
      history.set({ ...value, doc: edit(value.doc) });
      return true;
    } catch (error) {
      setNotice(error.message);
      return false;
    }
  };
  const commitText = (cueId, text) => commitDoc((d) => editCueText(d, cueId, text));
  const commitTiming = (cueId, start, end) => commitDoc((d) => setCueTiming(d, cueId, start, end));

  // ── drag / resize on the preview ──────────────────────────────────────────
  const onPointerDown = (event, mode) => {
    event.preventDefault();
    event.stopPropagation();
    const rect = stageRef.current.getBoundingClientRect();
    event.currentTarget.setPointerCapture?.(event.pointerId);
    // Start from where the caption is drawn (clamped into the safe zone), not the stored value.
    setDrag({ mode, rect, x0: event.clientX, y0: event.clientY, box: { ...style.box, ...layoutRef.current?.box }, size: style.font.size });
  };
  const onPointerMove = (event) => {
    if (!drag) return;
    const dx = (event.clientX - drag.x0) / drag.rect.width;
    const dy = (event.clientY - drag.y0) / drag.rect.height;
    if (drag.mode === "move") setDrag({ ...drag, live: { box: { x: clamp(drag.box.x + dx, 0, 1), y: clamp(drag.box.y + dy, 0, 1) } } });
    if (drag.mode === "width") setDrag({ ...drag, live: { box: { width: clamp(drag.box.width + 2 * dx, 0.1, 1) } } });
    if (drag.mode === "size") setDrag({ ...drag, live: { font: { size: clamp(drag.size * (1 + dy * 4), 0.015, 0.15) } } });
  };
  const commitLive = (live) => {
    const round = (o) => JSON.parse(JSON.stringify(o, (k, v) => (typeof v === "number" ? Math.round(v * 1000) / 1000 : v)));
    if (scope === "clip") history.set((current) => ({ ...current, overrides: deepMerge(current.overrides, round(live)) }));
    else setPending((p) => deepMerge(p, round(live)));
  };
  const onPointerUp = () => {
    if (drag?.live) {
      const texts = layoutRef.current?.texts;
      let live = drag.live;
      if (live.box && texts) {
        // Save the position the caption is drawn at, so the next drag has no dead zone.
        const drawn = layoutCue(texts, deepMerge(style, live), aspect, options.safe_zones, profileName).box;
        live = { box: Object.fromEntries(Object.keys(live.box).map((k) => [k, drawn[k]])) };
      }
      commitLive(live);
    }
    setDrag(null);
  };
  const onCaptionKey = (event) => {
    const step = event.shiftKey ? 0.05 : 0.01;
    const box = { ...style.box, ...layoutRef.current?.box };
    const size = (d) => ({ font: { size: clamp(style.font.size + d, 0.015, 0.15) } });
    const moves = {
      ArrowUp: { box: { y: clamp(box.y - step, 0, 1) } },
      ArrowDown: { box: { y: clamp(box.y + step, 0, 1) } },
      ArrowLeft: { box: { x: clamp(box.x - step, 0, 1) } },
      ArrowRight: { box: { x: clamp(box.x + step, 0, 1) } },
      "+": size(step / 5), "=": size(step / 5), "-": size(-step / 5),
      "]": { box: { width: clamp(box.width + step, 0.1, 1) } },
      "[": { box: { width: clamp(box.width - step, 0.1, 1) } },
    };
    if (!moves[event.key]) return;
    event.preventDefault();
    commitLive(moves[event.key]);
  };

  if (loadError) {
    return (
      <div className="caption-editor caption-editor--error" role="alert">
        <p>{loadError}</p>
        <button type="button" className="button button--secondary button--sm" onClick={load}>Try again</button>
      </div>
    );
  }
  if (!options || !server || !value || !style) {
    return <div className="caption-editor caption-editor--loading"><Loader2 className="spin" size={20} /> Loading captions…</div>;
  }

  const shownStyle = drag?.live ? deepMerge(style, drag.live) : style;
  const doc = value.doc;
  const activeCue = doc.cues.find((c) => time >= c.start && time < c.end)
    || (!playing ? doc.cues.find((c) => c.id === selectedCue) : null);
  const zone = options.safe_zones[profileName] || options.safe_zones.master;
  const overridden = new Set(server.overridden || []);
  const presetNames = Object.keys(options.presets);
  const families = Object.keys(options.fonts);
  const weights = (options.fonts[shownStyle.font.family] || []).map((f) => f.weight);

  let overlay = null;
  if (activeCue) {
    const tokens = cueTokens(doc, activeCue);
    const lay = layoutCue(tokens.map((t) => t.text), shownStyle, aspect, options.safe_zones, profileName);
    layoutRef.current = { box: lay.box, texts: tokens.map((t) => t.text) };
    const keys = shownStyle.highlight.mode === "keywords" ? keywordIds(tokens) : new Set();
    const activeIdx = shownStyle.highlight.mode === "active_word"
      ? tokens.reduce((idx, t, i) => (time >= t.start ? i : idx), 0) : -1;
    const boxed = shownStyle.background.opacity > 0;
    const textStyle = {
      fontFamily: `"${shownStyle.font.family}"`,
      fontWeight: shownStyle.font.weight,
      fontSize: `${shownStyle.font.size * 100}cqh`,
      color: shownStyle.fill,
      WebkitTextStroke: boxed ? undefined : `${shownStyle.outline.width * 100 * 2}cqh ${shownStyle.outline.color}`,
      paintOrder: "stroke fill",
      textShadow: !boxed && shownStyle.shadow.opacity > 0
        ? `${shownStyle.shadow.offset * 100}cqh ${shownStyle.shadow.offset * 100}cqh 0 ${hexA(shownStyle.shadow.color, shownStyle.shadow.opacity)}`
        : "none",
      background: boxed ? hexA(shownStyle.background.color, shownStyle.background.opacity) : "transparent",
      // libass's box (BorderStyle 3) pads every side, so the preview does too.
      padding: boxed ? `${shownStyle.background.padding * 100}cqh` : 0,
    };
    const anchorX = { left: lay.box.x - lay.box.width / 2, center: lay.box.x, right: lay.box.x + lay.box.width / 2 }[shownStyle.align];
    const translate = { left: "0", center: "-50%", right: "-100%" }[shownStyle.align];
    const top = lay.lineY[0] - (shownStyle.font.size * shownStyle.font.line_height) / 2;
    const bottom = lay.lineY[lay.lineY.length - 1] + (shownStyle.font.size * shownStyle.font.line_height) / 2;
    overlay = (
      <>
        <div
          className={`cap-group ${selectedCue === activeCue.id ? "is-selected" : ""}`}
          style={{ left: `${(lay.box.x - lay.box.width / 2) * 100}%`, width: `${lay.box.width * 100}%`, top: `${top * 100}%`, height: `${(bottom - top) * 100}%` }}
          onPointerDown={(e) => { setSelectedCue(activeCue.id); onPointerDown(e, "move"); }}
          onKeyDown={onCaptionKey}
          role="button"
          tabIndex={0}
          aria-label="Caption: drag to move. Arrow keys move it, plus and minus change size, brackets change width"
        >
          <span className="cap-handle cap-handle--width" onPointerDown={(e) => onPointerDown(e, "width")} aria-hidden="true" title="Drag to change caption width" />
          <span className="cap-handle cap-handle--size" onPointerDown={(e) => onPointerDown(e, "size")} aria-hidden="true" title="Drag to change text size" />
        </div>
        {lay.lines.map((line, n) => (
          <div
            key={`${activeCue.id}-${n}-${shownStyle.animation}`}
            className={`cap-line cap-anim-${shownStyle.animation}`}
            style={{ top: `${lay.lineY[n] * 100}%`, left: `${anchorX * 100}%`, transform: `translate(${translate}, -50%)`, textAlign: shownStyle.align }}
          >
            <span style={textStyle}>
              {line.map((i, k) => (
                <span key={tokens[i].id} style={i === activeIdx || keys.has(tokens[i].id) ? { color: shownStyle.highlight.color } : undefined}>
                  {k ? " " : ""}{lay.texts[i]}
                </span>
              ))}
            </span>
          </div>
        ))}
      </>
    );
  }

  const field = (label, path, input) => (
    <label className={`cap-field ${overridden.has(path) ? "is-overridden" : ""}`} title={overridden.has(path) ? "This clip has its own value" : undefined}>
      <span>{label}</span>
      {input}
    </label>
  );
  const num = (path, min, max, step, scale = 1) => (
    <input type="range" min={min} max={max} step={step} value={get(shownStyle, path) * scale}
      onChange={(e) => setStyle(path, Number(e.target.value) / scale)} />
  );
  const color = (path) => <input type="color" value={get(shownStyle, path)} onChange={(e) => setStyle(path, e.target.value.toUpperCase())} />;
  const select = (path, choices) => (
    <select value={get(shownStyle, path)} onChange={(e) => setStyle(path, Number.isNaN(Number(e.target.value)) ? e.target.value : Number(e.target.value))}>
      {choices.map((c) => <option key={c} value={c}>{String(c).replace("_", " ")}</option>)}
    </select>
  );
  const statusText = { idle: "All changes saved", saved: "All changes saved", unsaved: "Unsaved changes…", saving: "Saving…", conflict: "Changed elsewhere", error: "Save failed" }[status];

  return (
    <section className="caption-editor" aria-label="Caption editor">
      <div className="cap-toolbar">
        <button type="button" className="button button--ghost button--sm" onClick={history.undo} disabled={!history.canUndo} aria-label="Undo"><Undo2 size={15} /></button>
        <button type="button" className="button button--ghost button--sm" onClick={history.redo} disabled={!history.canRedo} aria-label="Redo"><Redo2 size={15} /></button>
        <span className={`cap-status cap-status--${status}`} role="status">{statusText}</span>
        {status === "conflict" && (
          <>
            <button type="button" className="button button--secondary button--sm" onClick={keepMine}>Keep mine</button>
            <button type="button" className="button button--ghost button--sm" onClick={() => { writeDraft(clip.clip_id, null); load(); }}>Load theirs</button>
          </>
        )}
        {status === "error" && <button type="button" className="button button--secondary button--sm" onClick={save}>Retry save</button>}
        <button type="button" className="button button--primary button--sm" disabled={status !== "saved" && status !== "idle"} onClick={onRender}>
          Re-render with these captions
        </button>
      </div>
      {notice && <p className="cap-notice" role="note">{notice}</p>}
      {server.captions_enabled === false && (
        <p className="cap-notice" role="note">
          Captions are switched off for this clip, so the export has none. Turn on &ldquo;Burn captions into the MP4&rdquo; above to use them.
        </p>
      )}

      <div className="cap-layout">
        <div className="cap-preview">
          <div ref={stageRef} className="cap-stage" style={{ aspectRatio: `${width} / ${height}` }}
            onPointerMove={onPointerMove} onPointerUp={onPointerUp} onPointerCancel={onPointerUp}>
            {framing === "fit_blur" && (
              <video ref={backdropRef} className="cap-video cap-video--backdrop" aria-hidden="true" muted playsInline preload="metadata"
                src={`/api/v1/jobs/${encodeURIComponent(clip.video_id)}/source`}
                onLoadedMetadata={(e) => { e.currentTarget.currentTime = clipStart + time; }} />
            )}
            <video
              ref={videoRef}
              className={`cap-video ${aspect < 1 ? "is-portrait" : ""} ${framing === "fit_blur" ? "cap-video--fit" : ""}`}
              src={`/api/v1/jobs/${encodeURIComponent(clip.video_id)}/source`}
              playsInline
              preload="metadata"
              onLoadedMetadata={(e) => { e.currentTarget.currentTime = clipStart + time; }}
              onPause={() => setPlaying(false)}
            />
            {(drag || selectedCue) && (
              <div className="cap-safe-zone" aria-hidden="true"
                style={{ left: `${zone.left * 100}%`, top: `${zone.top * 100}%`, width: `${(zone.right - zone.left) * 100}%`, height: `${(zone.bottom - zone.top) * 100}%` }} />
            )}
            {overlay}
          </div>
          <div className="cap-transport">
            <button type="button" className="button button--ghost button--sm" onClick={togglePlay} aria-label={playing ? "Pause" : "Play"}>
              {playing ? <Pause size={15} /> : <Play size={15} />}
            </button>
            <input type="range" min={0} max={duration} step={0.01} value={time} onChange={(e) => seek(Number(e.target.value))} aria-label="Position in clip" />
            <span className="cap-time">{time.toFixed(2)}s / {duration.toFixed(2)}s</span>
          </div>
        </div>

        <div className="cap-panel">
          <fieldset className="cap-scope">
            <legend>Apply changes to</legend>
            {[["clip", "This clip"], ["selected", "Selected clips"], ["project", "Entire project"]].map(([key, label]) => (
              <label key={key}><input type="radio" name="cap-scope" checked={scope === key} onChange={() => { setScope(key); setPending({}); }} /> {label}</label>
            ))}
            {scope === "selected" && (
              <div className="cap-clip-picks">
                {clips.filter((c) => c.clip_id !== clip.clip_id).map((c) => (
                  <label key={c.clip_id}>
                    <input type="checkbox" checked={selectedClips.includes(c.clip_id)}
                      onChange={(e) => setSelectedClips((s) => (e.target.checked ? [...s, c.clip_id] : s.filter((x) => x !== c.clip_id)))} />
                    Clip #{c.rank}
                  </label>
                ))}
              </div>
            )}
            {scope === "project" && (
              <label><input type="checkbox" checked={applyToCustomised} onChange={(e) => setApplyToCustomised(e.target.checked)} /> Also replace these settings on clips that have their own</label>
            )}
            {scope !== "clip" && (
              <button type="button" className="button button--secondary button--sm" disabled={!Object.keys(pending).length} onClick={applyScope}>
                Apply {Object.keys(pending).length ? "changes" : ""} to {scope === "project" ? "the project" : `${selectedClips.length + 1} clip${selectedClips.length ? "s" : ""}`}
              </button>
            )}
            {scope === "clip" && Object.keys(value.overrides).length > 0 && (
              <button type="button" className="button button--ghost button--sm" onClick={resetClip}><RotateCcw size={14} /> Reset to project defaults</button>
            )}
          </fieldset>

          <div className="cap-fields">
            {field("Style", "preset", select("preset", presetNames))}
            {field("Show", "grouping", select("grouping", ["word", "phrase", "sentence"]))}
            {field("Font", "font.family", select("font.family", families))}
            {field("Weight", "font.weight", select("font.weight", weights))}
            {field("Size", "font.size", num("font.size", 1.5, 15, 0.1, 100))}
            {field("Line spacing", "font.line_height", num("font.line_height", 0.8, 2, 0.05))}
            {field("Text colour", "fill", color("fill"))}
            {field("Outline", "outline.width", num("outline.width", 0, 2, 0.05, 100))}
            {field("Outline colour", "outline.color", color("outline.color"))}
            {field("Shadow", "shadow.opacity", num("shadow.opacity", 0, 1, 0.05))}
            {field("Shadow colour", "shadow.color", color("shadow.color"))}
            {field("Background", "background.opacity", num("background.opacity", 0, 1, 0.05))}
            {field("Background colour", "background.color", color("background.color"))}
            {field("Highlight", "highlight.mode", select("highlight.mode", ["none", "active_word", "keywords"]))}
            {field("Highlight colour", "highlight.color", color("highlight.color"))}
            {field("Alignment", "align", select("align", ["left", "center", "right"]))}
            {field("Animation", "animation", select("animation", ["none", "fade", "pop"]))}
            {field("Capitals", "uppercase",
              <input type="checkbox" checked={Boolean(shownStyle.uppercase)} onChange={(e) => setStyle("uppercase", e.target.checked)} />)}
          </div>
        </div>
      </div>

      <ol className="cap-cues" aria-label="Captions">
        {doc.cues.map((cue) => {
          const tokens = cueTokens(doc, cue);
          const text = tokens.map((t) => t.text).join(" ");
          const keys = keywordIds(tokens);
          return (
            <li key={cue.id} className={`cap-cue ${activeCue?.id === cue.id ? "is-active" : ""} ${selectedCue === cue.id ? "is-selected" : ""}`}>
              <button type="button" className="cap-cue-time" onClick={() => { setSelectedCue(cue.id); seek(cue.start + 0.01); }}>
                {cue.start.toFixed(2)}s
              </button>
              <input key={`${cue.id}:${text}`} className="cap-cue-text" defaultValue={text} aria-label={`Caption text at ${cue.start.toFixed(2)} seconds`}
                onFocus={() => setSelectedCue(cue.id)}
                onBlur={(e) => { if (e.target.value.trim() !== text && !commitText(cue.id, e.target.value.trim())) e.target.value = text; }}
                onKeyDown={(e) => { if (e.key === "Enter") e.currentTarget.blur(); }} />
              <input key={`${cue.id}:s:${cue.start}`} type="number" step="0.05" defaultValue={cue.start} aria-label="Caption start (s)"
                onBlur={(e) => { const v = Number(e.target.value); if (v !== cue.start && !commitTiming(cue.id, v, cue.end)) e.target.value = cue.start; }} />
              <input key={`${cue.id}:e:${cue.end}`} type="number" step="0.05" defaultValue={cue.end} aria-label="Caption end (s)"
                onBlur={(e) => { const v = Number(e.target.value); if (v !== cue.end && !commitTiming(cue.id, cue.start, v)) e.target.value = cue.end; }} />
              {shownStyle.highlight.mode === "keywords" && (
                <span className="cap-words">
                  {tokens.map((t) => (
                    <button type="button" key={t.id} className={`cap-word ${keys.has(t.id) ? "is-on" : ""}`}
                      onClick={() => history.set((current) => ({ ...current, doc: toggleEmphasis(current.doc, cue, t.id) }))}
                      aria-pressed={keys.has(t.id)}>{t.text}</button>
                  ))}
                </span>
              )}
            </li>
          );
        })}
      </ol>
    </section>
  );
}
