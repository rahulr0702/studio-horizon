import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link, useParams, useSearchParams } from "react-router-dom";
import { ArrowLeft, Download, RefreshCw } from "lucide-react";
import CaptionEditor from "../components/CaptionEditor";
import StatusBadge from "../components/StatusBadge";
import { api } from "../lib/api";
import { useCapabilities, useClips, useDocumentTitle, useJob } from "../lib/hooks";
import { useToast } from "../components/Toast";

const fmt = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const TABS = [["why", "Why this clip"], ["quality", "Quality"], ["framing", "Framing"], ["transcript", "Transcript"], ["export", "Export"]];

/** Verdict from the export quality report: what a creator needs to know at a glance. */
function verdict(clip) {
  const q = clip.quality;
  // Render state has its own badge; this chip is only about the quality report.
  if (!q) return { tone: "muted", label: "No quality report yet" };
  if (!q.passed) return { tone: "danger", label: "Failed checks" };
  const warnings = (q.checks || []).filter((c) => !c.ok).length;
  return warnings ? { tone: "warning", label: `${warnings} warning${warnings > 1 ? "s" : ""}` } : { tone: "success", label: "Passed checks" };
}

export default function Workspace() {
  const { videoId } = useParams();
  const [params, setParams] = useSearchParams();
  const { capabilities } = useCapabilities();
  const { job } = useJob(videoId, { interval: 5000 });
  const { data, setData } = useClips(videoId, { interval: 4000 });
  const { toast } = useToast();
  const [tab, setTab] = useState("why");
  const [transcript, setTranscript] = useState(null);
  useDocumentTitle(job ? `${job.title || "Project"} · Workspace` : "Workspace");

  const clips = useMemo(() => [...(data?.clips || [])].sort((a, b) => a.rank - b.rank), [data]);
  const selectedId = params.get("clip") || clips[0]?.clip_id;
  const clip = clips.find((c) => c.clip_id === selectedId) || clips[0];
  const profile = (capabilities?.profiles || []).find((p) => p.name === (clip?.profile || "tiktok"));

  const select = useCallback((id) => setParams((p) => { const n = new URLSearchParams(p); n.set("clip", id); return n; }, { replace: true }), [setParams]);
  const patchClip = (id, patch) => setData((d) => d && { ...d, clips: d.clips.map((c) => (c.clip_id === id ? { ...c, ...patch } : c)) });

  // ↑ / ↓ move through the gallery (not while typing). One listener reading the
  // latest clips through a ref, so a key pressed right after loading is not lost.
  const nav = useRef({});
  nav.current = { clips, clip, select };
  useEffect(() => {
    const onKey = (e) => {
      const { clips: list, clip: current, select: go } = nav.current;
      if (e.target.matches?.("input, textarea, select, [contenteditable]") || !current) return;
      const i = list.findIndex((c) => c.clip_id === current.clip_id);
      if (e.key === "ArrowDown" && i < list.length - 1) { e.preventDefault(); go(list[i + 1].clip_id); }
      if (e.key === "ArrowUp" && i > 0) { e.preventDefault(); go(list[i - 1].clip_id); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  useEffect(() => {
    if (tab !== "transcript" || transcript) return;
    api.getTranscript(videoId).then(setTranscript).catch(() => setTranscript({ segments: [] }));
  }, [tab, transcript, videoId]);

  const render = async (target) => {
    try {
      await api.renderClip(target.clip_id);
      patchClip(target.clip_id, { render_status: "rendering" });
      toast("Re-render started.", "info");
    } catch (err) {
      toast(err.message, "error");
    }
  };
  const setLayout = async (layout) => {
    try {
      await api.updateClip(clip.clip_id, { layout });
      patchClip(clip.clip_id, { edits: { ...clip.edits, layout }, render_status: "stale" });
      toast("Framing saved. Re-render to apply it.", "info");
    } catch (err) {
      toast(err.message, "error");
    }
  };

  if (!clips.length) {
    return <div className="shell page ws-empty">{data ? "This project has no clips yet." : "Loading workspace…"}</div>;
  }
  const framing = clip.quality?.framing;
  const inClip = (s) => s.end > clip.start_time && s.start < clip.end_time;

  return (
    <div className="ws">
      <header className="ws-bar">
        <Link to={`/app/projects/${videoId}`} className="button button--ghost button--sm"><ArrowLeft size={15} /> Project</Link>
        <h1 className="ws-title">{job?.title || "Project"}</h1>
        {job?.download_url && <a className="button button--secondary button--sm" href={job.download_url}><Download size={15} /> All clips (ZIP)</a>}
      </header>

      <nav className="ws-gallery" aria-label="Clips">
        <ol>
          {clips.map((c) => {
            const v = verdict(c);
            return (
              <li key={c.clip_id}>
                <button type="button" className={`ws-clip ${c.clip_id === clip.clip_id ? "is-selected" : ""}`}
                  aria-current={c.clip_id === clip.clip_id ? "true" : undefined} onClick={() => select(c.clip_id)}>
                  <span className="ws-clip-top"><strong>#{c.rank}</strong> {fmt(c.start_time)}–{fmt(c.end_time)} · {Math.round(c.end_time - c.start_time)}s</span>
                  <span className={`ws-chip ws-chip--${v.tone}`}>{v.label}</span>
                  <StatusBadge status={c.render_status} />
                  <span className="ws-clip-reason">{c.reasons?.[0]}</span>
                </button>
              </li>
            );
          })}
        </ol>
        <p className="ws-hint">↑ / ↓ to move between clips</p>
      </nav>

      <main className="ws-stage">
        <CaptionEditor
          key={`${clip.clip_id}:${clip.caption_style === "none" ? "off" : "on"}`}
          clip={clip}
          clips={clips}
          profile={profile}
          onSaved={() => patchClip(clip.clip_id, { render_status: "stale" })}
          onRender={() => render(clip)}
        />
      </main>

      <aside className="ws-inspector" aria-label="Clip details">
        <div role="tablist" className="ws-tabs">
          {TABS.map(([key, label]) => (
            <button key={key} type="button" role="tab" aria-selected={tab === key} className={tab === key ? "is-active" : ""} onClick={() => setTab(key)}>{label}</button>
          ))}
        </div>
        <section role="tabpanel" className="ws-panel">
          {tab === "why" && (
            <>
              <p className="ws-muted">What the detector measured for this clip. These are evidence, not a prediction of views.</p>
              <ul className="ws-list">{(clip.reasons || []).map((r) => <li key={r}>{r}</li>)}</ul>
              <p className="ws-excerpt">{clip.transcript_excerpt}</p>
            </>
          )}
          {tab === "quality" && (
            clip.quality ? (
              <ul className="ws-list">
                {clip.quality.checks.map((c) => (
                  <li key={c.name} className={c.ok ? "is-ok" : c.severity === "error" ? "is-fail" : "is-warn"}>
                    <strong>{c.ok ? "✓" : c.severity === "error" ? "✗" : "!"} {c.name}</strong> — {c.detail}
                  </li>
                ))}
              </ul>
            ) : <p className="ws-muted">No quality report yet: render this clip to check it.</p>
          )}
          {tab === "framing" && (
            <>
              <label className="field">
                <span className="field-label">Vertical framing</span>
                <select className="select-input" value={clip.edits?.layout || "auto"} onChange={(e) => setLayout(e.target.value)}>
                  <option value="auto">Automatic (faces and content)</option>
                  <option value="fill">Crop to fill</option>
                  <option value="fit_blur">Fit with blurred background</option>
                </select>
              </label>
              <p className="ws-muted">
                Last export: {clip.quality?.layout === "fit_blur" ? "fit with blurred background" : clip.quality?.layout ? "crop to fill" : "not rendered yet"}
                {framing ? ` — ${framing.mode === "face" ? "cropped on the face" : framing.mode === "centre" ? "centre crop holds the face" : framing.mode === "fit_blur" ? "fit chosen" : "no face decision"}: ${framing.reason}.` : "."}
              </p>
            </>
          )}
          {tab === "transcript" && (
            !transcript ? <p className="ws-muted">Loading transcript…</p> : (
              <ol className="ws-transcript">
                {transcript.segments.map((s) => {
                  const owner = clips.find((c) => s.end > c.start_time && s.start < c.end_time);
                  return (
                    <li key={`${s.start}`} className={inClip(s) ? "is-in" : ""}>
                      <button type="button" disabled={!owner} onClick={() => owner && select(owner.clip_id)}
                        title={owner ? `In clip #${owner.rank}` : "Not in any clip"}>
                        <span className="ws-time">{fmt(s.start)}</span> {s.text}
                      </button>
                    </li>
                  );
                })}
              </ol>
            )
          )}
          {tab === "export" && (
            <div className="ws-export">
              <button type="button" className="button button--primary button--sm" onClick={() => render(clip)} disabled={clip.render_status === "rendering"}>
                <RefreshCw size={15} /> Re-render this clip
              </button>
              {clip.download_url && clip.render_status === "ready" && (
                <a className="button button--secondary button--sm" href={clip.download_url}><Download size={15} /> Download MP4</a>
              )}
              <p className="ws-muted">{profile ? `${profile.label} · ${profile.width}×${profile.height}` : ""} · status: {clip.render_status}</p>
            </div>
          )}
        </section>
      </aside>
    </div>
  );
}
