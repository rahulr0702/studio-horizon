import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  ArrowUpRight,
  Captions,
  Check,
  CircleAlert,
  Cpu,
  Database,
  HardDrive,
  Loader2,
  MonitorPlay,
  ShieldCheck,
  Sparkles,
  Upload,
  Wand2,
} from "lucide-react";
import { api, formatBytes } from "../lib/api";
import { useCapabilities, useDocumentTitle } from "../lib/hooks";

function RuntimeRow({ icon: Icon, label, value, detail, ok }) {
  return (
    <div className="runtime-row">
      <span className="runtime-icon">
        <Icon size={18} />
      </span>
      <div className="runtime-copy">
        <span>{label}</span>
        <strong>{value}</strong>
        {detail ? <small>{detail}</small> : null}
      </div>
      {ok !== undefined ? (
        <span className={`runtime-state ${ok ? "is-ok" : "is-warn"}`}>
          {ok ? <Check size={13} /> : <CircleAlert size={13} />}
          {ok ? "Ready" : "Unavailable"}
        </span>
      ) : null}
    </div>
  );
}

export default function Settings() {
  useDocumentTitle("Runtime & limits");
  const { capabilities, loading, error } = useCapabilities();
  const [health, setHealth] = useState(null);

  useEffect(() => {
    let cancelled = false;
    api
      .capabilities()
      .catch(() => null)
      .then(() => fetch("/api/v1/health"))
      .then((response) => (response?.ok ? response.json() : null))
      .then((data) => {
        if (!cancelled) setHealth(data);
      })
      .catch(() => {
        if (!cancelled) setHealth(null);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  if (loading) {
    return (
      <div className="shell page">
        <div className="project-loading">
          <Loader2 size={24} className="spin" />
          <span>Reading runtime capabilities…</span>
        </div>
      </div>
    );
  }

  if (error || !capabilities) {
    return (
      <div className="shell page">
        <div className="empty-panel">
          <CircleAlert size={28} />
          <h2>Runtime unavailable</h2>
          <p>{error?.message || "The capabilities endpoint did not respond."}</p>
          <button type="button" className="button button--secondary" onClick={() => window.location.reload()}>
            Reload
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="shell page">
      <div className="page-heading">
        <div>
          <span className="eyebrow">Runtime</span>
          <h1>What this build can do.</h1>
          <p className="page-subtitle">
            These values come from the live capabilities endpoint. There are no
            editable settings here because this prototype does not pretend to
            expose controls it does not implement.
          </p>
        </div>
        <a href="/api/docs" className="button button--ghost button--sm" target="_blank" rel="noreferrer">
          API reference <ArrowUpRight size={14} />
        </a>
      </div>

      <div className="settings-grid">
        <section className="settings-panel">
          <div className="settings-panel-heading">
            <h2>Engine</h2>
            <span className={`health-pill ${health?.status === "healthy" ? "is-ok" : ""}`}>
              {health?.status || "checking"}
            </span>
          </div>
          <div className="runtime-list">
            <RuntimeRow
              icon={Cpu}
              label="Task mode"
              value={capabilities.task_mode === "local" ? "Local in-process worker" : "Celery workers"}
              detail={
                capabilities.task_mode === "local"
                  ? "No Redis or PostgreSQL required. Jobs resume after a restart when their source is still available."
                  : "Stages are dispatched to the configured Redis queue."
              }
              ok
            />
            <RuntimeRow
              icon={MonitorPlay}
              label="FFmpeg"
              value={capabilities.ffmpeg_available ? "Available" : "Not found"}
              detail="Used for normalizing, caption burn-in, crop, and H.264/AAC rendering."
              ok={capabilities.ffmpeg_available}
            />
            <RuntimeRow
              icon={Wand2}
              label="Transcription"
              value={capabilities.transcription_engine}
              detail="Speech-to-text runs locally. The first run may download the configured model."
              ok
            />
            <RuntimeRow
              icon={Upload}
              label="YouTube ingest"
              value={capabilities.youtube_available ? "yt-dlp available" : "Not installed"}
              detail="When available, the server downloads public videos. When not, upload a file."
              ok={capabilities.youtube_available}
            />
            <RuntimeRow
              icon={Sparkles}
              label="Focus instructions"
              value={capabilities.llm_configured ? "Configured language model" : "Keyword matching"}
              detail={
                capabilities.llm_configured
                  ? "An external model endpoint is configured for semantic direction."
                  : "Direction text is matched against the transcript. This is deterministic, not semantic understanding."
              }
              ok
            />
          </div>
        </section>

        <section className="settings-panel">
          <div className="settings-panel-heading">
            <h2>Limits</h2>
            <span className="panel-count">Read-only</span>
          </div>
          <dl className="settings-list">
            <div>
              <dt>Max upload</dt>
              <dd>{formatBytes(capabilities.max_upload_size_mb * 1024 * 1024)}</dd>
            </div>
            <div>
              <dt>Allowed upload types</dt>
              <dd>{capabilities.allowed_extensions.join(", ")}</dd>
            </div>
            <div>
              <dt>Default clip count</dt>
              <dd>{capabilities.default_clip_count}</dd>
            </div>
            <div>
              <dt>Maximum clip count</dt>
              <dd>{capabilities.max_clip_count}</dd>
            </div>
            <div>
              <dt>Clip duration</dt>
              <dd>
                {capabilities.min_clip_seconds}–{capabilities.max_clip_seconds} seconds
              </dd>
            </div>
            <div>
              <dt>Version</dt>
              <dd>{capabilities.version}</dd>
            </div>
          </dl>
        </section>

        <section className="settings-panel settings-panel--wide">
          <div className="settings-panel-heading">
            <h2>Export profiles</h2>
            <span className="panel-count">{capabilities.profiles.length}</span>
          </div>
          <div className="profile-table">
            <div className="profile-table-head">
              <span>Profile</span>
              <span>Dimensions</span>
              <span>Frame rate</span>
              <span>Description</span>
            </div>
            {capabilities.profiles.map((profile) => (
              <div className="profile-table-row" key={profile.name}>
                <span className="profile-name">{profile.label}</span>
                <span>
                  {profile.width}×{profile.height}
                </span>
                <span>{profile.fps} fps</span>
                <span>{profile.description}</span>
              </div>
            ))}
          </div>
        </section>

        <section className="settings-panel">
          <div className="settings-panel-heading">
            <h2>Caption styles</h2>
            <span className="panel-count">{capabilities.caption_styles.length}</span>
          </div>
          <div className="caption-style-list">
            {capabilities.caption_styles.map((style) => (
              <div key={style.name}>
                <span className="caption-style-icon">
                  <Captions size={15} />
                </span>
                <div>
                  <strong>{style.label}</strong>
                  <p>{style.description}</p>
                </div>
              </div>
            ))}
          </div>
        </section>

        <section className="settings-panel settings-panel--notes">
          <div className="settings-panel-heading">
            <h2>Runtime notes</h2>
            <span className="panel-count">Honest limits</span>
          </div>
          <ul className="notes-list">
            {capabilities.notes.map((note) => (
              <li key={note}>
                <ShieldCheck size={15} />
                <span>{note}</span>
              </li>
            ))}
          </ul>
          <div className="settings-links">
            <Link to="/legal/privacy" className="text-link text-link--small">
              <Database size={13} /> Data handling
            </Link>
            <Link to="/legal/terms" className="text-link text-link--small">
              <HardDrive size={13} /> Terms and limitations
            </Link>
          </div>
        </section>
      </div>
    </div>
  );
}
