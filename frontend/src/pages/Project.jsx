import { useEffect, useMemo, useRef, useState } from "react";
import { Link, useParams, useSearchParams } from "react-router-dom";
import {
  ArrowLeft,
  ArrowRight,
  Check,
  CircleAlert,
  Clock3,
  Copy,
  Download,
  ExternalLink,
  Film,
  Loader2,
  Pause,
  Play,
  RefreshCw,
  RotateCcw,
  Search,
  Sparkles,
  TriangleAlert,
  X,
} from "lucide-react";
import {
  describeError,
  queueSummary,
  api,
  displaySource,
  formatClipRange,
  formatDuration,
  isActiveStatus,
  relativeTime,
  statusMeta,
} from "../lib/api";
import { useClips, useDocumentTitle, useJob } from "../lib/hooks";
import ProgressBar from "../components/ProgressBar";
import StatusBadge from "../components/StatusBadge";
import { useToast } from "../components/Toast";

const TABS = [
  { key: "clips", label: "Clips" },
  { key: "transcript", label: "Transcript" },
  { key: "source", label: "Source" },
];

const FAILURE_LABELS = {
  access_denied: "Source access denied",
  authentication_required: "Sign-in or bot check required",
  age_restricted: "Age-restricted source",
  private_video: "Private source",
  region_restricted: "Region-restricted source",
  rate_limited: "Rate-limited by source",
  video_unavailable: "Source unavailable",
  js_challenge_unavailable: "YouTube runtime incomplete",
  format_unavailable: "Requested format unavailable",
  network_error: "Temporary network failure",
  network_timeout: "Temporary network timeout",
  incomplete_download: "Incomplete download rejected",
  insufficient_disk_space: "Insufficient disk space",
  invalid_url: "Invalid source URL",
  media_integrity_failed: "Unreadable media",
  metadata_extraction_failed: "Metadata extraction failed",
  normalization_failed: "Media preparation failed",
  ytdlp_missing: "YouTube downloader missing",
  download_failed: "Download failed",
};

function failureLabel(code) {
  if (!code) return null;
  return (
    FAILURE_LABELS[code] ||
    code.replaceAll("_", " ").replace(/^\w/, (letter) => letter.toUpperCase())
  );
}

function inferFailureCode(message) {
  const text = String(message || "").toLowerCase();
  if (!text) return null;
  if (text.includes("http error 403") || text.includes("forbidden")) {
    return "access_denied";
  }
  if (text.includes("http error 429") || text.includes("too many requests")) {
    return "rate_limited";
  }
  if (
    text.includes("javascript runtime") ||
    text.includes("yt-dlp-ejs") ||
    text.includes("challenge solver")
  ) {
    return "js_challenge_unavailable";
  }
  if (text.includes("video unavailable") || text.includes("has been removed")) {
    return "video_unavailable";
  }
  if (text.includes("private video")) return "private_video";
  if (text.includes("age-restricted")) return "age_restricted";
  if (text.includes("not available in your country")) {
    return "region_restricted";
  }
  if (text.includes("timed out") || text.includes("timeout")) {
    return "network_timeout";
  }
  if (text.includes("connection reset") || text.includes("network error")) {
    return "network_error";
  }
  return null;
}

function formatFailureMessage(message) {
  let text = String(message || "").trim();
  const prefixes = [
    "Ingest media failed:",
    "Ingest media:",
    "Acquisition failed:",
  ];
  let stripped = true;
  while (stripped) {
    stripped = false;
    for (const prefix of prefixes) {
      if (text.startsWith(prefix)) {
        text = text.slice(prefix.length).trim();
        stripped = true;
      }
    }
  }
  return text;
}

function StageTimeline({ job }) {
  const stages = job.stages || [];
  return (
    <ol className="stage-timeline">
      {stages.map((stage, index) => {
        const status = stage.status || "pending";
        const isRunning = status === "running";
        const isDone = status === "completed";
        const isFailed = status === "failed";
        return (
          <li
            key={stage.key}
            className={`stage-item stage-item--${status}`}
            aria-current={isRunning ? "step" : undefined}
          >
            <div className="stage-marker" aria-hidden="true">
              {isDone ? (
                <Check size={14} />
              ) : isFailed ? (
                <X size={14} />
              ) : isRunning ? (
                <Loader2 size={14} className="spin" />
              ) : (
                <span>{index + 1}</span>
              )}
            </div>
            <div className="stage-copy">
              <div className="stage-heading">
                <strong>{stage.label}</strong>
                <span className="stage-state">
                  {isRunning
                    ? "In progress"
                    : isDone
                      ? "Done"
                      : isFailed
                        ? "Failed"
                        : status === "cancelled"
                          ? "Cancelled"
                          : "Waiting"}
                </span>
              </div>
              {stage.detail ? <p>{stage.detail}</p> : null}
              {stage.error ? <p className="stage-error">{stage.error}</p> : null}
              {isRunning ? <ProgressBar value={stage.progress || 0} size="sm" /> : null}
            </div>
          </li>
        );
      })}
    </ol>
  );
}

function ClipPreview({ clip }) {
  const videoRef = useRef(null);
  const [playing, setPlaying] = useState(false);
  const version = clip.rendered_at || clip.updated_at;
  const src = clip.media_url
    ? `${clip.media_url}${clip.media_url.includes("?") ? "&" : "?"}v=${encodeURIComponent(version || "1")}`
    : null;

  const play = () => {
    const video = videoRef.current;
    if (!video) return;
    video.play().then(() => setPlaying(true)).catch(() => setPlaying(false));
  };
  const pause = () => {
    const video = videoRef.current;
    if (!video) return;
    video.pause();
    video.currentTime = 0;
    setPlaying(false);
  };

  return (
    <div
      className="clip-thumb"
      onMouseEnter={src ? play : undefined}
      onMouseLeave={src ? pause : undefined}
    >
      {src ? (
        <video
          ref={videoRef}
          src={src}
          muted
          playsInline
          loop
          preload="metadata"
          onLoadedMetadata={(event) => {
            // Seek a fraction into the clip so the card shows a real frame
            // instead of a black rectangle before the user hovers.
            if (event.currentTarget.duration > 0.2) {
              event.currentTarget.currentTime = 0.1;
            }
          }}
          aria-label={`Preview of clip ${clip.rank}`}
        />
      ) : (
        <div className="clip-thumb-placeholder">
          <Film size={26} />
          <span>
            {clip.render_status === "failed"
              ? "Render failed"
              : clip.render_status === "rendering"
                ? "Rendering…"
                : "Needs re-render"}
          </span>
        </div>
      )}
      {src ? (
        <span className={`clip-play ${playing ? "is-playing" : ""}`} aria-hidden="true">
          {playing ? <Pause size={18} /> : <Play size={18} />}
        </span>
      ) : null}
      <span className="clip-rank">#{clip.rank}</span>
      <span className="clip-score">{Number(clip.engagement_score || 0).toFixed(2)}</span>
    </div>
  );
}

function ClipCard({ clip }) {
  return (
    <Link to={`/app/projects/${clip.video_id}/clips/${clip.clip_id}`} className="clip-card">
      <ClipPreview clip={clip} />
      <div className="clip-card-body">
        <div className="clip-card-heading">
          <span className="clip-duration">{formatDuration(clip.duration_seconds)}</span>
          <StatusBadge status={clip.render_status} />
        </div>
        <h3>{clip.caption_text || clip.transcript_excerpt || `Clip ${clip.rank}`}</h3>
        <div className="clip-card-meta">
          <span>{formatClipRange(clip.start_time, clip.end_time)}</span>
          <span className="clip-edit-hint">
            {clip.has_edits ? "Edited" : "Edit clip"} <ArrowRight size={13} />
          </span>
        </div>
      </div>
    </Link>
  );
}

function AttemptHistory({ attempts }) {
  if (!attempts?.length) return null;
  const ordered = [...attempts].reverse();
  return (
    <details className="attempt-history">
      <summary>
        Previous attempts ({attempts.length})
      </summary>
      <ol>
        {ordered.map((attempt) => (
          <li key={attempt.attempt}>
            <div className="attempt-history-head">
              <strong>Attempt {attempt.attempt}</strong>
              <span>
                {attempt.ended_status || "stopped"}
                {attempt.stage_label ? ` during ${attempt.stage_label}` : ""}
                {attempt.superseded_by === "server_restart" ? " (server restarted)" : ""}
              </span>
              {attempt.ended_at ? <time dateTime={attempt.ended_at}>{relativeTime(attempt.ended_at)}</time> : null}
            </div>
            {attempt.message || attempt.stage_error ? (
              <p>{formatFailureMessage(attempt.message) || attempt.stage_error}</p>
            ) : null}
            {attempt.stage_error && attempt.message && !attempt.message.includes(attempt.stage_error) ? (
              <p className="attempt-history-detail">{attempt.stage_error}</p>
            ) : null}
          </li>
        ))}
      </ol>
    </details>
  );
}

function ProcessingView({ job, onCancel, cancelling }) {
  const activeStage = job.stages?.find((stage) => stage.status === "running");
  const waiting = queueSummary(job.queue);
  return (
    <div className="processing-layout">
      <div className="processing-main">
        <div className="processing-hero">
          <div className="processing-orbit" aria-hidden="true">
            <span className="processing-orbit-ring" />
            <span className="processing-orbit-core">
              {waiting && job.queue.position ? `#${job.queue.position}` : `${Math.round(job.progress || 0)}%`}
            </span>
          </div>
          <div className="processing-copy">
            <span className="eyebrow">{waiting ? "Waiting in queue" : "Pipeline running"}</span>
            <h2>{waiting ? waiting.title : activeStage?.label || "Starting the pipeline"}</h2>
            <p>
              {waiting
                ? waiting.detail
                : activeStage?.detail ||
                  "The project is persisted. This page will keep polling the real stage state until processing finishes."}
            </p>
            <div className="processing-meta">
              <span>
                <Clock3 size={14} /> {relativeTime(job.updated_at)}
              </span>
              <span>
                <Film size={14} /> {job.clip_count || 0} candidates so far
              </span>
            </div>
            <div className="processing-actions">
              <button
                type="button"
                className="button button--ghost button--sm button--danger-text"
                onClick={onCancel}
                disabled={cancelling}
              >
                {cancelling ? <Loader2 size={14} className="spin" /> : <X size={14} />}
                Cancel project
              </button>
              <span className="processing-hint">
                You can leave this page. Progress is saved.
              </span>
            </div>
          </div>
        </div>
        <div className="stage-panel">
          <div className="stage-panel-heading">
            <h3>Pipeline stages</h3>
            <span>{Math.round(job.progress || 0)}% complete</span>
          </div>
          <ProgressBar value={job.progress} label="Project progress" />
          <StageTimeline job={job} />
        </div>
      </div>
      <aside className="processing-side">
        <div className="side-panel-card">
          <span className="side-panel-title">Project</span>
          <dl className="detail-list">
            <div>
              <dt>Source</dt>
              <dd>{displaySource(job)}</dd>
            </div>
            <div>
              <dt>Requested clips</dt>
              <dd>{job.config?.clip_count ?? "—"}</dd>
            </div>
            <div>
              <dt>Format</dt>
              <dd>{job.config?.profile || "—"}</dd>
            </div>
            <div>
              <dt>Captions</dt>
              <dd>{job.config?.caption_style || "—"}</dd>
            </div>
            <div>
              <dt>Started</dt>
              <dd>{relativeTime(job.created_at)}</dd>
            </div>
          </dl>
        </div>
        {job.config?.direction ? (
          <div className="side-panel-card side-panel-card--quiet">
            <span className="side-panel-title">Focus instruction</span>
            <p className="quote">“{job.config.direction}”</p>
            <p className="side-panel-note">Applied during clip scoring.</p>
          </div>
        ) : null}
        <div className="side-panel-card side-panel-card--quiet">
          <span className="side-panel-title">What runs</span>
          <p>
            Ingest → normalize → transcribe → score content → detect clips →
            render MP4s → package downloads. Each stage writes its result before
            the next begins.
          </p>
        </div>
      </aside>
    </div>
  );
}

function ResultsView({ job, clipsData, clipsLoading, onRetry, onCancel, cancelling }) {
  const [clipFilter, setClipFilter] = useState("all");
  const [sort, setSort] = useState("score");
  const clips = clipsData?.clips || [];

  const filtered = useMemo(() => {
    let next = [...clips];
    if (clipFilter === "ready") next = next.filter((clip) => clip.render_status === "ready");
    if (clipFilter === "attention") {
      next = next.filter((clip) => ["stale", "failed", "pending"].includes(clip.render_status));
    }
    if (sort === "rank") next.sort((a, b) => a.rank - b.rank);
    else if (sort === "duration") next.sort((a, b) => b.duration_seconds - a.duration_seconds);
    else next.sort((a, b) => b.engagement_score - a.engagement_score);
    return next;
  }, [clips, clipFilter, sort]);

  return (
    <>
      <div className="result-summary">
        <div className="result-summary-copy">
          <span className="eyebrow">
            <Sparkles size={13} /> Project ready
          </span>
          <h2>
            {job.clip_count || 0}{" "}
            {(job.clip_count || 0) === 1 ? "moment" : "moments"} found.{" "}
            {job.rendered_count || 0} rendered.
          </h2>
          <p>
            Review the candidates, edit what needs work, then download the set.
            The ZIP includes every clip whose render is currently ready.
          </p>
          {job.config?.clip_count_note ? (
            <p className="result-note">{job.config.clip_count_note}</p>
          ) : null}
        </div>
        <div className="result-actions">
          {job.download_url ? (
            <a href={job.download_url} className="button button--primary">
              <Download size={16} /> Download ZIP
            </a>
          ) : (
            <button type="button" className="button button--primary" disabled>
              <Download size={16} /> No ready clips
            </button>
          )}
          <Link to="/app/new" className="button button--ghost">
            New project
          </Link>
        </div>
      </div>

      <div className="result-stats">
        <div>
          <span>Source length</span>
          <strong>{formatDuration(job.duration_seconds)}</strong>
        </div>
        <div>
          <span>Clips detected</span>
          <strong>{clipsData?.total ?? job.clip_count ?? 0}</strong>
        </div>
        <div>
          <span>Ready to download</span>
          <strong>{clipsData?.ready_count ?? job.rendered_count ?? 0}</strong>
        </div>
        <div>
          <span>Need attention</span>
          <strong>{(clipsData?.stale_count || 0) + (clipsData?.failed_count || 0)}</strong>
        </div>
      </div>

      <div className="toolbar toolbar--results">
        <div className="filter-tabs" role="tablist" aria-label="Filter clips">
          {[
            { key: "all", label: "All clips" },
            { key: "ready", label: "Ready" },
            { key: "attention", label: "Needs work" },
          ].map((item) => (
            <button
              key={item.key}
              type="button"
              role="tab"
              aria-selected={clipFilter === item.key}
              className={`filter-tab ${clipFilter === item.key ? "is-active" : ""}`}
              onClick={() => setClipFilter(item.key)}
            >
              {item.label}
            </button>
          ))}
        </div>
        <label className="select-inline">
          <span>Sort</span>
          <select value={sort} onChange={(event) => setSort(event.target.value)}>
            <option value="score">Best match</option>
            <option value="rank">Detection rank</option>
            <option value="duration">Longest</option>
          </select>
        </label>
      </div>

      {clipsLoading ? (
        <div className="clip-grid">
          {[0, 1, 2, 3].map((index) => (
            <div className="clip-card clip-card--skeleton" key={index}>
              <div className="skeleton skeleton-thumb" />
              <div className="skeleton skeleton-line skeleton-line--wide" />
              <div className="skeleton skeleton-line" />
            </div>
          ))}
        </div>
      ) : filtered.length === 0 ? (
        <div className="empty-panel">
          <Film size={28} />
          <h2>{clips.length === 0 ? "No clips were detected" : "No clips match this filter"}</h2>
          <p>
            {clips.length === 0
              ? "The detector did not find enough standalone moments in this transcript. Try a longer source with clearer speech, or adjust the focus instruction and retry."
              : "Switch back to all clips to see the rest of the set."}
          </p>
          {clips.length === 0 && job.can_retry ? (
            <button type="button" className="button button--secondary" onClick={onRetry}>
              <RotateCcw size={15} /> Retry project
            </button>
          ) : null}
        </div>
      ) : (
        <div className="clip-grid">
          {filtered.map((clip) => (
            <ClipCard key={clip.clip_id} clip={clip} />
          ))}
        </div>
      )}

      {job.status === "completed" && job.can_cancel ? (
        <div className="result-footer">
          <button
            type="button"
            className="button button--ghost button--sm button--danger-text"
            onClick={onCancel}
            disabled={cancelling}
          >
            Cancel project
          </button>
        </div>
      ) : null}
    </>
  );
}

function TranscriptView({ job }) {
  const [transcript, setTranscript] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [query, setQuery] = useState("");
  const { toast } = useToast();

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    api
      .getTranscript(job.video_id)
      .then((data) => {
        if (!cancelled) {
          setTranscript(data);
          setError(null);
          setLoading(false);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setError(err);
          setLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [job.video_id]);

  const segments = useMemo(() => {
    const list = transcript?.segments || [];
    if (!query.trim()) return list;
    const needle = query.trim().toLowerCase();
    return list.filter((segment) => segment.text.toLowerCase().includes(needle));
  }, [transcript, query]);

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(transcript?.full_text || "");
      toast("Transcript copied.", "success");
    } catch {
      toast("Could not access the clipboard.", "error");
    }
  };

  if (loading) {
    return (
      <div className="transcript-panel">
        <div className="skeleton skeleton-line skeleton-line--wide" />
        <div className="skeleton skeleton-line" />
        <div className="skeleton skeleton-line" />
      </div>
    );
  }
  if (error) {
    return (
      <div className="empty-panel">
        <TriangleAlert size={26} />
        <h2>Transcript unavailable</h2>
        <p>{error.message}</p>
      </div>
    );
  }

  return (
    <div className="transcript-layout">
      <div className="transcript-panel">
        <div className="transcript-toolbar">
          <div>
            <h2>Transcript</h2>
            <p>
              {transcript?.segment_count || 0} segments
              {transcript?.language ? ` · ${transcript.language}` : ""}
              {transcript?.was_empty ? " · empty transcript" : ""}
            </p>
          </div>
          <button type="button" className="button button--ghost button--sm" onClick={copy}>
            <Copy size={14} /> Copy all
          </button>
        </div>
        <label className="search-field search-field--full">
          <Search size={15} aria-hidden="true" />
          <span className="sr-only">Search transcript</span>
          <input
            type="search"
            placeholder="Search the transcript"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
          />
        </label>
        {segments.length === 0 ? (
          <p className="transcript-empty">
            {transcript?.was_empty
              ? "The transcription engine found no speech in this source. Clip detection may be limited."
              : "No segments match your search."}
          </p>
        ) : (
          <ol className="transcript-list">
            {segments.map((segment, index) => (
              <li key={`${segment.start}-${index}`}>
                <span className="transcript-time">{formatDuration(segment.start)}</span>
                <p>{segment.text}</p>
              </li>
            ))}
          </ol>
        )}
      </div>
      <aside className="transcript-aside">
        <div className="side-panel-card">
          <span className="side-panel-title">How this is used</span>
          <p>
            The transcript feeds clip detection and the focus instruction. It is
            not used to generate new claims or rewrite the speaker’s words.
          </p>
        </div>
        <div className="side-panel-card side-panel-card--quiet">
          <span className="side-panel-title">Transcript file</span>
          <a
            href={job.transcript_url || "#"}
            className="text-link text-link--small"
            target="_blank"
            rel="noreferrer"
          >
            Open raw JSON <ExternalLink size={13} />
          </a>
        </div>
      </aside>
    </div>
  );
}

function SourceView({ job }) {
  return (
    <div className="source-view">
      <div className="source-player">
        {job.source_media_url ? (
          <video src={job.source_media_url} controls preload="metadata" playsInline />
        ) : (
          <div className="source-placeholder">
            <Film size={30} />
            <p>The normalized source is not available yet.</p>
          </div>
        )}
      </div>
      <div className="source-details">
        <span className="side-panel-title">Source media</span>
        <dl className="detail-list">
          <div>
            <dt>Type</dt>
            <dd>{job.source_type === "youtube" ? "YouTube" : "Uploaded / local"}</dd>
          </div>
          <div>
            <dt>Origin</dt>
            <dd className="break-word">{job.source_url || "—"}</dd>
          </div>
          <div>
            <dt>Duration</dt>
            <dd>{formatDuration(job.duration_seconds)}</dd>
          </div>
          <div>
            <dt>Dimensions</dt>
            <dd>
              {job.config?.source_width && job.config?.source_height
                ? `${job.config.source_width}×${job.config.source_height}`
                : "—"}
            </dd>
          </div>
          <div>
            <dt>Normalized</dt>
            <dd>{job.was_normalized ? "Yes" : "Not required"}</dd>
          </div>
          <div>
            <dt>Created</dt>
            <dd>{relativeTime(job.created_at)}</dd>
          </div>
        </dl>
        <p className="side-panel-note">
          The source player uses HTTP Range requests, so seeking is handled
          without copying the file into the browser first.
        </p>
      </div>
    </div>
  );
}

export default function Project() {
  const { videoId } = useParams();
  const [pollKey, setPollKey] = useState(0);
  const { job, setJob, loading, error, refresh } = useJob(videoId, { pollKey });
  const [searchParams, setSearchParams] = useSearchParams();
  const tab = searchParams.get("tab") || "clips";
  const { data: clipsData, loading: clipsLoading } = useClips(videoId, {
    enabled: Boolean(job && ["completed", "rendering", "exporting"].includes(job.status)),
  });
  const [cancelling, setCancelling] = useState(false);
  const [retrying, setRetrying] = useState(false);
  const retryInFlight = useRef(false); // blocks a second click before re-render
  const { toast } = useToast();
  useDocumentTitle(job?.title || "Project");

  const setTab = (nextTab) => {
    const next = new URLSearchParams(searchParams);
    if (nextTab === "clips") next.delete("tab");
    else next.set("tab", nextTab);
    setSearchParams(next, { replace: true });
  };

  const handleRetry = async () => {
    if (retryInFlight.current) return;
    retryInFlight.current = true;
    setRetrying(true);
    try {
      const next = await api.retryJob(videoId);
      setJob(next);
      const position = queueSummary(next?.queue);
      toast(position ? `Project queued again (${position.short}).` : "Project queued again.", "success");
      // A failed job stops the polling timer. Restart the hook explicitly so
      // the retried job's progress keeps updating in this tab.
      setPollKey((value) => value + 1);
    } catch (err) {
      toast(describeError(err, "The project could not be queued again."), "error");
      refresh();
    } finally {
      retryInFlight.current = false;
      setRetrying(false);
    }
  };

  const handleCancel = async () => {
    if (!window.confirm("Cancel this project? Existing rendered clips will be kept.")) {
      return;
    }
    setCancelling(true);
    try {
      await api.cancelJob(videoId);
      toast("Project cancelled.", "info");
      await refresh();
    } catch (err) {
      toast(err.message, "error");
    } finally {
      setCancelling(false);
    }
  };

  if (loading && !job) {
    return (
      <div className="shell page">
        <div className="project-loading">
          <Loader2 size={24} className="spin" />
          <span>Loading project…</span>
        </div>
      </div>
    );
  }

  if (error && !job) {
    return (
      <div className="shell page">
        <div className="empty-panel">
          <TriangleAlert size={28} />
          <h2>Project not found</h2>
          <p>{error.message}</p>
          <Link to="/app" className="button button--secondary">
            Back to projects
          </Link>
        </div>
      </div>
    );
  }

  if (!job) return null;

  const active = isActiveStatus(job.status);
  const failed = job.status === "failed";
  const cancelled = job.status === "cancelled";
  const failureCode = job.error_code || inferFailureCode(job.error_message);
  const failureMessage =
    formatFailureMessage(job.error_message) ||
    "The backend did not provide an error message.";

  return (
    <div className="shell page">
      <Link to="/app" className="back-link">
        <ArrowLeft size={15} /> All projects
      </Link>

      <div className="project-header">
        <div className="project-header-copy">
          <div className="project-title-row">
            <h1>{job.title || "Untitled project"}</h1>
            <StatusBadge status={job.status} pulse={active} />
          </div>
          <div className="project-header-meta">
            <span>{displaySource(job)}</span>
            <span>·</span>
            <span>{relativeTime(job.created_at)}</span>
            <span>·</span>
            <span>
              {job.clip_count || 0}{" "}
              {(job.clip_count || 0) === 1 ? "clip" : "clips"}
            </span>
            {job.duration_seconds ? (
              <>
                <span>·</span>
                <span>{formatDuration(job.duration_seconds)} source</span>
              </>
            ) : null}
          </div>
        </div>
        <div className="project-header-actions">
          {job.clip_count ? (
            <Link to={`/app/projects/${videoId}/workspace`} className="button button--primary button--sm">
              Open workspace
            </Link>
          ) : null}
          {job.download_url ? (
            <a href={job.download_url} className="button button--secondary button--sm">
              <Download size={15} /> Download ZIP
            </a>
          ) : null}
          {(failed || cancelled) && job.can_retry ? (
            <button type="button" className="button button--primary button--sm" onClick={handleRetry}
              disabled={retrying} aria-busy={retrying}>
              {retrying ? <Loader2 size={15} className="spin" /> : <RotateCcw size={15} />}
              {retrying ? "Retrying…" : "Retry"}
            </button>
          ) : null}
          {active ? (
            <button
              type="button"
              className="button button--ghost button--sm button--danger-text"
              onClick={handleCancel}
              disabled={cancelling}
            >
              {cancelling ? <Loader2 size={14} className="spin" /> : <X size={14} />}
              Cancel
            </button>
          ) : null}
          <button
            type="button"
            className="icon-button"
            onClick={refresh}
            aria-label="Refresh project"
            title="Refresh project"
          >
            <RefreshCw size={16} />
          </button>
        </div>
      </div>

      {active ? (
        <ProcessingView job={job} onCancel={handleCancel} cancelling={cancelling} />
      ) : failed ? (
        <div className="failure-panel">
          <span className="failure-icon">
            <TriangleAlert size={26} />
          </span>
          <div>
            <span className="eyebrow">Pipeline stopped</span>
            <h2>This project did not finish.</h2>
            <p>{failureMessage}</p>
            {failureCode ? (
              <p className="failure-code">
                <strong>{failureLabel(failureCode)}</strong>
                <span>
                  {job.error_recoverable
                    ? "This looks temporary. Retry after checking the connection."
                    : "This is not a temporary network error. Retrying without changing the source or server setup is unlikely to help."}
                </span>
              </p>
            ) : null}
            <div className="failure-actions">
              {job.can_retry ? (
                <button type="button" className="button button--primary" onClick={handleRetry}
                  disabled={retrying} aria-busy={retrying}>
                  {retrying ? <Loader2 size={16} className="spin" /> : <RotateCcw size={16} />}
                  {retrying ? "Retrying…" : "Retry project"}
                </button>
              ) : null}
              <Link to="/app/new" className="button button--ghost">
                Start a new project
              </Link>
            </div>
            <p className="failure-note">
              A retry reuses the persisted project and starts the pipeline again.
              Existing artifacts are kept, and this failure stays in the attempt history.
            </p>
            <AttemptHistory attempts={job.attempts} />
          </div>
        </div>
      ) : cancelled ? (
        <div className="failure-panel failure-panel--cancelled">
          <span className="failure-icon">
            <CircleAlert size={26} />
          </span>
          <div>
            <span className="eyebrow">Cancelled</span>
            <h2>{job.queue?.state === "stopping" ? "Stopping this project…" : "This project was stopped."}</h2>
            <p>
              {job.queue?.state === "stopping"
                ? "The current stage is finishing before it stops. You can retry once it has stopped."
                : "Rendered clips that finished before cancellation are still stored. Retry to run the pipeline again."}
            </p>
            <div className="failure-actions">
              {job.can_retry ? (
                <button type="button" className="button button--primary" onClick={handleRetry}
                  disabled={retrying} aria-busy={retrying}>
                  {retrying ? <Loader2 size={16} className="spin" /> : <RotateCcw size={16} />}
                  {retrying ? "Retrying…" : "Retry project"}
                </button>
              ) : null}
              <Link to="/app" className="button button--ghost">
                Back to projects
              </Link>
            </div>
            <AttemptHistory attempts={job.attempts} />
          </div>
        </div>
      ) : (
        <>
          <div className="result-tabs" role="tablist" aria-label="Project views">
            {TABS.map((item) => (
              <button
                key={item.key}
                type="button"
                role="tab"
                aria-selected={tab === item.key}
                className={`result-tab ${tab === item.key ? "is-active" : ""}`}
                onClick={() => setTab(item.key)}
              >
                {item.label}
                {item.key === "clips" ? (
                  <span className="result-tab-count">{clipsData?.total ?? job.clip_count ?? 0}</span>
                ) : null}
              </button>
            ))}
          </div>

          {tab === "clips" ? (
            <ResultsView
              job={job}
              clipsData={clipsData}
              clipsLoading={clipsLoading}
              onRetry={handleRetry}
              onCancel={handleCancel}
              cancelling={cancelling}
            />
          ) : tab === "transcript" ? (
            <TranscriptView job={job} />
          ) : (
            <SourceView job={job} />
          )}
        </>
      )}
    </div>
  );
}
