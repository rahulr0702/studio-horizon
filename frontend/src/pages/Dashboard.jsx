import { useEffect, useMemo, useRef, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import {
  Archive,
  ArchiveRestore,
  ArrowRight,
  Clapperboard,
  Clock3,
  Film,
  FolderOpen,
  Plus,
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
  formatDuration,
  isActiveStatus,
  relativeTime,
} from "../lib/api";
import { useDocumentTitle } from "../lib/hooks";
import StatusBadge from "../components/StatusBadge";
import ProgressBar from "../components/ProgressBar";
import { useToast } from "../components/Toast";

const FILTERS = [
  { key: "all", label: "All projects" },
  { key: "active", label: "In progress" },
  { key: "ready", label: "Ready" },
  { key: "attention", label: "Needs attention" },
];

function ProjectThumb({ job }) {
  const [failed, setFailed] = useState(false);
  if (job.thumbnail_url && !failed) {
    return (
      <img
        className="project-thumb-image"
        src={job.thumbnail_url}
        alt=""
        loading="lazy"
        onError={() => setFailed(true)}
      />
    );
  }
  return (
    <div className={`project-thumb-fallback project-thumb-fallback--${job.source_type}`}>
      {job.source_type === "youtube" ? <Clapperboard size={26} /> : <Film size={26} />}
      <span>{displaySource(job)}</span>
    </div>
  );
}

function ProjectCard({ job, onRetry, onCancel, onArchive, busy }) {
  const active = isActiveStatus(job.status);
  const canArchive = !active && ["completed", "failed", "cancelled"].includes(job.status);
  return (
    <article className={`project-card ${job.archived ? "is-archived" : ""}`}>
      <Link
        to={`/app/projects/${job.video_id}`}
        className="project-card-main"
        aria-label={`Open ${job.title || "project"}`}
      >
        <div className="project-thumb">
          <ProjectThumb job={job} />
          <div className="project-thumb-overlay">
            <StatusBadge status={job.status} pulse={active} />
            <div className="project-thumb-meta">
              {job.archived ? (
                <span className="project-archived-badge">
                  <Archive size={12} /> Archived
                </span>
              ) : null}
              {job.duration_seconds ? (
                <span className="project-duration">{formatDuration(job.duration_seconds)}</span>
              ) : null}
            </div>
          </div>
        </div>
        <div className="project-card-body">
          <div className="project-card-heading">
            <h2>{job.title || "Untitled project"}</h2>
            <span className="project-source">{displaySource(job)}</span>
          </div>
          <div className="project-meta-row">
            <span>
              <Clock3 size={13} />
              {relativeTime(job.created_at)}
            </span>
            <span>
              <Film size={13} />
              {job.clip_count || 0} {job.clip_count === 1 ? "clip" : "clips"}
            </span>
            <span>
              <Sparkles size={13} />
              {job.rendered_count || 0} ready
            </span>
          </div>
          {active ? (
            <div className="project-progress">
              <div className="project-progress-label">
                <span>
                  {queueSummary(job.queue)
                    ? `Waiting · ${queueSummary(job.queue).short}`
                    : job.stages?.find((stage) => stage.status === "running")?.label || "Processing"}
                </span>
                <span>{queueSummary(job.queue) ? "" : `${Math.round(job.progress || 0)}%`}</span>
              </div>
              <ProgressBar value={job.progress} label="Project progress" />
            </div>
          ) : job.status === "failed" ? (
            <p className="project-error" title={job.error_message || ""}>
              <TriangleAlert size={14} />
              {job.error_message || "The pipeline stopped before finishing."}
            </p>
          ) : (
            <div className="project-ready-row">
              <span className="project-ready-count">
                {job.rendered_count || 0} of {job.clip_count || 0} rendered
              </span>
              <span className="project-open">
                Open project <ArrowRight size={14} />
              </span>
            </div>
          )}
        </div>
      </Link>
      {(job.can_retry || job.can_cancel || canArchive) && (
        <div className="project-card-actions">
          {job.can_retry && (
            <button
              type="button"
              className="button button--ghost button--xs"
              onClick={() => onRetry(job.video_id)}
              disabled={busy}
            >
              <RotateCcw size={13} /> Retry
            </button>
          )}
          {job.can_cancel && (
            <button
              type="button"
              className="button button--ghost button--xs button--danger-text"
              onClick={() => onCancel(job.video_id)}
              disabled={busy}
            >
              <X size={13} /> Cancel
            </button>
          )}
          {canArchive ? (
            <button
              type="button"
              className="button button--ghost button--xs"
              onClick={() => onArchive(job.video_id, !job.archived)}
              disabled={busy}
            >
              {job.archived ? (
                <>
                  <ArchiveRestore size={13} /> Restore
                </>
              ) : (
                <>
                  <Archive size={13} /> Archive
                </>
              )}
            </button>
          ) : null}
        </div>
      )}
    </article>
  );
}

export default function Dashboard() {
  useDocumentTitle("Projects");
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [filter, setFilter] = useState("all");
  const [query, setQuery] = useState("");
  const [showArchived, setShowArchived] = useState(false);
  const [busyId, setBusyId] = useState(null);
  const [refreshing, setRefreshing] = useState(false);
  const timerRef = useRef(null);
  const navigate = useNavigate();
  const { toast } = useToast();

  const load = async ({ silent = false } = {}) => {
    if (!silent) setRefreshing(true);
    try {
      const next = await api.listJobs({ limit: 100, include_archived: showArchived });
      setData(next);
      setError(null);
    } catch (err) {
      setError(err);
    } finally {
      setLoading(false);
      setRefreshing(false);
    }
  };

  useEffect(() => {
    let cancelled = false;
    const run = async () => {
      try {
        const next = await api.listJobs({
          limit: 100,
          include_archived: showArchived,
        });
        if (cancelled) return;
        setData(next);
        setError(null);
        setLoading(false);
        const hasActive = next.jobs.some((job) => isActiveStatus(job.status));
        if (hasActive) {
          timerRef.current = window.setTimeout(run, 4000);
        }
      } catch (err) {
        if (cancelled) return;
        setError(err);
        setLoading(false);
        timerRef.current = window.setTimeout(run, 6000);
      }
    };
    run();
    return () => {
      cancelled = true;
      if (timerRef.current) window.clearTimeout(timerRef.current);
    };
  }, [showArchived]);

  const jobs = data?.jobs || [];
  const filtered = useMemo(() => {
    const needle = query.trim().toLowerCase();
    return jobs.filter((job) => {
      if (filter === "active" && !isActiveStatus(job.status)) return false;
      if (filter === "ready" && job.status !== "completed") return false;
      if (
        filter === "attention" &&
        !["failed", "cancelled"].includes(job.status) &&
        !(job.status === "completed" && job.failed_render_count > 0)
      ) {
        return false;
      }
      if (needle) {
        const haystack = `${job.title || ""} ${job.source_url || ""} ${displaySource(job)}`.toLowerCase();
        if (!haystack.includes(needle)) return false;
      }
      return true;
    });
  }, [jobs, filter, query]);

  const summary = useMemo(() => {
    const liveJobs = jobs.filter((job) => !job.archived);
    return {
      total: liveJobs.length,
      active: liveJobs.filter((job) => isActiveStatus(job.status)).length,
      ready: liveJobs.reduce((sum, job) => sum + (job.rendered_count || 0), 0),
      completed: liveJobs.filter((job) => job.status === "completed").length,
    };
  }, [jobs]);

  const handleRetry = async (videoId) => {
    setBusyId(videoId);
    try {
      await api.retryJob(videoId);
      toast("Project queued again.", "success");
      await load({ silent: true });
      navigate(`/app/projects/${videoId}`);
    } catch (err) {
      toast(describeError(err, "The project could not be queued again."), "error");
    } finally {
      setBusyId(null);
    }
  };

  const handleCancel = async (videoId) => {
    setBusyId(videoId);
    try {
      await api.cancelJob(videoId);
      toast("Project cancelled. Existing renders were kept.", "info");
      await load({ silent: true });
    } catch (err) {
      toast(err.message, "error");
    } finally {
      setBusyId(null);
    }
  };

  const handleArchive = async (videoId, archived) => {
    setBusyId(videoId);
    try {
      if (archived) {
        await api.archiveJob(videoId);
        toast("Project archived. Its files and edits were kept.", "success");
      } else {
        await api.unarchiveJob(videoId);
        toast("Project restored to the dashboard.", "success");
      }
      await load({ silent: true });
    } catch (err) {
      toast(err.message, "error");
    } finally {
      setBusyId(null);
    }
  };

  return (
    <div className="shell page">
      <div className="page-heading">
        <div>
          <span className="eyebrow">Workspace</span>
          <h1>Projects</h1>
          <p className="page-subtitle">
            Every upload, stage, edit, and render is persisted here.
          </p>
        </div>
        <div className="page-heading-actions">
          <button
            type="button"
            className="button button--ghost button--sm"
            onClick={() => load()}
            disabled={refreshing}
          >
            <RefreshCw size={14} className={refreshing ? "spin" : ""} />
            Refresh
          </button>
          <Link to="/app/new" className="button button--primary button--sm">
            <Plus size={15} /> New project
          </Link>
        </div>
      </div>

      <div className="stat-grid">
        <div className="stat-card">
          <span className="stat-label">Projects</span>
          <strong>{summary.total}</strong>
          <span className="stat-note">All time</span>
        </div>
        <div className="stat-card">
          <span className="stat-label">In progress</span>
          <strong>{summary.active}</strong>
          <span className="stat-note">Running now</span>
        </div>
        <div className="stat-card">
          <span className="stat-label">Clips ready</span>
          <strong>{summary.ready}</strong>
          <span className="stat-note">Playable MP4s</span>
        </div>
        <div className="stat-card">
          <span className="stat-label">Completed</span>
          <strong>{summary.completed}</strong>
          <span className="stat-note">Projects with results</span>
        </div>
      </div>

      <div className="toolbar">
        <div className="filter-tabs" role="tablist" aria-label="Filter projects">
          {FILTERS.map((item) => (
            <button
              key={item.key}
              type="button"
              role="tab"
              aria-selected={filter === item.key}
              className={`filter-tab ${filter === item.key ? "is-active" : ""}`}
              onClick={() => setFilter(item.key)}
            >
              {item.label}
              {item.key === "active" && summary.active > 0 ? (
                <span className="filter-count">{summary.active}</span>
              ) : null}
            </button>
          ))}
        </div>
        <div className="toolbar-tools">
          <label className="archive-toggle">
            <input
              type="checkbox"
              checked={showArchived}
              onChange={(event) => setShowArchived(event.target.checked)}
            />
            <Archive size={14} aria-hidden="true" />
            <span>Show archived</span>
          </label>
          <label className="search-field">
            <Search size={15} aria-hidden="true" />
            <span className="sr-only">Search projects</span>
            <input
              type="search"
              placeholder="Search projects"
              value={query}
              onChange={(event) => setQuery(event.target.value)}
            />
          </label>
        </div>
      </div>

      {loading ? (
        <div className="project-grid" aria-label="Loading projects">
          {[0, 1, 2].map((index) => (
            <div className="project-card project-card--skeleton" key={index}>
              <div className="skeleton skeleton-thumb" />
              <div className="skeleton skeleton-line skeleton-line--wide" />
              <div className="skeleton skeleton-line" />
            </div>
          ))}
        </div>
      ) : error ? (
        <div className="empty-panel">
          <TriangleAlert size={26} />
          <h2>Could not load projects</h2>
          <p>{error.message}</p>
          <button type="button" className="button button--secondary" onClick={() => load()}>
            Try again
          </button>
        </div>
      ) : filtered.length === 0 ? (
        <div className="empty-panel">
          <span className="empty-icon">
            {jobs.length === 0 ? <FolderOpen size={28} /> : <Search size={28} />}
          </span>
          <h2>{jobs.length === 0 ? "No projects yet" : "No projects match"}</h2>
          <p>
            {jobs.length === 0
              ? "Upload a recording to transcribe it, find its strongest moments, and render your first set of clips."
              : "Try a different filter or search term."}
          </p>
          {jobs.length === 0 ? (
            <Link to="/app/new" className="button button--primary">
              <Plus size={16} /> Start a project
            </Link>
          ) : (
            <button
              type="button"
              className="button button--secondary"
              onClick={() => {
                setFilter("all");
                setQuery("");
              }}
            >
              Clear filters
            </button>
          )}
        </div>
      ) : (
        <div className="project-grid">
          {filtered.map((job) => (
            <ProjectCard
              key={job.video_id}
              job={job}
              busy={busyId === job.video_id}
              onRetry={handleRetry}
              onCancel={handleCancel}
              onArchive={handleArchive}
            />
          ))}
        </div>
      )}
    </div>
  );
}
