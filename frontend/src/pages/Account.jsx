import { useCallback, useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { BarChart3, CircleAlert, Info, Loader2, LogOut, RefreshCw, UserRound } from "lucide-react";
import { authApi, describeError, formatBytes, formatSecondsLong } from "../lib/api";
import { useAuth } from "../lib/auth";
import { useDocumentTitle } from "../lib/hooks";
import { useToast } from "../components/Toast";

// The four kinds always present in GET /api/v1/me/usage (api/schemas/usage.py).
export const USAGE_ROWS = [
  { kind: "job_completed", label: "Completed jobs", format: (q) => formatCount(q, "job") },
  { kind: "source_seconds_processed", label: "Source video processed", format: (q) => formatSecondsLong(q) },
  { kind: "clip_rendered", label: "Rendered clips", format: (q) => formatCount(q, "clip") },
  { kind: "upload_bytes", label: "Uploaded data", format: (q) => formatBytes(q) },
];

function formatCount(quantity, noun) {
  const value = Number(quantity);
  if (!Number.isFinite(value)) return "—";
  const rounded = Number.isInteger(value) ? value : Number(value.toFixed(2));
  return `${rounded.toLocaleString()} ${noun}${rounded === 1 ? "" : "s"}`;
}

function formatDate(value, options) {
  if (!value) return "—";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "—";
  return date.toLocaleDateString(undefined, options);
}

function periodLabel(period) {
  // Rendered in UTC: the usage period is a UTC calendar month.
  const label = formatDate(period.start, { month: "long", year: "numeric", timeZone: "UTC" });
  return `${label} (UTC)`;
}

function periodRange(period) {
  const fmt = { day: "numeric", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit", timeZone: "UTC", hour12: false };
  const start = new Date(period.start);
  const end = new Date(period.end);
  if (Number.isNaN(start.getTime()) || Number.isNaN(end.getTime())) return null;
  return `${start.toLocaleString(undefined, fmt)} – ${end.toLocaleString(undefined, fmt)} UTC (end exclusive)`;
}

function isZero(breakdown) {
  return USAGE_ROWS.every(({ kind }) => !breakdown?.[kind]?.event_count);
}

function useUsage() {
  const [state, setState] = useState({ usage: null, loading: true, error: null });
  const load = useCallback(async () => {
    setState((current) => ({ ...current, loading: true, error: null }));
    try {
      const usage = await authApi.usage();
      setState({ usage, loading: false, error: null });
    } catch (error) {
      setState({ usage: null, loading: false, error });
    }
  }, []);
  useEffect(() => {
    load();
  }, [load]);
  return { ...state, reload: load };
}

function UsageValue({ metric, format }) {
  if (!metric) return <span className="usage-value">—</span>;
  // Raw value and unit are kept, exactly as returned, in the title / data value.
  return (
    <data className="usage-value" value={metric.quantity} title={`${metric.quantity} ${metric.unit}`}>
      {format(metric.quantity)}
      <small>
        {metric.event_count} event{metric.event_count === 1 ? "" : "s"}
      </small>
    </data>
  );
}

function UsagePanel() {
  const { usage, loading, error, reload } = useUsage();

  if (loading && !usage) {
    return (
      <section className="settings-panel settings-panel--wide" aria-labelledby="usage-heading">
        <div className="settings-panel-heading">
          <h2 id="usage-heading">Usage</h2>
        </div>
        <div className="project-loading project-loading--compact" role="status">
          <Loader2 size={20} className="spin" aria-hidden="true" />
          <span>Loading usage…</span>
        </div>
      </section>
    );
  }

  if (error) {
    return (
      <section className="settings-panel settings-panel--wide" aria-labelledby="usage-heading">
        <div className="settings-panel-heading">
          <h2 id="usage-heading">Usage</h2>
        </div>
        <div className="inline-alert inline-alert--error" role="alert">
          <CircleAlert size={15} aria-hidden="true" />
          <span>Usage is unavailable right now. {describeError(error)}</span>
        </div>
        <div className="form-actions form-actions--start">
          <button type="button" className="button button--secondary button--sm" onClick={reload}>
            <RefreshCw size={14} aria-hidden="true" /> Try again
          </button>
        </div>
      </section>
    );
  }

  const { plan, period, current_period: current, all_time: allTime, notes } = usage;
  const range = periodRange(period);
  const empty = isZero(allTime);

  return (
    <section className="settings-panel settings-panel--wide" aria-labelledby="usage-heading">
      <div className="settings-panel-heading">
        <h2 id="usage-heading">Usage</h2>
        <button type="button" className="button button--ghost button--xs" onClick={reload} disabled={loading}>
          <RefreshCw size={13} className={loading ? "spin" : ""} aria-hidden="true" /> Refresh
        </button>
      </div>

      <dl className="settings-list usage-plan">
        <div>
          <dt>Plan</dt>
          <dd>
            {plan.name} <code className="usage-plan-key">{plan.key}</code>
          </dd>
        </div>
        <div>
          <dt>Current period</dt>
          <dd>
            {periodLabel(period)}
            {range ? <small className="usage-range">{range}</small> : null}
          </dd>
        </div>
      </dl>

      {!plan.limits_enforced ? (
        <div className="inline-alert" role="note">
          <Info size={15} aria-hidden="true" />
          <span>
            Plan limits are not currently enforced. Usage is recorded for your information only.
            {!plan.limits_confirmed ? " Plan limits have not been finalised." : ""}
          </span>
        </div>
      ) : null}

      {empty ? (
        <div className="usage-empty">
          <BarChart3 size={22} aria-hidden="true" />
          <p>
            No usage recorded yet. Completed jobs, processed video, rendered clips and uploads will
            appear here.
          </p>
        </div>
      ) : null}

      <table className="usage-table">
        <caption className="sr-only">Usage for this month and all time</caption>
        <thead>
          <tr>
            <th scope="col">Metric</th>
            <th scope="col">This month</th>
            <th scope="col">All time</th>
          </tr>
        </thead>
        <tbody>
          {USAGE_ROWS.map((row) => (
            <tr key={row.kind} data-kind={row.kind}>
              <th scope="row">{row.label}</th>
              <td data-label="This month">
                <UsageValue metric={current?.[row.kind]} format={row.format} />
              </td>
              <td data-label="All time">
                <UsageValue metric={allTime?.[row.kind]} format={row.format} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>

      {notes?.length ? (
        <ul className="notes-list usage-notes">
          {notes.map((note) => (
            <li key={note}>
              <Info size={14} aria-hidden="true" />
              <span>{note}</span>
            </li>
          ))}
        </ul>
      ) : null}
    </section>
  );
}

export default function Account() {
  useDocumentTitle("Account");
  const { user, logout } = useAuth();
  const { toast } = useToast();
  const navigate = useNavigate();
  const [signingOut, setSigningOut] = useState(false);

  const signOut = async () => {
    if (signingOut) return;
    setSigningOut(true);
    try {
      await logout();
      navigate("/login", { replace: true, state: { reason: "signed_out" } });
    } catch (error) {
      toast(`Could not sign out. ${describeError(error)}`, "error");
      setSigningOut(false);
    }
  };

  return (
    <div className="shell page">
      <div className="page-heading">
        <div>
          <span className="eyebrow">Account</span>
          <h1>Your account</h1>
          <p className="page-subtitle">Your sign-in details and how much you have used ReelIQ.</p>
        </div>
      </div>

      <div className="settings-grid">
        <section className="settings-panel" aria-labelledby="account-heading">
          <div className="settings-panel-heading">
            <h2 id="account-heading">Profile</h2>
            <span className="runtime-icon" aria-hidden="true">
              <UserRound size={16} />
            </span>
          </div>
          <dl className="settings-list">
            <div>
              <dt>Email</dt>
              <dd className="account-email">{user.email}</dd>
            </div>
            {user.display_name ? (
              <div>
                <dt>Name</dt>
                <dd>{user.display_name}</dd>
              </div>
            ) : null}
            <div>
              <dt>Plan</dt>
              <dd>{user.plan_name}</dd>
            </div>
            <div>
              <dt>Member since</dt>
              <dd>{formatDate(user.created_at, { day: "numeric", month: "long", year: "numeric" })}</dd>
            </div>
          </dl>
          <div className="form-actions">
            <button type="button" className="button button--secondary" onClick={signOut} disabled={signingOut}>
              {signingOut ? <Loader2 size={15} className="spin" aria-hidden="true" /> : <LogOut size={15} aria-hidden="true" />}
              {signingOut ? "Signing out…" : "Sign out"}
            </button>
          </div>
        </section>

        <UsagePanel />
      </div>
    </div>
  );
}
