import { statusMeta } from "../lib/api";

export default function StatusBadge({ status, label, pulse = false }) {
  const meta = statusMeta(status);
  return (
    <span className={`status-badge status-badge--${meta.tone}`}>
      {pulse && meta.tone === "violet" ? (
        <span className="status-dot status-dot--pulse" aria-hidden="true" />
      ) : (
        <span className="status-dot" aria-hidden="true" />
      )}
      {label || meta.label}
    </span>
  );
}
