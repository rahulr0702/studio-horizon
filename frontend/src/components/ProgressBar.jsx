export default function ProgressBar({ value = 0, size = "md", label }) {
  const clamped = Math.max(0, Math.min(100, Number(value) || 0));
  return (
    <div
      className={`progress progress--${size}`}
      role="progressbar"
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(clamped)}
      aria-label={label || "Progress"}
    >
      <span className="progress-fill" style={{ width: `${clamped}%` }} />
    </div>
  );
}
