import { Link } from "react-router-dom";

export function LogoMark({ size = 36, className = "" }) {
  return (
    <svg
      className={className}
      width={size}
      height={size}
      viewBox="0 0 64 64"
      role="img"
      aria-label="ReelIQ"
    >
      <defs>
        <linearGradient id="reeliq-mark" x1="8" y1="4" x2="58" y2="60" gradientUnits="userSpaceOnUse">
          <stop stopColor="#c4b5fd" />
          <stop offset="0.5" stopColor="#8b5cf6" />
          <stop offset="1" stopColor="#5b21b6" />
        </linearGradient>
      </defs>
      <rect width="64" height="64" rx="16" fill="#111118" />
      <rect x="4" y="4" width="56" height="56" rx="13" fill="url(#reeliq-mark)" />
      <path d="M26 20.5v23l17-11.5-17-11.5Z" fill="#fff" />
      <path
        d="M17 15.5c-4.5 3-7 7.8-7 13.5M54 22.5c0-3.2-1.3-6.1-3.5-8.2"
        stroke="#ede9fe"
        strokeWidth="3.4"
        strokeLinecap="round"
        opacity=".85"
        fill="none"
      />
    </svg>
  );
}

export default function Logo({ compact = false, to = "/", className = "" }) {
  return (
    <Link to={to} className={`logo ${className}`} aria-label="ReelIQ home">
      <LogoMark size={compact ? 30 : 34} />
      <span className="logo-type">
        <span className="logo-word">
          Reel<span>IQ</span>
        </span>
        {!compact && <span className="logo-by">by Studio Horizon</span>}
      </span>
    </Link>
  );
}
