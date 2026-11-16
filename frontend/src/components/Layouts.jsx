import { useEffect, useState } from "react";
import { Link, NavLink, Outlet, useLocation, useNavigate } from "react-router-dom";
import {
  ArrowLeft,
  ArrowUpRight,
  LayoutDashboard,
  Loader2,
  LogOut,
  Menu,
  Plus,
  Settings,
  UserRound,
  X,
} from "lucide-react";
import Logo from "./Logo";
import { useToast } from "./Toast";
import { describeError } from "../lib/api";
import { useAuth } from "../lib/auth";

const MARKETING_LINKS = [
  { to: "/#how-it-works", label: "How it works" },
  { to: "/#capabilities", label: "Capabilities" },
  { to: "/#honesty", label: "What to expect" },
];

export function MarketingLayout() {
  const [open, setOpen] = useState(false);
  const location = useLocation();
  const { status } = useAuth();
  const signedIn = status === "authenticated";

  useEffect(() => {
    setOpen(false);
  }, [location.pathname, location.hash]);

  return (
    <div className="site">
      <a className="skip-link" href="#main">
        Skip to content
      </a>
      <header className="site-header">
        <div className="shell site-header-inner">
          <Logo />
          <nav className="site-nav" aria-label="Main navigation">
            {MARKETING_LINKS.map((link) => (
              <Link key={link.to} to={link.to} className="site-nav-link">
                {link.label}
              </Link>
            ))}
          </nav>
          <div className="site-actions">
            {signedIn ? (
              <Link to="/app" className="button button--ghost button--sm">
                Open dashboard
              </Link>
            ) : (
              <Link to="/login" className="button button--ghost button--sm">
                Sign in
              </Link>
            )}
            <Link to="/app/new" className="button button--primary button--sm">
              Start a project
              <ArrowUpRight size={15} />
            </Link>
          </div>
          <button
            type="button"
            className="icon-button mobile-menu-button"
            onClick={() => setOpen((value) => !value)}
            aria-expanded={open}
            aria-controls="mobile-nav"
            aria-label={open ? "Close menu" : "Open menu"}
          >
            {open ? <X size={20} /> : <Menu size={20} />}
          </button>
        </div>
        {open && (
          <div className="mobile-nav" id="mobile-nav">
            {MARKETING_LINKS.map((link) => (
              <Link key={link.to} to={link.to} className="mobile-nav-link">
                {link.label}
              </Link>
            ))}
            {signedIn ? (
              <Link to="/app" className="mobile-nav-link">
                Open dashboard
              </Link>
            ) : (
              <Link to="/login" className="mobile-nav-link">
                Sign in
              </Link>
            )}
            <Link to="/app/new" className="button button--primary">
              Start a project
            </Link>
          </div>
        )}
      </header>
      <main id="main">
        <Outlet />
      </main>
      <footer className="site-footer">
        <div className="shell footer-grid">
          <div className="footer-brand">
            <Logo />
            <p className="footer-tagline">Your videos. Smarter clips.</p>
            <p className="footer-note">
              A local-first video repurposing tool from Studio Horizon.
            </p>
          </div>
          <div className="footer-column">
            <h2>Product</h2>
            <Link to="/app/new">New project</Link>
            <Link to="/app">Dashboard</Link>
            <Link to="/app/settings">Runtime &amp; limits</Link>
            <Link to="/app/account">Account &amp; usage</Link>
          </div>
          <div className="footer-column">
            <h2>Legal</h2>
            <Link to="/legal/terms">Terms of use</Link>
            <Link to="/legal/privacy">Privacy</Link>
            <Link to="/legal/acceptable-use">Acceptable use</Link>
          </div>
          <div className="footer-column">
            <h2>Project</h2>
            <a href="/api/docs" target="_blank" rel="noreferrer">
              API reference <ArrowUpRight size={13} />
            </a>
            <a href="/api/v1/health" target="_blank" rel="noreferrer">
              Health status <ArrowUpRight size={13} />
            </a>
          </div>
        </div>
        <div className="shell footer-bottom">
          <span>© {new Date().getFullYear()} Studio Horizon. ReelIQ is a working prototype.</span>
          <span className="footer-build">Private accounts. No third-party analytics. Your media stays on this server.</span>
        </div>
      </footer>
    </div>
  );
}

const APP_LINKS = [
  { to: "/app", label: "Projects", icon: LayoutDashboard, end: true },
  { to: "/app/new", label: "New project", icon: Plus },
  { to: "/app/settings", label: "Runtime", icon: Settings },
  { to: "/app/account", label: "Account", icon: UserRound },
];

function useSignOut() {
  const { logout } = useAuth();
  const { toast } = useToast();
  const navigate = useNavigate();
  const [busy, setBusy] = useState(false);
  const signOut = async () => {
    if (busy) return;
    setBusy(true);
    try {
      await logout();
      navigate("/login", { replace: true, state: { reason: "signed_out" } });
    } catch (error) {
      toast(`Could not sign out. ${describeError(error)}`, "error");
      setBusy(false);
    }
  };
  return { signOut, busy };
}

export function AppLayout() {
  const [open, setOpen] = useState(false);
  const location = useLocation();
  const { user } = useAuth();
  const { signOut, busy } = useSignOut();

  useEffect(() => {
    setOpen(false);
  }, [location.pathname]);

  return (
    <div className="site site--app">
      <a className="skip-link" href="#main">
        Skip to content
      </a>
      <header className="app-header">
        <div className="shell app-header-inner">
          <Logo compact />
          <nav className="app-nav" aria-label="Application navigation">
            {APP_LINKS.map((link) => (
              <NavLink
                key={link.to}
                to={link.to}
                end={link.end}
                className={({ isActive }) =>
                  `app-nav-link ${isActive ? "is-active" : ""}`
                }
              >
                <link.icon size={16} />
                {link.label}
              </NavLink>
            ))}
          </nav>
          <div className="app-header-actions">
            <Link to="/app/new" className="button button--primary button--sm">
              <Plus size={15} />
              New project
            </Link>
            <Link to="/app/account" className="app-user" title={user?.email}>
              <UserRound size={15} aria-hidden="true" />
              <span className="app-user-email">{user?.email}</span>
            </Link>
            <button
              type="button"
              className="icon-button app-signout"
              onClick={signOut}
              disabled={busy}
              aria-label="Sign out"
              title="Sign out"
            >
              {busy ? <Loader2 size={17} className="spin" /> : <LogOut size={17} />}
            </button>
            <button
              type="button"
              className="icon-button mobile-menu-button"
              onClick={() => setOpen((value) => !value)}
              aria-expanded={open}
              aria-controls="app-mobile-nav"
              aria-label={open ? "Close menu" : "Open menu"}
            >
              {open ? <X size={20} /> : <Menu size={20} />}
            </button>
          </div>
        </div>
        {open && (
          <div className="mobile-nav mobile-nav--app" id="app-mobile-nav">
            {APP_LINKS.map((link) => (
              <NavLink
                key={link.to}
                to={link.to}
                end={link.end}
                className={({ isActive }) =>
                  `mobile-nav-link ${isActive ? "is-active" : ""}`
                }
              >
                <link.icon size={16} />
                {link.label}
              </NavLink>
            ))}
            <span className="mobile-nav-user">Signed in as {user?.email}</span>
            <button type="button" className="mobile-nav-link mobile-nav-button" onClick={signOut} disabled={busy}>
              <LogOut size={16} />
              Sign out
            </button>
          </div>
        )}
      </header>
      <main id="main" className="app-main">
        <Outlet />
      </main>
      <footer className="app-footer">
        <div className="shell app-footer-inner">
          <span>
            <strong>ReelIQ</strong> by Studio Horizon
          </span>
          <span>Signed in as {user?.email} · {new Date().getFullYear()}</span>
          <Link to="/">Back to overview</Link>
        </div>
      </footer>
    </div>
  );
}

/** Minimal frame for the sign-in and sign-up pages. */
export function AuthLayout() {
  return (
    <div className="site auth-site">
      <a className="skip-link" href="#main">
        Skip to content
      </a>
      <header className="auth-header">
        <div className="shell auth-header-inner">
          <Logo />
          <Link to="/" className="text-link text-link--small">
            <ArrowLeft size={14} /> Back to overview
          </Link>
        </div>
      </header>
      <main id="main" className="auth-main">
        <Outlet />
      </main>
      <footer className="auth-footer">
        <Link to="/legal/terms">Terms</Link>
        <Link to="/legal/privacy">Privacy</Link>
        <span>© {new Date().getFullYear()} Studio Horizon</span>
      </footer>
    </div>
  );
}
