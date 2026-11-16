/**
 * The one place the frontend knows who is signed in.
 *
 * The session itself is the backend's HttpOnly cookie; this module never sees
 * or stores a token. State is derived from GET /api/v1/auth/me on load (so a
 * refresh restores the session) and kept current by:
 *   - login / register / logout responses, and
 *   - any 401 from a signed-in API call (session expired or revoked).
 */
import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";
import { Navigate, Outlet, useLocation } from "react-router-dom";
import { Loader2, RefreshCw, TriangleAlert } from "lucide-react";
import { ApiError, authApi, onUnauthorized } from "./api";

const AuthContext = createContext(null);

// status: "loading" | "authenticated" | "anonymous" | "unavailable"
// reason (when anonymous): null | "expired" | "signed_out"
const INITIAL = { status: "loading", user: null, reason: null, error: null };

export function AuthProvider({ children }) {
  const [state, setState] = useState(INITIAL);
  const generation = useRef(0); // ignores answers that arrive after a newer change

  const check = useCallback(async () => {
    const ticket = ++generation.current;
    setState((current) => ({ ...current, status: "loading", error: null }));
    try {
      const user = await authApi.me();
      if (ticket === generation.current) {
        setState({ status: "authenticated", user, reason: null, error: null });
      }
    } catch (error) {
      if (ticket !== generation.current) return;
      if (error instanceof ApiError && error.status === 401) {
        setState({ status: "anonymous", user: null, reason: null, error: null });
      } else {
        // Server unreachable or failing: do not pretend the user is signed out.
        setState({ status: "unavailable", user: null, reason: null, error });
      }
    }
  }, []);

  useEffect(() => {
    check();
  }, [check]);

  useEffect(
    () =>
      onUnauthorized(() => {
        generation.current += 1;
        setState((current) =>
          current.status === "authenticated"
            ? { status: "anonymous", user: null, reason: "expired", error: null }
            : current,
        );
      }),
    [],
  );

  const login = useCallback(async (credentials) => {
    const user = await authApi.login(credentials);
    generation.current += 1;
    setState({ status: "authenticated", user, reason: null, error: null });
    return user;
  }, []);

  const register = useCallback(async (details) => {
    const user = await authApi.register(details);
    generation.current += 1;
    setState({ status: "authenticated", user, reason: null, error: null });
    return user;
  }, []);

  const logout = useCallback(async () => {
    try {
      await authApi.logout();
    } catch (error) {
      // 401 means the session was already gone, which is the goal.
      if (!(error instanceof ApiError && error.status === 401)) throw error;
    }
    generation.current += 1;
    setState({ status: "anonymous", user: null, reason: "signed_out", error: null });
  }, []);

  const value = useMemo(
    () => ({ ...state, login, register, logout, recheck: check }),
    [state, login, register, logout, check],
  );
  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth() {
  const context = useContext(AuthContext);
  if (!context) throw new Error("useAuth must be used inside <AuthProvider>");
  return context;
}

const AUTH_PAGES = new Set(["/login", "/signup"]);
export const DEFAULT_AFTER_LOGIN = "/app";

/**
 * Only same-site paths inside the app are allowed as post-login destinations.
 * Rejects absolute and protocol-relative URLs, backslash tricks, control
 * characters and the auth pages themselves (which would loop).
 */
export function safeNext(raw) {
  if (typeof raw !== "string" || !raw || raw.length > 2048) return DEFAULT_AFTER_LOGIN;
  // eslint-disable-next-line no-control-regex
  if (!raw.startsWith("/") || raw.startsWith("//") || /[\\\u0000-\u001f\u007f]/.test(raw)) {
    return DEFAULT_AFTER_LOGIN;
  }
  let url;
  try {
    url = new URL(raw, "https://reeliq.invalid");
  } catch {
    return DEFAULT_AFTER_LOGIN;
  }
  if (url.origin !== "https://reeliq.invalid") return DEFAULT_AFTER_LOGIN;
  if (url.pathname !== "/app" && !url.pathname.startsWith("/app/")) return DEFAULT_AFTER_LOGIN;
  if (AUTH_PAGES.has(url.pathname)) return DEFAULT_AFTER_LOGIN;
  return `${url.pathname}${url.search}${url.hash}`;
}

export function loginPathFor(location) {
  const target = `${location.pathname}${location.search}${location.hash}`;
  const next = safeNext(target);
  return next === DEFAULT_AFTER_LOGIN ? "/login" : `/login?next=${encodeURIComponent(next)}`;
}

export function AuthPending({ label = "Checking your session…" }) {
  return (
    <div className="auth-pending" role="status" aria-live="polite">
      <Loader2 size={22} className="spin" aria-hidden="true" />
      <span>{label}</span>
    </div>
  );
}

function AuthUnavailable({ onRetry }) {
  return (
    <div className="auth-pending" role="alert">
      <div className="empty-panel">
        <TriangleAlert size={28} />
        <h2>Cannot reach ReelIQ</h2>
        <p>We could not confirm your session because the server did not respond.</p>
        <button type="button" className="button button--secondary" onClick={onRetry}>
          <RefreshCw size={15} /> Try again
        </button>
      </div>
    </div>
  );
}

/** Wraps every private route. Nothing private renders until /auth/me answers. */
export function RequireAuth({ children }) {
  const auth = useAuth();
  const location = useLocation();
  if (auth.status === "loading") return <AuthPending />;
  if (auth.status === "unavailable") return <AuthUnavailable onRetry={auth.recheck} />;
  if (auth.status !== "authenticated") {
    // After an explicit logout there is no "come back here" destination.
    const to = auth.reason === "signed_out" ? "/login" : loginPathFor(location);
    return <Navigate to={to} replace state={{ reason: auth.reason }} />;
  }
  return children ?? <Outlet />;
}

/** Login/signup: a signed-in visitor goes straight to their destination. */
export function PublicOnly({ children }) {
  const auth = useAuth();
  const location = useLocation();
  if (auth.status === "loading") return <AuthPending />;
  if (auth.status === "authenticated") {
    const next = new URLSearchParams(location.search).get("next");
    return <Navigate to={safeNext(next)} replace />;
  }
  return children ?? <Outlet />;
}
