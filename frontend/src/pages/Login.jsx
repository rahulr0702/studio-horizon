import { useRef, useState } from "react";
import { Link, useLocation, useNavigate } from "react-router-dom";
import { CircleAlert, Info, Loader2, LogIn } from "lucide-react";
import PasswordField from "../components/PasswordField";
import { ApiError, describeError } from "../lib/api";
import { safeNext, useAuth } from "../lib/auth";
import { focusFirstInvalid, useDocumentTitle } from "../lib/hooks";
import { validateEmail } from "../lib/validation";

function loginErrorMessage(error) {
  if (error instanceof ApiError) {
    if (error.status === 401) return "Incorrect email or password.";
    if (error.status === 422) return "Enter a valid email address and password.";
  }
  return describeError(error, "We could not sign you in. Please try again.");
}

export default function Login() {
  useDocumentTitle("Sign in");
  const { login } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  const next = safeNext(new URLSearchParams(location.search).get("next"));
  const reason = location.state?.reason;

  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [fieldErrors, setFieldErrors] = useState({});
  const [formError, setFormError] = useState(null);
  const [submitting, setSubmitting] = useState(false);
  const inFlight = useRef(false); // blocks double submits before re-render
  const formRef = useRef(null);

  const submit = async (event) => {
    event.preventDefault();
    if (inFlight.current) return;
    const errors = {
      email: validateEmail(email),
      password: password ? null : "Enter your password.",
    };
    setFieldErrors(errors);
    setFormError(null);
    if (errors.email || errors.password) {
      focusFirstInvalid(formRef);
      return;
    }

    inFlight.current = true;
    setSubmitting(true);
    try {
      await login({ email: email.trim(), password });
      navigate(next, { replace: true });
    } catch (error) {
      setFormError(loginErrorMessage(error));
      setPassword("");
    } finally {
      inFlight.current = false;
      setSubmitting(false);
    }
  };

  const signupHref = next === "/app" ? "/signup" : `/signup?next=${encodeURIComponent(next)}`;

  return (
    <div className="auth-card">
      <div className="auth-card-heading">
        <span className="eyebrow">Welcome back</span>
        <h1>Sign in to ReelIQ</h1>
        <p>Your projects and clips are private to your account.</p>
      </div>

      {reason === "expired" ? (
        <div className="inline-alert" role="status">
          <Info size={15} aria-hidden="true" /> Your session has ended. Sign in again to continue.
        </div>
      ) : null}
      {reason === "signed_out" ? (
        <div className="inline-alert" role="status">
          <Info size={15} aria-hidden="true" /> You have been signed out.
        </div>
      ) : null}

      <form ref={formRef} className="auth-form" onSubmit={submit} noValidate aria-busy={submitting}>
        <div className="field">
          <label className="field-label" htmlFor="login-email">
            Email
          </label>
          <input
            id="login-email"
            name="email"
            type="email"
            className="text-input"
            value={email}
            onChange={(event) => setEmail(event.target.value)}
            autoComplete="username"
            autoCapitalize="off"
            spellCheck={false}
            disabled={submitting}
            aria-invalid={fieldErrors.email ? "true" : undefined}
            aria-describedby={fieldErrors.email ? "login-email-error" : undefined}
            autoFocus
          />
          {fieldErrors.email ? (
            <span className="field-error" id="login-email-error">
              <CircleAlert size={13} aria-hidden="true" /> {fieldErrors.email}
            </span>
          ) : null}
        </div>

        <PasswordField
          label="Password"
          value={password}
          onChange={setPassword}
          error={fieldErrors.password}
          autoComplete="current-password"
          disabled={submitting}
        />

        {formError ? (
          <div className="inline-alert inline-alert--error" role="alert">
            <CircleAlert size={15} aria-hidden="true" /> {formError}
          </div>
        ) : null}

        <button type="submit" className="button button--primary auth-submit" disabled={submitting}>
          {submitting ? <Loader2 size={16} className="spin" aria-hidden="true" /> : <LogIn size={16} aria-hidden="true" />}
          {submitting ? "Signing in…" : "Sign in"}
        </button>
      </form>

      <p className="auth-switch">
        New to ReelIQ? <Link to={signupHref}>Create an account</Link>
      </p>
    </div>
  );
}
