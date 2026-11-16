import { useRef, useState } from "react";
import { Link, useLocation, useNavigate } from "react-router-dom";
import { CircleAlert, Loader2, UserPlus } from "lucide-react";
import PasswordField from "../components/PasswordField";
import { ApiError, describeError } from "../lib/api";
import { safeNext, useAuth } from "../lib/auth";
import { focusFirstInvalid, useDocumentTitle } from "../lib/hooks";
import { PASSWORD_MAX, PASSWORD_MIN, validateEmail, validateNewPassword } from "../lib/validation";

function signupError(error) {
  if (error instanceof ApiError) {
    if (error.status === 409) return { field: "email", message: "An account with this email already exists." , duplicate: true };
    if (error.status === 422) {
      // Policy/email messages from the auth service are written for users.
      const message = error.message || "Check the details and try again.";
      const field = /password/i.test(message) ? "password" : /email/i.test(message) ? "email" : null;
      return field ? { field, message } : { message };
    }
    if (error.status === 403) {
      return { message: error.detail?.error?.code === "csrf_rejected"
        ? describeError(error)
        : "Registration is currently closed." };
    }
  }
  return { message: describeError(error, "We could not create your account. Please try again.") };
}

export default function Signup() {
  useDocumentTitle("Create account");
  const { register } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  const next = safeNext(new URLSearchParams(location.search).get("next"));

  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [confirm, setConfirm] = useState("");
  const [acceptTerms, setAcceptTerms] = useState(false);
  const [fieldErrors, setFieldErrors] = useState({});
  const [formError, setFormError] = useState(null);
  const [duplicate, setDuplicate] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const inFlight = useRef(false);
  const formRef = useRef(null);

  const submit = async (event) => {
    event.preventDefault();
    if (inFlight.current) return;
    const errors = {
      email: validateEmail(email),
      password: validateNewPassword(password, email),
      confirm: !confirm
        ? "Re-enter your password."
        : confirm !== password
          ? "Passwords do not match."
          : null,
      terms: acceptTerms ? null : "Accept the Terms and Privacy Policy to continue.",
    };
    setFieldErrors(errors);
    setFormError(null);
    setDuplicate(false);
    if (Object.values(errors).some(Boolean)) {
      focusFirstInvalid(formRef);
      return;
    }

    inFlight.current = true;
    setSubmitting(true);
    try {
      await register({ email: email.trim(), password, acceptTerms });
      navigate(next, { replace: true });
    } catch (error) {
      const problem = signupError(error);
      if (problem.field) setFieldErrors((current) => ({ ...current, [problem.field]: problem.message }));
      else setFormError(problem.message);
      if (problem.field) focusFirstInvalid(formRef);
      setDuplicate(Boolean(problem.duplicate));
    } finally {
      inFlight.current = false;
      setSubmitting(false);
    }
  };

  const loginHref = next === "/app" ? "/login" : `/login?next=${encodeURIComponent(next)}`;

  return (
    <div className="auth-card">
      <div className="auth-card-heading">
        <span className="eyebrow">Get started</span>
        <h1>Create your ReelIQ account</h1>
        <p>Projects you create are visible only to you.</p>
      </div>

      <form ref={formRef} className="auth-form" onSubmit={submit} noValidate aria-busy={submitting}>
        <div className="field">
          <label className="field-label" htmlFor="signup-email">
            Email
          </label>
          <input
            id="signup-email"
            name="email"
            type="email"
            className="text-input"
            value={email}
            onChange={(event) => setEmail(event.target.value)}
            autoComplete="email"
            autoCapitalize="off"
            spellCheck={false}
            disabled={submitting}
            aria-invalid={fieldErrors.email ? "true" : undefined}
            aria-describedby={fieldErrors.email ? "signup-email-error" : undefined}
            autoFocus
          />
          {fieldErrors.email ? (
            <span className="field-error" id="signup-email-error">
              <CircleAlert size={13} aria-hidden="true" /> {fieldErrors.email}
              {duplicate ? (
                <>
                  {" "}
                  <Link to={loginHref}>Sign in instead</Link>
                </>
              ) : null}
            </span>
          ) : null}
        </div>

        <PasswordField
          label="Password"
          value={password}
          onChange={setPassword}
          error={fieldErrors.password}
          hint={`${PASSWORD_MIN}–${PASSWORD_MAX} characters. Avoid common passwords and your email address.`}
          autoComplete="new-password"
          name="new-password"
          disabled={submitting}
        />

        <PasswordField
          label="Confirm password"
          value={confirm}
          onChange={setConfirm}
          error={fieldErrors.confirm}
          autoComplete="new-password"
          name="confirm-password"
          disabled={submitting}
        />

        <div className="field">
          <label className="auth-checkbox" htmlFor="signup-terms">
            <input
              id="signup-terms"
              type="checkbox"
              checked={acceptTerms}
              onChange={(event) => setAcceptTerms(event.target.checked)}
              disabled={submitting}
              aria-invalid={fieldErrors.terms ? "true" : undefined}
              aria-describedby={fieldErrors.terms ? "signup-terms-error" : undefined}
            />
            <span>
              I accept the{" "}
              <Link to="/legal/terms" target="_blank" rel="noreferrer">
                Terms of use
              </Link>{" "}
              and{" "}
              <Link to="/legal/privacy" target="_blank" rel="noreferrer">
                Privacy policy
              </Link>
              .
            </span>
          </label>
          {fieldErrors.terms ? (
            <span className="field-error" id="signup-terms-error">
              <CircleAlert size={13} aria-hidden="true" /> {fieldErrors.terms}
            </span>
          ) : null}
        </div>

        {formError ? (
          <div className="inline-alert inline-alert--error" role="alert">
            <CircleAlert size={15} aria-hidden="true" /> {formError}
          </div>
        ) : null}

        <button type="submit" className="button button--primary auth-submit" disabled={submitting}>
          {submitting ? <Loader2 size={16} className="spin" aria-hidden="true" /> : <UserPlus size={16} aria-hidden="true" />}
          {submitting ? "Creating account…" : "Create account"}
        </button>
      </form>

      <p className="auth-switch">
        Already have an account? <Link to={loginHref}>Sign in</Link>
      </p>
    </div>
  );
}
