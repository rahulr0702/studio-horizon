/**
 * Client-side checks that mirror the backend so users get instant feedback.
 * The backend stays authoritative: infrastructure/auth/passwords.py
 * (validate_password_policy) and infrastructure/database/users.py
 * (normalize_email). The common-password list is only checked server-side,
 * and its message is shown as returned.
 */

export const PASSWORD_MIN = 10; // passwords.MIN_LENGTH
export const PASSWORD_MAX = 128; // passwords.MAX_LENGTH
const EMAIL_MAX = 320;

// Deliberately loose: the server does the real normalisation and validation.
const EMAIL_SHAPE = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;

export function validateEmail(value) {
  const email = (value || "").trim();
  if (!email) return "Enter your email address.";
  if (email.length > EMAIL_MAX || !EMAIL_SHAPE.test(email)) return "Enter a valid email address.";
  return null;
}

/** Same rules, same order and same wording as validate_password_policy. */
export function validateNewPassword(password, email = "") {
  if (!password) return "Choose a password.";
  const normalized = password.normalize("NFKC");
  const length = [...normalized].length; // code points, like Python len()
  if (length < PASSWORD_MIN) return `Password must be at least ${PASSWORD_MIN} characters.`;
  if (length > PASSWORD_MAX) return `Password must be at most ${PASSWORD_MAX} characters.`;
  if (normalized.includes("\u0000")) return "Password contains an invalid character.";
  if (new Set(normalized).size < 4) return "Password is too repetitive.";
  const lowered = normalized.toLowerCase();
  const address = (email || "").trim().toLowerCase();
  if (address) {
    const localPart = address.split("@", 1)[0];
    if (lowered === address || (localPart.length >= 4 && lowered.includes(localPart))) {
      return "Password must not contain your email address.";
    }
  }
  return null;
}
