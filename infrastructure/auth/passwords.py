"""Password hashing and password policy.

Uses the standard library's ``hashlib.scrypt`` (memory-hard KDF, OpenSSL
backed), so no third-party dependency is needed.

Stored format (self-describing so parameters can be raised later)::

    scrypt$<log2 n>$<r>$<p>$<salt b64>$<hash b64>

Hashing is CPU- and memory-heavy by design (~32 MiB, tens of milliseconds).
Callers in async code must run it in a worker thread, and login endpoints
must be rate limited, otherwise hashing itself becomes a DoS vector.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import threading
import unicodedata
from dataclasses import dataclass

SCHEME = "scrypt"

from infrastructure.config import default_infra_config as _cfg

# OWASP Password Storage Cheat Sheet minimum for scrypt: N=2^17, r=8, p=1.
# That is ~128 MiB and ~0.4 s per hash on the dev machine, so concurrent
# hashing must be bounded by the caller (see MAX_CONCURRENT_HASHES).
# HORIZON_PASSWORD_HASH_LOG2_N may lower it for tests only; existing hashes
# keep verifying with their stored parameters and ``needs_rehash`` reports
# ones that are weaker than the current setting.
DEFAULT_LOG2_N = 17
LOG2_N = _cfg.PASSWORD_HASH_LOG2_N
R = 8
P = 1
SALT_BYTES = 16
KEY_BYTES = 32
# Upper bound on simultaneous hash computations per process (memory cap:
# MAX_CONCURRENT_HASHES x 128 MiB at the default cost).
MAX_CONCURRENT_HASHES = 4
_MAX_LOG2_N = 18
_MAX_R = 16
_MAX_P = 4
# Memory scrypt may use: enough for the largest accepted stored parameters.
_MAXMEM = 128 * _MAX_R * (1 << _MAX_LOG2_N) + 16 * 1024 * 1024

MIN_LENGTH = 10
MAX_LENGTH = 128

# Small built-in deny list of the most common passwords that satisfy the
# length rule. Not a substitute for a breached-password check.
_COMMON_PASSWORDS = frozenset(
    {
        "1234567890", "12345678910", "0123456789", "1234554321",
        "1111111111", "0000000000", "9876543210", "1q2w3e4r5t",
        "qwertyuiop", "asdfghjkl;", "zxcvbnm123", "q1w2e3r4t5",
        "password12", "password123", "password1234", "passw0rd123",
        "iloveyou12", "iloveyou123", "welcome123", "welcome1234",
        "letmein123", "admin12345", "administrator", "changeme123",
        "football123", "baseball123", "superman123", "princess123",
        "sunshine123", "trustno1234", "monkey12345", "dragon12345",
        "qwerty12345", "qwerty123456", "abc1234567", "abcdefghij",
        "india12345", "india@1234", "bharat1234", "cricket123",
        "sachin1234", "krishna123", "ganesh1234", "mumbai1234",
        "delhi12345", "reeliq1234", "studiohorizon", "horizon123",
    }
)


class PasswordPolicyError(ValueError):
    """The password does not meet the policy. ``str(exc)`` is user-safe."""


@dataclass(frozen=True)
class _Parsed:
    log2_n: int
    r: int
    p: int
    salt: bytes
    digest: bytes


def normalize_password(password: str) -> bytes:
    """NFKC-normalise so visually identical input hashes identically."""
    return unicodedata.normalize("NFKC", password).encode("utf-8")


def validate_password_policy(password: str, *, email: str | None = None) -> None:
    """Raise ``PasswordPolicyError`` when the password is unacceptable."""
    if not isinstance(password, str):
        raise PasswordPolicyError("Password is required.")
    normalized = unicodedata.normalize("NFKC", password)
    if len(normalized) < MIN_LENGTH:
        raise PasswordPolicyError(
            f"Password must be at least {MIN_LENGTH} characters."
        )
    if len(normalized) > MAX_LENGTH:
        raise PasswordPolicyError(
            f"Password must be at most {MAX_LENGTH} characters."
        )
    if "\x00" in normalized:
        raise PasswordPolicyError("Password contains an invalid character.")
    if len(set(normalized)) < 4:
        raise PasswordPolicyError("Password is too repetitive.")
    lowered = normalized.lower()
    if lowered in _COMMON_PASSWORDS:
        raise PasswordPolicyError(
            "This password is too common. Choose something less predictable."
        )
    if email:
        address = email.strip().lower()
        local_part = address.split("@", 1)[0]
        if lowered == address or (len(local_part) >= 4 and local_part in lowered):
            raise PasswordPolicyError(
                "Password must not contain your email address."
            )


_HASH_SLOTS = threading.BoundedSemaphore(MAX_CONCURRENT_HASHES)


def _derive(password: bytes, salt: bytes, log2_n: int, r: int, p: int) -> bytes:
    # Bound concurrent memory use: excess callers wait for a free slot.
    with _HASH_SLOTS:
        return hashlib.scrypt(
            password,
            salt=salt,
            n=1 << log2_n,
            r=r,
            p=p,
            maxmem=_MAXMEM,
            dklen=KEY_BYTES,
        )


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def hash_password(password: str) -> str:
    """Hash a password for storage. Does not apply the policy."""
    if not isinstance(password, str) or not password:
        raise ValueError("password must be a non-empty string")
    if len(password) > MAX_LENGTH * 4:
        # Hard ceiling independent of policy: bound the work per call.
        raise ValueError("password is too long")
    salt = secrets.token_bytes(SALT_BYTES)
    digest = _derive(normalize_password(password), salt, LOG2_N, R, P)
    return f"{SCHEME}${LOG2_N}${R}${P}${_b64(salt)}${_b64(digest)}"


def _parse(stored: str) -> _Parsed | None:
    if not isinstance(stored, str):
        return None
    parts = stored.split("$")
    if len(parts) != 6 or parts[0] != SCHEME:
        return None
    try:
        log2_n, r, p = int(parts[1]), int(parts[2]), int(parts[3])
        salt, digest = _unb64(parts[4]), _unb64(parts[5])
    except (ValueError, TypeError):
        return None
    if not (1 <= log2_n <= _MAX_LOG2_N and 1 <= r <= _MAX_R and 1 <= p <= _MAX_P):
        return None
    if len(salt) < 8 or len(digest) != KEY_BYTES:
        return None
    return _Parsed(log2_n, r, p, salt, digest)


def verify_password(password: str, stored: str) -> bool:
    """Constant-time check. Returns False (never raises) on bad input."""
    if not isinstance(password, str) or len(password) > MAX_LENGTH * 4:
        dummy_verify()
        return False
    parsed = _parse(stored)
    if parsed is None:
        dummy_verify()
        return False
    try:
        candidate = _derive(
            normalize_password(password), parsed.salt, parsed.log2_n, parsed.r, parsed.p
        )
    except (ValueError, MemoryError):
        return False
    return hmac.compare_digest(candidate, parsed.digest)


def needs_rehash(stored: str) -> bool:
    """True when a stored hash uses weaker-than-current parameters."""
    parsed = _parse(stored)
    if parsed is None:
        return True
    return (parsed.log2_n, parsed.r, parsed.p) != (LOG2_N, R, P)


_DUMMY_SALT = secrets.token_bytes(SALT_BYTES)


def dummy_verify() -> None:
    """Spend the same work as a real verification.

    Call when the account does not exist so response timing does not reveal
    which emails are registered.
    """
    _derive(b"reeliq-dummy-password", _DUMMY_SALT, LOG2_N, R, P)
