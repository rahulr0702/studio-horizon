"""Unit tests for infrastructure.auth.passwords."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from infrastructure.auth import passwords as pw

GOOD = "correct horse battery staple"


# ── Hashing ──────────────────────────────────────────────────────────────────
def test_hash_roundtrip_and_format():
    stored = pw.hash_password(GOOD)
    parts = stored.split("$")
    assert parts[0] == "scrypt" and len(parts) == 6
    assert int(parts[1]) == pw.LOG2_N and parts[2] == "8" and parts[3] == "1"
    assert GOOD not in stored
    assert pw.verify_password(GOOD, stored)


def test_wrong_password_rejected():
    stored = pw.hash_password(GOOD)
    assert not pw.verify_password(GOOD + "!", stored)
    assert not pw.verify_password("", stored)
    assert not pw.verify_password(GOOD.upper(), stored)


def test_salts_are_unique():
    assert pw.hash_password(GOOD) != pw.hash_password(GOOD)


def test_unicode_is_nfkc_normalised():
    composed = "café-password-1"
    decomposed = "café-password-1"
    assert pw.verify_password(decomposed, pw.hash_password(composed))


@pytest.mark.parametrize(
    "stored",
    [
        "",
        "plaintext",
        "bcrypt$12$abc",
        "scrypt$15$8$1$salt",                       # too few parts
        "scrypt$x$8$1$c2FsdHNhbHQ$aGFzaA",          # non-integer
        "scrypt$30$8$1$c2FsdHNhbHRzYWx0$" + "A" * 43,  # absurd N (DoS guard)
        "scrypt$15$99$1$c2FsdHNhbHRzYWx0$" + "A" * 43,  # absurd r
        "scrypt$15$8$1$c2FsdHNhbHRzYWx0$c2hvcnQ",   # digest wrong length
        "scrypt$15$8$1$!!!$!!!",                    # invalid base64
    ],
)
def test_malformed_or_tampered_hash_never_verifies(stored):
    assert pw.verify_password(GOOD, stored) is False


def test_verify_rejects_non_string_and_huge_input():
    stored = pw.hash_password(GOOD)
    assert pw.verify_password(None, stored) is False  # type: ignore[arg-type]
    assert pw.verify_password("x" * 10_000, stored) is False


def test_hash_rejects_empty_and_unbounded_input():
    with pytest.raises(ValueError):
        pw.hash_password("")
    with pytest.raises(ValueError):
        pw.hash_password("x" * 10_000)


def test_needs_rehash():
    assert not pw.needs_rehash(pw.hash_password(GOOD))
    weaker = pw.hash_password(GOOD).split("$")
    weaker[1] = str(pw.LOG2_N - 1)
    assert pw.needs_rehash("$".join(weaker))
    assert pw.needs_rehash("garbage")


def test_old_parameters_still_verify():
    """Raising the cost later must not lock existing users out."""
    import hashlib

    salt = b"0123456789abcdef"
    digest = hashlib.scrypt(pw.normalize_password(GOOD), salt=salt, n=1 << 14,
                            r=8, p=1, dklen=32, maxmem=64 * 1024 * 1024)
    stored = f"scrypt$14$8$1${pw._b64(salt)}${pw._b64(digest)}"
    assert pw.verify_password(GOOD, stored)


def test_dummy_verify_runs():
    pw.dummy_verify()


def test_concurrency_is_bounded():
    peak = 0
    active = 0
    lock = threading.Lock()
    real = pw.hashlib.scrypt

    def tracking(*args, **kwargs):
        nonlocal peak, active
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            return real(*args, **kwargs)
        finally:
            with lock:
                active -= 1

    pw.hashlib.scrypt = tracking
    try:
        threads = [threading.Thread(target=pw.hash_password, args=(GOOD,)) for _ in range(12)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        pw.hashlib.scrypt = real
    assert 1 <= peak <= pw.MAX_CONCURRENT_HASHES


def test_production_default_cost_is_owasp_minimum():
    """Without the test override, the configured cost is N=2^17."""
    assert pw.DEFAULT_LOG2_N == 17
    env = {k: v for k, v in os.environ.items() if k != "HORIZON_PASSWORD_HASH_LOG2_N"}
    root = Path(__file__).resolve().parents[2]
    out = subprocess.run(
        [sys.executable, "-c",
         "from infrastructure.config import default_infra_config as c;"
         "print(c.PASSWORD_HASH_LOG2_N)"],
        cwd=root, env=env, capture_output=True, text=True, timeout=60,
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().splitlines()[-1] == "17"


# ── Policy ───────────────────────────────────────────────────────────────────
@pytest.mark.parametrize(
    "candidate, fragment",
    [
        ("short1!", "at least"),
        ("x" * 129, "at most"),
        ("aaaaaaaaaaaa", "repetitive"),
        ("abababababab", "repetitive"),
        ("password123", "too common"),
        ("Password123", "too common"),
        ("cricket123", "too common"),
        ("good\x00password", "invalid character"),
    ],
)
def test_policy_rejections(candidate, fragment):
    with pytest.raises(pw.PasswordPolicyError) as exc:
        pw.validate_password_policy(candidate)
    assert fragment in str(exc.value)


def test_policy_rejects_email_derived_passwords():
    with pytest.raises(pw.PasswordPolicyError):
        pw.validate_password_policy("rahulkumar-2026", email="RahulKumar@example.com")
    with pytest.raises(pw.PasswordPolicyError):
        pw.validate_password_policy("someone@example.com", email="someone@example.com")


def test_policy_accepts_reasonable_passwords():
    pw.validate_password_policy(GOOD, email="someone@example.com")
    pw.validate_password_policy("Tr1cky-but-fine", email="ab@example.com")
    pw.validate_password_policy("नमस्ते-दुनिया-2026")


def test_policy_rejects_non_string():
    with pytest.raises(pw.PasswordPolicyError):
        pw.validate_password_policy(None)  # type: ignore[arg-type]
