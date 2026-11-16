import { describe, expect, it, vi } from "vitest";
import { ApiError, api, authApi, describeError, formatBytes, formatSecondsLong, onUnauthorized, uploadJob } from "../lib/api";
import { safeNext } from "../lib/auth";
import { validateNewPassword } from "../lib/validation";

function respond(status, body, headers = {}) {
  return new Response(body === null ? null : JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json", ...headers },
  });
}

describe("request headers and credentials", () => {
  it("sends the CSRF client header and same-origin credentials on every request", async () => {
    const fetch = vi.fn(async () => respond(200, { ok: true }));
    vi.stubGlobal("fetch", fetch);
    await api.getJob("v1");
    await api.retryJob("v1");
    await api.updateClip("c1", { title: "x" });
    await authApi.login({ email: "a@example.com", password: "p" });
    for (const [, init] of fetch.mock.calls) {
      expect(init.credentials).toBe("same-origin");
      expect(init.headers["X-ReelIQ-Client"]).toBe("web");
    }
    expect(fetch.mock.calls[1][1].method).toBe("POST");
    expect(fetch.mock.calls[2][1].headers["Content-Type"]).toBe("application/json");
  });

  it("does not let caller headers drop the CSRF header", async () => {
    const fetch = vi.fn(async () => respond(200, {}));
    vi.stubGlobal("fetch", fetch);
    await authApi.me();
    const { headers } = fetch.mock.calls[0][1];
    expect(headers["X-ReelIQ-Client"]).toBe("web");
  });

  it("sends the CSRF header and cookies on uploads", async () => {
    const opened = [];
    class FakeXHR {
      constructor() {
        this.headers = {};
        this.upload = {};
        opened.push(this);
      }
      open(method, url) { this.method = method; this.url = url; }
      setRequestHeader(key, value) { this.headers[key] = value; }
      getResponseHeader() { return null; }
      send() {
        this.status = 201;
        this.responseText = JSON.stringify({ video_id: "v" });
        this.onload();
      }
    }
    vi.stubGlobal("XMLHttpRequest", FakeXHR);
    await uploadJob(new File(["x"], "a.mp4"), {});
    expect(opened[0].withCredentials).toBe(true);
    expect(opened[0].headers["X-ReelIQ-Client"]).toBe("web");
    expect(opened[0].url).toBe("/api/v1/jobs/upload");
  });

  it("never stores anything in browser storage", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => respond(200, { id: "u", email: "a@example.com" })));
    await authApi.login({ email: "a@example.com", password: "secret-password" });
    await authApi.me();
    expect(window.localStorage.length).toBe(0);
    expect(window.sessionStorage.length).toBe(0);
  });
});

describe("401 handling", () => {
  it("signals session expiry once and does not retry a state-changing request", async () => {
    const fetch = vi.fn(async () => respond(401, { error: { code: "http_error", message: "Sign in to continue." } }));
    vi.stubGlobal("fetch", fetch);
    const listener = vi.fn();
    const stop = onUnauthorized(listener);
    await expect(api.renderClip("c1")).rejects.toMatchObject({ status: 401 });
    expect(fetch).toHaveBeenCalledTimes(1);
    expect(listener).toHaveBeenCalledTimes(1);
    stop();
  });

  it("treats a wrong password as a failed login, not an expired session", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => respond(401, { error: { message: "Incorrect email or password." } })));
    const listener = vi.fn();
    const stop = onUnauthorized(listener);
    await expect(authApi.login({ email: "a@example.com", password: "x" })).rejects.toBeInstanceOf(ApiError);
    await expect(authApi.me()).rejects.toBeInstanceOf(ApiError);
    expect(listener).not.toHaveBeenCalled();
    stop();
  });
});

describe("error messages", () => {
  it("reads the backend error envelope", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => respond(409, { error: { code: "http_error", message: "An account with this email already exists." }, request_id: "r" })));
    await expect(authApi.register({ email: "a@example.com", password: "x", acceptTerms: true }))
      .rejects.toMatchObject({ status: 409, message: "An account with this email already exists." });
  });

  it("reads validation details and Retry-After", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => respond(422, {
      error: { code: "validation_error", message: "Request validation failed",
        details: [{ field: "body -> accept_terms", message: "Value error, You must accept the Terms and Privacy Policy.", type: "value_error" }] },
    })));
    await expect(authApi.register({ email: "a@example.com", password: "x" }))
      .rejects.toMatchObject({ message: "You must accept the Terms and Privacy Policy." });

    vi.stubGlobal("fetch", vi.fn(async () => respond(503, { error: { message: "busy" } }, { "retry-after": "2" })));
    const error = await authApi.login({ email: "a@example.com", password: "x" }).catch((e) => e);
    expect(error.retryAfter).toBe(2);
    expect(describeError(error)).toBe("The service is busy. Please try again in 2 seconds.");
  });

  it.each([
    [new ApiError("x", 0, null), /Could not reach/],
    [new ApiError("Missing header", 403, { error: { code: "csrf_rejected" } }), /security check/],
    [new ApiError("Administrator access required.", 403, null), /Administrator access required/],
    [new ApiError("Not found", 404, null), /Not found/],
    [new ApiError("File exceeds the 500 MB limit.", 413, null), /500 MB/],
    [new ApiError("x", 429, null, 5), /wait 5 seconds/],
    [new ApiError("KeyError: secret_column in /srv/app.py", 500, null), /^Something went wrong/],
    [new Error("boom"), /^Something went wrong/],
  ])("describes %s safely", (error, expected) => {
    expect(describeError(error)).toMatch(expected);
  });

  it("turns a network failure into status 0", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => { throw new TypeError("Failed to fetch"); }));
    await expect(authApi.me()).rejects.toMatchObject({ status: 0 });
  });
});

describe("safeNext", () => {
  it.each([
    ["/app/projects/abc?tab=1#c", "/app/projects/abc?tab=1#c"],
    ["/app", "/app"],
    [null, "/app"],
    ["", "/app"],
    ["https://evil.example/app", "/app"],
    ["//evil.example/app", "/app"],
    ["/\\evil.example", "/app"],
    ["/app\\..\\..\\evil", "/app"],
    ["/app/%0d%0aSet-Cookie", "/app/%0d%0aSet-Cookie"],
    ["/app/\u0000", "/app"],
    ["/login", "/app"],
    ["/signup?next=/app", "/app"],
    ["/legal/terms", "/app"],
    ["javascript:alert(1)", "/app"],
    ["/application", "/app"],
  ])("safeNext(%j) → %j", (raw, expected) => {
    expect(safeNext(raw)).toBe(expected);
  });
});

describe("password policy mirror", () => {
  it.each([
    ["short", "a@example.com", "Password must be at least 10 characters."],
    ["x".repeat(129) + "abc", "a@example.com", "Password must be at most 128 characters."],
    ["abababababab", "a@example.com", "Password is too repetitive."],
    ["asha-was-here-1", "asha@example.com", "Password must not contain your email address."],
    ["Saffron-river-42", "asha@example.com", null],
  ])("validateNewPassword(%j)", (password, email, expected) => {
    expect(validateNewPassword(password, email)).toBe(expected);
  });
});

describe("formatting keeps values honest", () => {
  it.each([
    [0, "0 s"],
    [42, "42 s"],
    [42.5, "42.5 s"],
    [60, "1 min"],
    [1834.6, "30 min 35 s"],
    [3600, "1 h"],
    [5434.6, "1 h 30 min"],
  ])("formatSecondsLong(%s) = %s", (seconds, text) => {
    expect(formatSecondsLong(seconds)).toBe(text);
  });

  it("formats bytes", () => {
    expect(formatBytes(0)).toBe("0 B");
    expect(formatBytes(5242880)).toBe("5.0 MB");
    expect(formatBytes(1610612736)).toBe("1.5 GB");
  });
});
