/**
 * In-test stand-in for the ReelIQ backend's auth, usage and list endpoints.
 * It follows the real contract (paths, status codes, the {"error": {...}}
 * envelope, 204 on logout) and records every request so tests can assert on
 * headers and credentials. Session state lives "server side" here, as a
 * boolean, mirroring the HttpOnly cookie that JavaScript cannot see.
 */
import { vi } from "vitest";
import me from "./fixtures/me.json";
import usage from "./fixtures/usage.json";

export const PASSWORD = "correct horse battery";

function json(status, body, headers = {}) {
  return new Response(body === undefined ? null : JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json", ...headers },
  });
}

function error(status, message, code = "http_error", headers = {}) {
  return json(status, { error: { code, message }, request_id: "test" }, headers);
}

export function createFakeServer({ signedIn = false, user = me, usageBody = usage } = {}) {
  const server = {
    signedIn,
    user,
    usageBody,
    usageStatus: 200,
    meStatus: null, // force a status for /auth/me (e.g. 500)
    requests: [],
    override: null, // (method, path, body) => Response | undefined
  };

  server.fetch = vi.fn(async (input, init = {}) => {
    const url = new URL(String(input), "http://localhost");
    const method = (init.method || "GET").toUpperCase();
    const headers = new Headers(init.headers || {});
    const body = init.body ? JSON.parse(init.body) : null;
    server.requests.push({ path: url.pathname + url.search, method, headers, credentials: init.credentials, body });

    const path = url.pathname.replace(/^\/api\/v1/, "");
    if (server.override) {
      const response = await server.override(method, path, body);
      if (response) return response;
    }
    if (method !== "GET" && headers.get("X-ReelIQ-Client") !== "web") {
      return error(403, "Missing X-ReelIQ-Client header.", "csrf_rejected");
    }

    if (path === "/auth/me" && method === "GET") {
      if (server.meStatus) return error(server.meStatus, "An unexpected error occurred", "internal_error");
      return server.signedIn ? json(200, server.user) : error(401, "Sign in to continue.");
    }
    if (path === "/auth/login" && method === "POST") {
      if (body.email === server.user.email && body.password === PASSWORD) {
        server.signedIn = true;
        return json(200, server.user);
      }
      return error(401, "Incorrect email or password.");
    }
    if (path === "/auth/register" && method === "POST") {
      if (body.email === "taken@example.com") {
        return error(409, "An account with this email already exists. Sign in instead.");
      }
      server.signedIn = true;
      server.user = { ...server.user, email: body.email };
      return json(201, server.user);
    }
    if (path === "/auth/logout" && method === "POST") {
      server.signedIn = false;
      return new Response(null, { status: 204 });
    }
    if (!server.signedIn && !["/capabilities", "/health"].includes(path)) {
      return error(401, "Sign in to continue.");
    }
    if (path === "/me/usage") {
      return server.usageStatus === 200
        ? json(200, server.usageBody)
        : error(server.usageStatus, "An unexpected error occurred", "internal_error");
    }
    if (path === "/jobs" && method === "GET") return json(200, { jobs: [], total: 0, limit: 100, offset: 0 });
    if (path === "/capabilities") return error(503, "unavailable in tests");
    return error(404, "Not found");
  });

  return server;
}
