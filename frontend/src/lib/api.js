export const API_BASE = "/api/v1";
// Required on every state-changing request (server-side CSRF protection, see
// api/security.py). Sent on every request so no caller can forget it.
export const CLIENT_HEADER = { "X-ReelIQ-Client": "web" };

export class ApiError extends Error {
  constructor(message, status, detail, retryAfter = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
    this.retryAfter = retryAfter;
  }
}

// ── session-expiry notification ──────────────────────────────────────────
// A 401 from a signed-in endpoint means the session cookie is gone or has
// expired. The auth provider subscribes and switches to the signed-out state.
// The failed request itself is never retried.
const unauthorizedListeners = new Set();

export function onUnauthorized(listener) {
  unauthorizedListeners.add(listener);
  return () => {
    unauthorizedListeners.delete(listener);
  };
}

// A wrong password is a 401 too, but not an expired session; /auth/me is
// interpreted by the auth provider itself.
const NO_EXPIRY_SIGNAL = ["/auth/login", "/auth/register", "/auth/me", "/auth/password"];

function signalUnauthorized(path) {
  if (NO_EXPIRY_SIGNAL.some((prefix) => path.startsWith(prefix))) return;
  unauthorizedListeners.forEach((listener) => {
    try {
      listener();
    } catch {
      /* a failing listener must not break the request path */
    }
  });
}

function parseRetryAfter(value) {
  const seconds = Number.parseInt(value ?? "", 10);
  return Number.isFinite(seconds) && seconds > 0 ? seconds : null;
}

function cleanValidationMessage(message) {
  // Pydantic prefixes custom validator errors with "Value error, ".
  return message.replace(/^Value error, /, "");
}

function extractDetail(payload, fallback) {
  if (!payload || typeof payload !== "object") return fallback;
  // Backend envelope: {"error": {"code", "message", "details"?}, "request_id"}
  const envelope = payload.error;
  if (envelope && typeof envelope === "object") {
    if (Array.isArray(envelope.details) && envelope.details.length) {
      const messages = envelope.details
        .map((item) => item?.message)
        .filter((item) => typeof item === "string" && item);
      if (messages.length) return messages.map(cleanValidationMessage).join(" ");
    }
    if (typeof envelope.message === "string" && envelope.message) return envelope.message;
  }
  if (typeof payload.detail === "string") return payload.detail;
  if (Array.isArray(payload.detail)) {
    return payload.detail
      .map((item) => item?.msg || item?.message || String(item))
      .join(" ");
  }
  if (typeof payload.message === "string") return payload.message;
  return fallback;
}

function formatWait(seconds) {
  if (seconds < 60) return `${seconds} second${seconds === 1 ? "" : "s"}`;
  const minutes = Math.ceil(seconds / 60);
  return `${minutes} minute${minutes === 1 ? "" : "s"}`;
}

/** A short user-facing explanation for a failed request. 4xx messages from the
 * server are written for users and are shown; 5xx and network failures get a
 * generic sentence so internal details never reach the screen. */
export function describeError(error, fallback = "Something went wrong. Please try again.") {
  if (!(error instanceof ApiError)) return fallback;
  const { status } = error;
  if (status === 0) return "Could not reach the ReelIQ server. Check your connection and try again.";
  if (status === 401) return "Your session has ended. Sign in to continue.";
  if (status === 403) {
    if (error.detail?.error?.code === "csrf_rejected") {
      return "The request was blocked by a security check. Reload the page and try again.";
    }
    return error.message || "You do not have permission to do that.";
  }
  if (status === 404) return "Not found. It may have been deleted, or the link is wrong.";
  if (status === 413) return error.message || "That file is larger than the upload limit.";
  if (status === 429) {
    return error.retryAfter
      ? `Too many attempts. Please wait ${formatWait(error.retryAfter)} and try again.`
      : "Too many attempts. Please wait a moment and try again.";
  }
  if (status === 503) {
    return error.retryAfter
      ? `The service is busy. Please try again in ${formatWait(error.retryAfter)}.`
      : "The service is busy. Please try again shortly.";
  }
  if (status >= 500) return fallback;
  return error.message || fallback;
}

async function request(path, options = {}) {
  const { headers: extraHeaders, ...rest } = options;
  let response;
  try {
    response = await fetch(`${API_BASE}${path}`, {
      ...rest,
      // The session is an HttpOnly cookie on this origin (also through the
      // Vite dev proxy). JavaScript never reads or stores it.
      credentials: "same-origin",
      headers: {
        Accept: "application/json",
        ...(rest.body ? { "Content-Type": "application/json" } : {}),
        ...(extraHeaders || {}),
        ...CLIENT_HEADER,
      },
    });
  } catch {
    throw new ApiError("Could not reach the ReelIQ server.", 0, null);
  }

  if (response.status === 401) signalUnauthorized(path);
  if (response.status === 204) return null;

  const contentType = response.headers.get("content-type") || "";
  const payload = contentType.includes("application/json")
    ? await response.json().catch(() => null)
    : await response.text().catch(() => "");

  if (!response.ok) {
    throw new ApiError(
      extractDetail(payload, `Request failed (${response.status})`),
      response.status,
      payload,
      parseRetryAfter(response.headers.get("retry-after")),
    );
  }
  return payload;
}

export const authApi = {
  me: () => request("/auth/me"),
  login: ({ email, password }) =>
    request("/auth/login", { method: "POST", body: JSON.stringify({ email, password }) }),
  register: ({ email, password, acceptTerms }) =>
    request("/auth/register", {
      method: "POST",
      body: JSON.stringify({ email, password, accept_terms: acceptTerms === true }),
    }),
  logout: () => request("/auth/logout", { method: "POST" }),
  usage: () => request("/me/usage"),
};

export const api = {
  capabilities: () => request("/capabilities"),
  listJobs: (params = {}) => {
    const query = new URLSearchParams();
    Object.entries(params).forEach(([key, value]) => {
      if (value !== undefined && value !== null && value !== "") {
        query.set(key, String(value));
      }
    });
    const suffix = query.toString() ? `?${query.toString()}` : "";
    return request(`/jobs${suffix}`);
  },
  getJob: (videoId) => request(`/jobs/${encodeURIComponent(videoId)}`),
  retryJob: (videoId) =>
    request(`/jobs/${encodeURIComponent(videoId)}/retry`, { method: "POST" }),
  cancelJob: (videoId) =>
    request(`/jobs/${encodeURIComponent(videoId)}`, { method: "DELETE" }),
  archiveJob: (videoId) =>
    request(`/jobs/${encodeURIComponent(videoId)}/archive`, { method: "POST" }),
  unarchiveJob: (videoId) =>
    request(`/jobs/${encodeURIComponent(videoId)}/unarchive`, { method: "POST" }),
  getTranscript: (videoId) =>
    request(`/jobs/${encodeURIComponent(videoId)}/transcript`),
  listClips: (videoId) =>
    request(`/jobs/${encodeURIComponent(videoId)}/clips`),
  getClip: (clipId) => request(`/clips/${encodeURIComponent(clipId)}`),
  updateClip: (clipId, payload) =>
    request(`/clips/${encodeURIComponent(clipId)}`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),
  renderClip: (clipId) =>
    request(`/clips/${encodeURIComponent(clipId)}/render`, { method: "POST" }),
  captionOptions: () => request("/captions/options"),
  getCaptions: (clipId) => request(`/clips/${encodeURIComponent(clipId)}/captions`),
  saveCaptions: (clipId, payload) =>
    request(`/clips/${encodeURIComponent(clipId)}/captions`, {
      method: "PUT",
      body: JSON.stringify(payload),
    }),
  resetCaptionStyle: (clipId) =>
    request(`/clips/${encodeURIComponent(clipId)}/captions/reset-style`, { method: "POST" }),
  patchCaptionStyle: (videoId, payload) =>
    request(`/jobs/${encodeURIComponent(videoId)}/caption-style`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),
  submitYoutube: (payload) =>
    request("/jobs", { method: "POST", body: JSON.stringify(payload) }),
};

export function uploadJob(file, fields, { onProgress, signal } = {}) {
  return new Promise((resolve, reject) => {
    const form = new FormData();
    form.append("file", file, file.name);
    Object.entries(fields).forEach(([key, value]) => {
      if (value !== undefined && value !== null && value !== "") {
        form.append(key, String(value));
      }
    });

    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${API_BASE}/jobs/upload`);
    xhr.withCredentials = true;
    Object.entries(CLIENT_HEADER).forEach(([key, value]) => xhr.setRequestHeader(key, value));
    xhr.responseType = "text";

    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && onProgress) {
        onProgress(Math.round((event.loaded / event.total) * 100));
      }
    };
    xhr.onerror = () =>
      reject(new ApiError("Could not reach the ReelIQ server.", 0, null));
    xhr.onabort = () => reject(new ApiError("Upload cancelled.", 0, null));
    xhr.onload = () => {
      let payload = null;
      try {
        payload = xhr.responseText ? JSON.parse(xhr.responseText) : null;
      } catch {
        payload = null;
      }
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve(payload);
      } else {
        if (xhr.status === 401) signalUnauthorized("/jobs/upload");
        reject(
          new ApiError(
            extractDetail(payload, `Upload failed (${xhr.status})`),
            xhr.status,
            payload,
            parseRetryAfter(xhr.getResponseHeader("retry-after")),
          ),
        );
      }
    };

    if (signal) {
      signal.addEventListener("abort", () => xhr.abort(), { once: true });
    }
    xhr.send(form);
  });
}

export const ACTIVE_STATUSES = new Set([
  "queued",
  "processing",
  "downloading",
  "normalizing",
  "transcribing",
  "analyzing",
  "clip_detecting",
  "rendering",
  "exporting",
  "retrying",
]);

export const STATUS_META = {
  queued: { label: "Queued", tone: "neutral" },
  processing: { label: "Processing", tone: "violet" },
  downloading: { label: "Ingesting", tone: "violet" },
  normalizing: { label: "Preparing", tone: "violet" },
  transcribing: { label: "Transcribing", tone: "violet" },
  analyzing: { label: "Analyzing", tone: "violet" },
  clip_detecting: { label: "Finding clips", tone: "violet" },
  rendering: { label: "Rendering", tone: "violet" },
  exporting: { label: "Packaging", tone: "violet" },
  completed: { label: "Ready", tone: "success" },
  failed: { label: "Failed", tone: "danger" },
  cancelled: { label: "Cancelled", tone: "neutral" },
  retrying: { label: "Retrying", tone: "warning" },
  ready: { label: "Ready", tone: "success" },
  stale: { label: "Needs re-render", tone: "warning" },
  pending: { label: "Pending", tone: "neutral" },
};

/** Plain-language queue position, or null when the job is not waiting. */
export function queueSummary(queue) {
  if (!queue || queue.state !== "waiting") return null;
  if (!queue.position) {
    // Celery workers: the job waits for a free worker; its place is not known.
    return {
      short: "waiting for a worker",
      title: "Waiting for a free worker",
      detail:
        "The previous step is done. The next one starts as soon as a worker is free; you can leave this page.",
    };
  }
  const ahead = Number(queue.ahead ?? queue.position) || 0;
  return {
    short: `#${queue.position} in queue`,
    title: queue.position === 1 ? "Next in the queue" : `Position ${queue.position} in the queue`,
    detail:
      ahead === 1
        ? "1 project is ahead of yours. Processing starts automatically; you can leave this page."
        : `${ahead} projects are ahead of yours. Processing starts automatically; you can leave this page.`,
  };
}

export function statusMeta(status) {
  return STATUS_META[status] || { label: status || "Unknown", tone: "neutral" };
}

export function isActiveStatus(status) {
  return ACTIVE_STATUSES.has(status);
}

export function formatDuration(totalSeconds) {
  if (totalSeconds === null || totalSeconds === undefined) return "—";
  const seconds = Math.max(0, Math.round(Number(totalSeconds)));
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor((seconds % 3600) / 60);
  const secs = seconds % 60;
  if (hours > 0) {
    return `${hours}:${String(minutes).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
  }
  return `${minutes}:${String(secs).padStart(2, "0")}`;
}

export function formatClipRange(start, end) {
  return `${formatDuration(start)} – ${formatDuration(end)}`;
}

/** Human-readable length of time: "1 h 5 min", "30 min 35 s", "42 s". */
export function formatSecondsLong(totalSeconds) {
  const value = Number(totalSeconds);
  if (!Number.isFinite(value) || value < 0) return "—";
  if (value < 60) return `${Number.isInteger(value) ? value : value.toFixed(1)} s`;
  const seconds = Math.round(value);
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor((seconds % 3600) / 60);
  const secs = seconds % 60;
  if (hours > 0) return minutes ? `${hours} h ${minutes} min` : `${hours} h`;
  return secs ? `${minutes} min ${secs} s` : `${minutes} min`;
}

export function formatBytes(bytes) {
  if (!bytes && bytes !== 0) return "—";
  if (bytes < 1024) return `${bytes} B`;
  const units = ["KB", "MB", "GB", "TB"];
  let value = bytes / 1024;
  let index = 0;
  while (value >= 1024 && index < units.length - 1) {
    value /= 1024;
    index += 1;
  }
  return `${value.toFixed(value >= 10 ? 0 : 1)} ${units[index]}`;
}

export function relativeTime(value) {
  if (!value) return "Just now";
  const date = new Date(value.endsWith?.("Z") || value.includes?.("+") ? value : `${value}Z`);
  if (Number.isNaN(date.getTime())) return "Recently";
  const diff = Date.now() - date.getTime();
  const minutes = Math.floor(diff / 60000);
  if (minutes < 1) return "Just now";
  if (minutes < 60) return `${minutes}m ago`;
  const hours = Math.floor(minutes / 60);
  if (hours < 24) return `${hours}h ago`;
  const days = Math.floor(hours / 24);
  if (days < 7) return `${days}d ago`;
  return date.toLocaleDateString(undefined, {
    month: "short",
    day: "numeric",
    year: date.getFullYear() !== new Date().getFullYear() ? "numeric" : undefined,
  });
}

export function displaySource(job) {
  if (!job) return "";
  if (job.source_type === "youtube") {
    try {
      return new URL(job.source_url).hostname.replace(/^www\./, "");
    } catch {
      return "YouTube";
    }
  }
  if (job.source_url) {
    return job.source_url.split(/[\\/]/).pop() || "Local upload";
  }
  return job.source_type === "upload" ? "Uploaded file" : "Local media";
}

export function mediaUrlWithVersion(url, version) {
  if (!url) return null;
  if (!version) return url;
  return `${url}${url.includes("?") ? "&" : "?"}v=${encodeURIComponent(version)}`;
}
