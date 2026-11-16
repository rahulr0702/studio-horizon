import { fireEvent, screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { createFakeServer } from "./fakeServer";
import { renderApp } from "./renderApp";
import { queueSummary } from "../lib/api";

const STAGES = ["acquisition", "normalization", "transcription"].map((key) => ({
  key, label: { acquisition: "Ingest media", normalization: "Prepare video", transcription: "Transcribe speech" }[key],
  status: "pending", progress: 0, started_at: null, finished_at: null, detail: null, error: null,
}));

function job(overrides = {}) {
  return {
    video_id: "job1", title: "Lecture", status: "queued", progress: 0, current_stage: "queued",
    source_type: "youtube", source_url: "https://www.youtube.com/watch?v=x", error_message: null,
    error_code: null, error_recoverable: false, was_normalized: false, duration_seconds: null,
    pipeline_duration_ms: null, file_size_bytes: null, created_at: "2026-11-13T00:26:41Z",
    updated_at: "2026-11-13T00:26:41Z", stages: STAGES, config: { clip_count: 5 }, artifact_count: 0,
    clip_count: 0, rendered_count: 0, failed_render_count: 0, thumbnail_url: null, source_media_url: null,
    transcript_url: null, download_url: null, can_cancel: true, can_retry: false, archived: false,
    queue: null, attempts: [], ...overrides,
  };
}

const json = (status, body) =>
  new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });

function serverWith(current, { retry } = {}) {
  const server = createFakeServer({ signedIn: true });
  server.override = (method, path) => {
    if (path === "/jobs/job1" && method === "GET") return json(200, current());
    if (path === "/jobs/job1/clips") return json(200, { video_id: "job1", clips: [] });
    if (path === "/jobs/job1/retry" && method === "POST") return retry();
    if (path === "/jobs" && method === "GET") return json(200, { jobs: [current()], total: 1, limit: 100, offset: 0 });
    return undefined;
  };
  return server;
}

describe("queue position", () => {
  it("summarises a waiting job honestly", () => {
    expect(queueSummary({ state: "waiting", position: 2, ahead: 2 })).toMatchObject({
      short: "#2 in queue", title: "Position 2 in the queue",
    });
    expect(queueSummary({ state: "running", position: null })).toBeNull();
    expect(queueSummary(null)).toBeNull();
  });

  it("shows the position instead of a fake 0% on the project page", async () => {
    const queue = { state: "waiting", position: 2, ahead: 2, workers: 1, running: 1, waiting: 2 };
    renderApp("/app/projects/job1", { server: serverWith(() => job({ queue })) });
    await screen.findByRole("heading", { name: "Position 2 in the queue" });
    expect(screen.getByText("Waiting in queue")).toBeTruthy();
    expect(screen.getByText(/2 projects are ahead of yours/)).toBeTruthy();
    expect(screen.queryByText("0%")).toBeNull();
  });

  it("labels waiting projects on the dashboard", async () => {
    const queue = { state: "waiting", position: 1, ahead: 1, workers: 1, running: 1, waiting: 1 };
    renderApp("/app", { server: serverWith(() => job({ queue })) });
    expect(await screen.findByText("Waiting · #1 in queue")).toBeTruthy();
  });

  // Cycle 5: under Celery a job queued for the single media worker read
  // "Rendering" for 35-50 min. The API now says "waiting"; the position is unknown.
  it("says a job is waiting for a worker when its position is unknown", async () => {
    const queue = { state: "waiting", position: null, ahead: null, workers: null, running: null, waiting: null };
    const rendering = job({ status: "rendering", progress: 75, queue });
    renderApp("/app/projects/job1", { server: serverWith(() => rendering) });
    await screen.findByRole("heading", { name: "Waiting for a free worker" });
    expect(screen.queryByText("#null")).toBeNull();
    expect(screen.getByText("75%")).toBeTruthy();
  });
});

describe("failure history and retry errors", () => {
  const failed = job({
    status: "failed", can_retry: true, can_cancel: false,
    error_message: "Ingest media failed: ffprobe returned error: moov atom not found",
    attempts: [{
      attempt: 1, ended_status: "cancelled", stage: "acquisition", stage_label: "Ingest media",
      message: null, superseded_by: "retry", ended_at: "2026-11-13T00:33:55Z",
    }],
  });

  it("keeps earlier attempts visible after a retry", async () => {
    renderApp("/app/projects/job1", {
      server: serverWith(() => failed, { retry: () => json(500, {}) }),
    });
    await screen.findByText("This project did not finish.");
    fireEvent.click(screen.getByText("Previous attempts (1)"));
    expect(screen.getByText("Attempt 1")).toBeTruthy();
    expect(screen.getByText(/cancelled during Ingest media/)).toBeTruthy();
  });

  it("shows the server's specific reason when a retry is refused", async () => {
    const reason = "The previous run is still stopping. Try again in a few seconds.";
    renderApp("/app/projects/job1", {
      server: serverWith(() => failed, {
        retry: () => json(409, { error: { code: "http_error", message: reason } }),
      }),
    });
    await screen.findByText("This project did not finish.");
    fireEvent.click(screen.getAllByRole("button", { name: /Retry/ })[0]);
    await waitFor(() => expect(screen.getByText(reason)).toBeTruthy());
    expect(screen.queryByText(/no worker is available/)).toBeNull();
  });
});

describe("retry button", () => {
  it("sends one request when clicked repeatedly and shows a busy state", async () => {
    let release;
    let calls = 0;
    const failedJob = job({ status: "failed", can_retry: true, can_cancel: false, error_message: "x" });
    const server = serverWith(() => failedJob, {
      retry: () => {
        calls += 1;
        return new Promise((resolve) => {
          release = () => resolve(json(200, job({ queue: { state: "waiting", position: 1, ahead: 1 } })));
        });
      },
    });
    renderApp("/app/projects/job1", { server });
    await screen.findByText("This project did not finish.");
    const [header, panel] = screen.getAllByRole("button", { name: /Retry/ });
    fireEvent.click(header);
    fireEvent.click(header);
    fireEvent.click(panel);
    await waitFor(() => expect(screen.getAllByRole("button", { name: /Retrying/ }).length).toBe(2));
    expect(screen.getAllByRole("button", { name: /Retrying/ }).every((b) => b.disabled)).toBe(true);
    expect(calls).toBe(1);
    release();
    await waitFor(() => expect(screen.queryByRole("button", { name: /Retrying/ })).toBeNull());
    expect(calls).toBe(1);
  });
});
