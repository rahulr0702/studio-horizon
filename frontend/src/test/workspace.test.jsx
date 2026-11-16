import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { createFakeServer } from "./fakeServer";
import { renderApp } from "./renderApp";

const json = (status, body) => new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });

const clip = (rank, start, end, extra = {}) => ({
  clip_id: `c${rank}`, video_id: "job1", rank, start_time: start, end_time: end, duration_seconds: end - start,
  engagement_score: 0.5, transcript_excerpt: `excerpt ${rank}`, caption_text: null, caption_style: "tiktok",
  profile: "tiktok", reasons: [`reason for clip ${rank}`], ranking_metadata: {}, edits: {}, has_edits: false,
  quality: null, render_status: "ready", render_error: null, rendered_at: null, updated_at: null,
  media_url: null, download_url: `/api/v1/clips/c${rank}/download`, ...extra,
});

function server() {
  const s = createFakeServer({ signedIn: true });
  const clips = [
    clip(2, 40, 60),
    clip(1, 0, 20, { quality: { passed: true, layout: "fill", framing: { mode: "face", reason: "face kept in frame (95% of frames; centre crop: 0%)" },
      checks: [{ name: "audio-video sync", ok: true, severity: "error", detail: "Audio and video lengths match." },
               { name: "caption safe zone", ok: false, severity: "warning", detail: "Captions sit under the platform's on-screen buttons; move them up." }] } }),
  ];
  s.override = (method, path) => {
    if (path === "/jobs/job1") return json(200, { video_id: "job1", title: "Talk", status: "completed", config: {}, stages: [], clip_count: 2, queue: null });
    if (path === "/jobs/job1/clips") return json(200, { video_id: "job1", clips });
    if (path === "/jobs/job1/transcript") return json(200, { video_id: "job1", segments: [
      { start: 2, end: 6, text: "First idea." }, { start: 45, end: 50, text: "Second idea." }, { start: 30, end: 33, text: "Between clips." }] });
    if (path.startsWith("/clips/") && path.endsWith("/captions")) return json(404, { error: { code: "not_found", message: "no captions in this test" } });
    if (path === "/captions/options") return json(200, { presets: {}, fonts: {}, safe_zones: {} });
    return undefined;
  };
  return s;
}

describe("creator workspace", () => {
  it("lists clips best-first and switches between them without leaving the page", async () => {
    const { location } = renderApp("/app/projects/job1/workspace", { server: server() });
    const gallery = await screen.findByRole("navigation", { name: "Clips" });
    const items = within(gallery).getAllByRole("button");
    expect(items[0].textContent).toMatch(/#1/);
    expect(items[0].getAttribute("aria-current")).toBe("true");
    // the key handler is (re)attached once the clip list has loaded: press until it moves
    await waitFor(() => {
      fireEvent.keyDown(window, { key: "ArrowDown" });
      expect(within(gallery).getAllByRole("button")[1].getAttribute("aria-current")).toBe("true");
    });
    expect(location().search).toBe("?clip=c2");
  });

  it("explains the clip, its quality checks and the framing decision", async () => {
    renderApp("/app/projects/job1/workspace?clip=c1", { server: server() });
    expect(within(await screen.findByRole("tabpanel")).getByText("reason for clip 1")).toBeTruthy();
    fireEvent.click(screen.getByRole("tab", { name: "Quality" }));
    expect(screen.getByText(/Captions sit under the platform/)).toBeTruthy();
    fireEvent.click(screen.getByRole("tab", { name: "Framing" }));
    expect(screen.getByText(/cropped on the face/)).toBeTruthy();
  });

  it("selects the clip that contains a transcript line, and shows lines in no clip as such", async () => {
    const { location } = renderApp("/app/projects/job1/workspace?clip=c1", { server: server() });
    fireEvent.click(await screen.findByRole("tab", { name: "Transcript" }));
    fireEvent.click(await screen.findByRole("button", { name: /Second idea/ }));
    await waitFor(() => expect(location().search).toBe("?clip=c2"));
    expect(screen.getByRole("button", { name: /Between clips/ }).disabled).toBe(true);
  });
});
