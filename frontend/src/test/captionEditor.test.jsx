import { fireEvent, render, screen } from "@testing-library/react";
import { StrictMode } from "react";
import { describe, expect, it, vi } from "vitest";
import fixture from "./fixtures/caption_layout.json";

const words = ["ReelIQ", "looks", "at", "transcript"];
const doc = {
  grouping: "word", clip_start: 42, clip_end: 46, duration: 4, next_id: 4,
  tokens: words.map((text, i) => ({ id: `t${i}`, text, start: i, end: i + 0.9, src: "transcript", emph: null })),
  cues: words.map((_, i) => ({ id: `c${i}`, token_ids: [`t${i}`], start: i, end: i + 0.9 })),
};

vi.mock("../lib/api", () => ({
  api: {
    captionOptions: vi.fn(async () => ({
      presets: fixture.presets, safe_zones: fixture.safe_zones,
      fonts: { Poppins: [{ weight: 400 }, { weight: 800 }], Lato: [{ weight: 400 }, { weight: 700 }, { weight: 900 }] },
    })),
    getCaptions: vi.fn(async () => ({
      clip_id: "c1", version: 0, document: structuredClone(doc), style_overrides: {}, overridden: [],
      project_style: {}, project_version: 0, profile: "tiktok", captions_enabled: true,
    })),
    saveCaptions: vi.fn(async () => { throw new Error("not under test"); }),
  },
}));

const { default: CaptionEditor } = await import("../components/CaptionEditor");
const { api } = await import("../lib/api");

describe("caption editor", () => {
  it("rejects an overlapping caption time with a message instead of crashing", async () => {
    // Found in the browser: an end time past the next word threw inside the
    // undo history and blanked the whole page.
    render(
      <StrictMode>
        <CaptionEditor clip={{ clip_id: "c1", video_id: "v1", start_time: 42, end_time: 46, profile: "tiktok" }} />
      </StrictMode>,
    );
    const ends = await screen.findAllByLabelText("Caption end (s)");
    fireEvent.change(ends[0], { target: { value: "2.5" } });
    fireEvent.blur(ends[0]);
    expect(await screen.findByText(/Keep this caption between/)).toBeTruthy();
    expect(screen.getByRole("region", { name: "Caption editor" })).toBeTruthy();
    expect(ends[0].value).toBe("0.9"); // the field shows the time that is actually kept
  });

  it("keeps a weight the new font family ships", async () => {
    render(<CaptionEditor clip={{ clip_id: "c1", video_id: "v1", start_time: 42, end_time: 46, profile: "tiktok" }} />);
    const family = await screen.findByLabelText("Font");
    fireEvent.change(family, { target: { value: "Lato" } });
    expect(screen.getByLabelText("Weight").value).toBe("700"); // karaoke's 800 -> nearest Lato weight
  });
});

describe("caption editor conflicts", () => {
  it("lets the creator keep this tab's captions after another tab saved first", async () => {
    // Found in the browser: the notice promised the edits were kept, but the
    // only button (Reload) threw them away.
    const conflict = Object.assign(new Error("changed elsewhere"), { status: 409 });
    api.saveCaptions.mockRejectedValueOnce(conflict).mockImplementation(async (_id, body) => ({
      clip_id: "c1", version: body.version + 1, document: body.document, style_overrides: body.style_overrides,
      overridden: Object.keys(body.style_overrides), project_style: {}, project_version: 0, profile: "tiktok", captions_enabled: true,
    }));
    render(<CaptionEditor clip={{ clip_id: "c1", video_id: "v1", start_time: 42, end_time: 46, profile: "tiktok" }} />);
    fireEvent.change(await screen.findByLabelText("Alignment"), { target: { value: "left" } });
    const keep = await screen.findByRole("button", { name: "Keep mine" }, { timeout: 4000 });
    api.getCaptions.mockResolvedValueOnce({ clip_id: "c1", version: 7, document: doc, style_overrides: {}, overridden: [],
      project_style: {}, project_version: 0, profile: "tiktok", captions_enabled: true });
    fireEvent.click(keep);
    await screen.findByText("All changes saved");
    const last = api.saveCaptions.mock.calls.at(-1)[1];
    expect(last.style_overrides.align).toBe("left");
    expect(last.version).toBe(7); // saved against the newer version, knowingly
  });
});

describe("error screen", () => {
  it("renders its recovery links even though it sits outside the router", async () => {
    // Found in the browser: the fallback used a router <Link> and crashed too.
    const { default: ErrorBoundary } = await import("../components/ErrorBoundary");
    const Boom = () => { throw new Error("boom"); };
    vi.spyOn(console, "error").mockImplementation(() => {});
    render(<ErrorBoundary><Boom /></ErrorBoundary>);
    expect(screen.getByRole("button", { name: "Reload page" })).toBeTruthy();
    expect(screen.getByRole("link", { name: "Dashboard" }).getAttribute("href")).toBe("/app");
  });
});
