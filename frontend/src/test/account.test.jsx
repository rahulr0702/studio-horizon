import { act, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { createFakeServer } from "./fakeServer";
import { renderApp } from "./renderApp";
import me from "./fixtures/me.json";
import usage from "./fixtures/usage.json";
import usageZero from "./fixtures/usage_zero.json";

function row(kind) {
  return document.querySelector(`tr[data-kind="${kind}"]`);
}

describe("account page", () => {
  it("shows the real account details and usage from the API response", async () => {
    renderApp("/app/account", { server: createFakeServer({ signedIn: true }) });
    await screen.findByRole("heading", { name: "Your account" });
    const profile = screen.getByRole("region", { name: "Profile" });
    expect(within(profile).getByText(me.email)).toBeTruthy();
    expect(within(profile).getByText(me.plan_name)).toBeTruthy();

    const panel = await screen.findByRole("region", { name: "Usage" });
    await within(panel).findByText("November 2026 (UTC)");
    expect(within(panel).getByText(usage.plan.key)).toBeTruthy();
    expect(panel.textContent).toContain("Plan limits are not currently enforced");

    const cells = (kind) => [...row(kind).querySelectorAll("td data")];
    // Current month vs all time, formatted for people...
    expect(cells("job_completed").map((c) => c.firstChild.textContent)).toEqual(["1 job", "2 jobs"]);
    expect(cells("source_seconds_processed").map((c) => c.firstChild.textContent)).toEqual(["30 min 35 s", "1 h 30 min"]);
    expect(cells("clip_rendered").map((c) => c.firstChild.textContent)).toEqual(["3 clips", "7 clips"]);
    expect(cells("upload_bytes").map((c) => c.firstChild.textContent)).toEqual(["5.0 MB", "1.5 GB"]);
    // ...with the exact underlying values preserved.
    expect(cells("source_seconds_processed")[0].getAttribute("value")).toBe("1834.6");
    expect(cells("upload_bytes")[1].getAttribute("value")).toBe("1610612736");
    expect(cells("upload_bytes")[1].getAttribute("title")).toBe("1610612736 byte");
    expect(cells("clip_rendered")[1].textContent).toContain("7 events");
    for (const note of usage.notes) expect(panel.textContent).toContain(note);
    expect(screen.queryByText(/No usage recorded yet/)).toBeNull();
  });

  it("shows an empty state for a new account", async () => {
    renderApp("/app/account", { server: createFakeServer({ signedIn: true, usageBody: usageZero }) });
    expect(await screen.findByText(/No usage recorded yet/)).toBeTruthy();
    expect(row("upload_bytes").textContent).toContain("0 B");
    expect(row("job_completed").textContent).toContain("0 jobs");
  });

  it("shows loading, then an error with retry when the usage API fails", async () => {
    const server = createFakeServer({ signedIn: true });
    server.usageStatus = 500;
    renderApp("/app/account", { server });
    await screen.findByRole("heading", { name: "Your account" });
    expect(screen.getByText("Loading usage…")).toBeTruthy();
    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toContain("Usage is unavailable right now");
    expect(alert.textContent).not.toContain("unexpected error occurred");
    server.usageStatus = 200;
    await act(async () => screen.getByRole("button", { name: /Try again/ }).click());
    await waitFor(() => expect(row("clip_rendered")).toBeTruthy());
  });

  it("asks only for the signed-in user's usage", async () => {
    const server = createFakeServer({ signedIn: true });
    renderApp("/app/account", { server, strict: false }); // counts requests; StrictMode doubles dev effects
    await screen.findByRole("region", { name: "Usage" });
    await waitFor(() => expect(row("job_completed")).toBeTruthy());
    const usageCalls = server.requests.filter((r) => r.path.startsWith("/api/v1/me/usage"));
    expect(usageCalls.map((r) => r.path)).toEqual(["/api/v1/me/usage"]);
    expect(usageCalls[0].credentials).toBe("same-origin");
    expect(usageCalls[0].headers.get("X-ReelIQ-Client")).toBe("web");
  });
});
