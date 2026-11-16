import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { createFakeServer, PASSWORD } from "./fakeServer";
import { renderApp } from "./renderApp";
import me from "./fixtures/me.json";

function fillLogin(email, password) {
  fireEvent.change(screen.getByLabelText("Email"), { target: { value: email } });
  fireEvent.change(screen.getByLabelText("Password"), { target: { value: password } });
}

function expectNoBrowserStorage() {
  expect(window.localStorage.length).toBe(0);
  expect(window.sessionStorage.length).toBe(0);
  expect(document.cookie).toBe("");
}

describe("route protection", () => {
  it("redirects a signed-out visitor from a private page to login, keeping the destination", async () => {
    const { location, server } = renderApp("/app/projects/abc123?tab=clips");
    await screen.findByRole("heading", { name: "Sign in to ReelIQ" });
    expect(location().pathname).toBe("/login");
    expect(new URLSearchParams(location().search).get("next")).toBe("/app/projects/abc123?tab=clips");
    // The private page never asked for project data.
    expect(server.requests.some((r) => r.path.startsWith("/api/v1/jobs"))).toBe(false);
  });

  it("shows only a loading state while the session is being checked", async () => {
    let release;
    const server = createFakeServer({ signedIn: true });
    const realFetch = server.fetch.getMockImplementation();
    server.fetch.mockImplementation((input, init) =>
      String(input).endsWith("/auth/me")
        ? new Promise((resolve) => {
            release = () => resolve(realFetch(input, init));
          })
        : realFetch(input, init),
    );
    renderApp("/app/account", { server });
    expect((screen.getByRole("status")).textContent).toContain("Checking your session");
    expect(screen.queryByText(me.email)).toBeNull();
    expect(screen.queryByRole("heading", { name: "Your account" })).toBeNull();
    await act(async () => release());
    await screen.findByRole("heading", { name: "Your account" });
  });

  it("lets a signed-in user open private routes", async () => {
    const { location } = renderApp("/app", { server: createFakeServer({ signedIn: true }) });
    await waitFor(() => expect(screen.getAllByText(me.email).length).toBeGreaterThan(0));
    expect(location().pathname).toBe("/app");
  });

  it("sends a signed-in user away from login and signup without a loop", async () => {
    const server = createFakeServer({ signedIn: true });
    const { location } = renderApp("/login?next=%2Fapp%2Faccount", { server, strict: false }  /* counts requests; StrictMode doubles dev effects */);
    await screen.findByRole("heading", { name: "Your account" });
    expect(location().pathname).toBe("/app/account");
    const meCalls = server.requests.filter((r) => r.path === "/api/v1/auth/me");
    expect(meCalls).toHaveLength(1);
  });

  it("keeps login and signup reachable when signed out", async () => {
    renderApp("/signup");
    await screen.findByRole("heading", { name: "Create your ReelIQ account" });
  });

  it("shows a retry screen, not the login page, when the server is unreachable", async () => {
    const server = createFakeServer();
    server.meStatus = 500;
    const { location } = renderApp("/app", { server });
    await screen.findByRole("heading", { name: "Cannot reach ReelIQ" });
    expect(location().pathname).toBe("/app");
    server.meStatus = null;
    server.signedIn = true;
    fireEvent.click(screen.getByRole("button", { name: /try again/i }));
    await waitFor(() => expect(screen.getAllByText(me.email).length).toBeGreaterThan(0));
  });
});

describe("login", () => {
  it("signs in and returns to the originally requested page", async () => {
    const { location, server } = renderApp("/app/account");
    await screen.findByRole("heading", { name: "Sign in to ReelIQ" });
    fillLogin(me.email, PASSWORD);
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
    await screen.findByRole("heading", { name: "Your account" });
    expect(location().pathname).toBe("/app/account");
    const login = server.requests.find((r) => r.path === "/api/v1/auth/login");
    expect(login.body).toEqual({ email: me.email, password: PASSWORD });
    expectNoBrowserStorage();
  });

  it("shows a clear message for wrong credentials and clears the password", async () => {
    renderApp("/login");
    await screen.findByRole("heading", { name: "Sign in to ReelIQ" });
    fillLogin(me.email, "wrong password here");
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
    expect((await screen.findByRole("alert")).textContent).toContain("Incorrect email or password.");
    expect(screen.getByLabelText("Password").value).toBe("");
  });

  it("validates fields before calling the server", async () => {
    const { server } = renderApp("/login");
    await screen.findByRole("heading", { name: "Sign in to ReelIQ" });
    fillLogin("not-an-email", "");
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
    expect(await screen.findByText("Enter a valid email address.")).toBeTruthy();
    expect(screen.getByText("Enter your password.")).toBeTruthy();
    expect(server.requests.some((r) => r.path === "/api/v1/auth/login")).toBe(false);
  });

  it("explains rate limiting using Retry-After and hides server errors", async () => {
    const server = createFakeServer();
    let answer = "429";
    server.override = (method, path) => {
      if (path !== "/auth/login") return undefined;
      return answer === "429"
        ? new Response(JSON.stringify({ error: { code: "http_error", message: "Too many attempts." } }),
            { status: 429, headers: { "content-type": "application/json", "retry-after": "90" } })
        : new Response(JSON.stringify({ error: { code: "internal_error", message: "Traceback: secret.py line 3" } }),
            { status: 500, headers: { "content-type": "application/json" } });
    };
    renderApp("/login", { server });
    await screen.findByRole("heading", { name: "Sign in to ReelIQ" });
    fillLogin(me.email, PASSWORD);
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
    expect((await screen.findByRole("alert")).textContent).toContain("Please wait 2 minutes");
    answer = "500";
    fillLogin(me.email, PASSWORD);
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
    await waitFor(() => expect((screen.getByRole("alert")).textContent).toContain("We could not sign you in"));
    expect(screen.queryByText(/Traceback/)).toBeNull();
  });

  it("ignores duplicate submits while a sign-in is in flight", async () => {
    const server = createFakeServer();
    let release;
    server.override = (method, path) =>
      path === "/auth/login"
        ? new Promise((resolve) => {
            release = () => {
              server.signedIn = true;
              resolve(new Response(JSON.stringify(me), { status: 200, headers: { "content-type": "application/json" } }));
            };
          })
        : undefined;
    renderApp("/login", { server });
    await screen.findByRole("heading", { name: "Sign in to ReelIQ" });
    fillLogin(me.email, PASSWORD);
    const form = screen.getByRole("button", { name: "Sign in" }).closest("form");
    fireEvent.submit(form);
    fireEvent.submit(form);
    fireEvent.submit(form);
    expect(screen.getByRole("button", { name: /Signing in/ }).disabled).toBe(true);
    await act(async () => release());
    expect(server.requests.filter((r) => r.path === "/api/v1/auth/login")).toHaveLength(1);
  });

  it("refuses to redirect off-site after login", async () => {
    const { location } = renderApp("/login?next=%2F%2Fevil.example%2Fapp");
    await screen.findByRole("heading", { name: "Sign in to ReelIQ" });
    fillLogin(me.email, PASSWORD);
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
    await waitFor(() => expect(location().pathname).toBe("/app"));
  });
});

describe("signup", () => {
  function fillSignup({ email = "new.person@example.com", password = "Saffron-river-42", confirm = password, terms = true } = {}) {
    fireEvent.change(screen.getByLabelText("Email"), { target: { value: email } });
    fireEvent.change(screen.getByLabelText("Password"), { target: { value: password } });
    fireEvent.change(screen.getByLabelText("Confirm password"), { target: { value: confirm } });
    if (terms) fireEvent.click(screen.getByRole("checkbox"));
  }

  it("creates the account, signs in and lands in the app", async () => {
    const { location, server } = renderApp("/signup");
    await screen.findByRole("heading", { name: "Create your ReelIQ account" });
    fillSignup();
    fireEvent.click(screen.getByRole("button", { name: "Create account" }));
    await waitFor(() => expect(location().pathname).toBe("/app"));
    const call = server.requests.find((r) => r.path === "/api/v1/auth/register");
    // Only the contract fields: never plan, admin or anything else.
    expect(call.body).toEqual({ email: "new.person@example.com", password: "Saffron-river-42", accept_terms: true });
    expectNoBrowserStorage();
  });

  it.each([
    [{ password: "short" }, "Password must be at least 10 characters."],
    [{ password: "aaaaaaaaaaaa" }, "Password is too repetitive."],
    [{ password: "new.person-2026!" }, "Password must not contain your email address."],
    [{ confirm: "Saffron-river-43" }, "Passwords do not match."],
    [{ terms: false }, "Accept the Terms and Privacy Policy to continue."],
    [{ email: "nope" }, "Enter a valid email address."],
  ])("rejects %o before calling the server", async (overrides, message) => {
    const { server } = renderApp("/signup");
    await screen.findByRole("heading", { name: "Create your ReelIQ account" });
    fillSignup(overrides);
    fireEvent.click(screen.getByRole("button", { name: "Create account" }));
    expect(await screen.findByText(message)).toBeTruthy();
    expect(server.requests.some((r) => r.path === "/api/v1/auth/register")).toBe(false);
  });

  it("handles a duplicate email with a sign-in link", async () => {
    renderApp("/signup");
    await screen.findByRole("heading", { name: "Create your ReelIQ account" });
    fillSignup({ email: "taken@example.com" });
    fireEvent.click(screen.getByRole("button", { name: "Create account" }));
    expect(await screen.findByText("An account with this email already exists.")).toBeTruthy();
    expect(screen.getByRole("link", { name: "Sign in instead" })).toBeTruthy();
  });

  it("shows the server's password-policy message (e.g. common passwords)", async () => {
    const server = createFakeServer();
    server.override = (method, path) =>
      path === "/auth/register"
        ? new Response(JSON.stringify({ error: { code: "http_error", message: "This password is too common. Choose something less predictable." } }),
            { status: 422, headers: { "content-type": "application/json" } })
        : undefined;
    renderApp("/signup", { server });
    await screen.findByRole("heading", { name: "Create your ReelIQ account" });
    fillSignup();
    fireEvent.click(screen.getByRole("button", { name: "Create account" }));
    expect(await screen.findByText("This password is too common. Choose something less predictable.")).toBeTruthy();
  });

  it("handles registration rate limiting", async () => {
    const server = createFakeServer();
    server.override = (method, path) =>
      path === "/auth/register"
        ? new Response(JSON.stringify({ error: { code: "http_error", message: "Too many attempts." } }),
            { status: 429, headers: { "content-type": "application/json", "retry-after": "30" } })
        : undefined;
    renderApp("/signup", { server });
    await screen.findByRole("heading", { name: "Create your ReelIQ account" });
    fillSignup();
    fireEvent.click(screen.getByRole("button", { name: "Create account" }));
    expect((await screen.findByRole("alert")).textContent).toContain("Please wait 30 seconds");
  });
});

describe("sessions", () => {
  it("restores an existing session after a refresh", async () => {
    const server = createFakeServer({ signedIn: true });
    const first = renderApp("/app/account", { server });
    await screen.findByRole("heading", { name: "Your account" });
    first.unmount(); // a full page reload: all frontend state is gone
    renderApp("/app/account", { server });
    await screen.findByRole("heading", { name: "Your account" });
    expect(screen.getByText(me.email, { selector: ".account-email" })).toBeTruthy();
    expectNoBrowserStorage();
  });

  it("sends the user to login when the session expires mid-use, then back", async () => {
    const server = createFakeServer({ signedIn: true });
    const { location } = renderApp("/app/account", { server });
    await screen.findByRole("heading", { name: "Your account" });
    server.signedIn = false; // expired / revoked on the server
    fireEvent.click(screen.getByRole("button", { name: /Refresh/ }));
    await screen.findByRole("heading", { name: "Sign in to ReelIQ" });
    expect(screen.getByText(/Your session has ended/)).toBeTruthy();
    expect(new URLSearchParams(location().search).get("next")).toBe("/app/account");
    expect(screen.queryByText(me.email)).toBeNull();
    fillLogin(me.email, PASSWORD);
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
    await screen.findByRole("heading", { name: "Your account" });
  });

  it("logout clears the signed-in state immediately", async () => {
    const server = createFakeServer({ signedIn: true });
    const { location } = renderApp("/app/account", { server });
    await screen.findByRole("heading", { name: "Your account" });
    const profile = screen.getByRole("region", { name: "Profile" });
    fireEvent.click(within(profile).getByRole("button", { name: "Sign out" }));
    await screen.findByText("You have been signed out.");
    expect(location().pathname).toBe("/login");
    expect(location().search).toBe("");
    expect(screen.queryByText(me.email)).toBeNull();
    const logout = server.requests.find((r) => r.path === "/api/v1/auth/logout");
    expect(logout.method).toBe("POST");
    expect(logout.headers.get("X-ReelIQ-Client")).toBe("web");
    // Private pages are closed again.
    expect(server.signedIn).toBe(false);
  });
});
