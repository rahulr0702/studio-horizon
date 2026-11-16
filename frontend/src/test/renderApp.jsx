import { StrictMode } from "react";
import { render } from "@testing-library/react";
import { MemoryRouter, useLocation } from "react-router-dom";
import { vi } from "vitest";
import { AppProviders, AppRoutes } from "../App";
import { createFakeServer } from "./fakeServer";

let currentLocation = null;

function LocationProbe() {
  currentLocation = useLocation();
  return null;
}

/** Full app routes and providers, at `path`, against a fake backend.
 * Rendered in StrictMode like main.jsx, so effects that break on remount fail here. */
export function renderApp(path, { server = createFakeServer(), strict = true } = {}) {
  vi.stubGlobal("fetch", server.fetch);
  const app = (
    <MemoryRouter initialEntries={[path]}>
      <AppProviders>
        <LocationProbe />
        <AppRoutes />
      </AppProviders>
    </MemoryRouter>
  );
  const result = render(strict ? <StrictMode>{app}</StrictMode> : app);
  return { ...result, server, location: () => currentLocation };
}
