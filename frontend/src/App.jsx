import { useEffect } from "react";
import { BrowserRouter, Route, Routes, useLocation } from "react-router-dom";
import { AppLayout, AuthLayout, MarketingLayout } from "./components/Layouts";
import ErrorBoundary from "./components/ErrorBoundary";
import { ToastProvider } from "./components/Toast";
import { CapabilitiesProvider } from "./lib/hooks";
import { AuthProvider, PublicOnly, RequireAuth } from "./lib/auth";
import Landing from "./pages/Landing";
import Dashboard from "./pages/Dashboard";
import NewProject from "./pages/NewProject";
import Project from "./pages/Project";
import ClipEditor from "./pages/ClipEditor";
import Workspace from "./pages/Workspace";
import Settings from "./pages/Settings";
import Account from "./pages/Account";
import Login from "./pages/Login";
import Signup from "./pages/Signup";
import Legal from "./pages/Legal";
import NotFound from "./pages/NotFound";

function ScrollManager() {
  const location = useLocation();
  useEffect(() => {
    if (location.hash) {
      const element = document.querySelector(location.hash);
      if (element) {
        element.scrollIntoView({ behavior: "smooth", block: "start" });
        return;
      }
    }
    window.scrollTo({ top: 0, behavior: "instant" });
  }, [location.pathname, location.hash]);
  return null;
}

export function AppRoutes() {
  return (
    <Routes>
      <Route element={<MarketingLayout />}>
        <Route path="/" element={<Landing />} />
        <Route path="/legal/:section" element={<Legal />} />
      </Route>
      {/* Public auth pages; a signed-in visitor is sent on to the app. */}
      <Route element={<PublicOnly />}>
        <Route element={<AuthLayout />}>
          <Route path="/login" element={<Login />} />
          <Route path="/signup" element={<Signup />} />
        </Route>
      </Route>
      {/* Every /app route (projects, clips, artifacts, account) is private.
          The guard renders nothing private until /auth/me has answered. */}
      <Route path="/app" element={<RequireAuth />}>
        <Route element={<AppLayout />}>
          <Route index element={<Dashboard />} />
          <Route path="new" element={<NewProject />} />
          <Route path="settings" element={<Settings />} />
          <Route path="account" element={<Account />} />
          <Route path="projects/:videoId" element={<Project />} />
          <Route path="projects/:videoId/clips/:clipId" element={<ClipEditor />} />
          <Route path="projects/:videoId/workspace" element={<Workspace />} />
        </Route>
      </Route>
      <Route path="*" element={<NotFound />} />
    </Routes>
  );
}

export function AppProviders({ children }) {
  return (
    <AuthProvider>
      <CapabilitiesProvider>
        <ToastProvider>{children}</ToastProvider>
      </CapabilitiesProvider>
    </AuthProvider>
  );
}

export default function App() {
  return (
    <ErrorBoundary>
      <BrowserRouter>
        <AppProviders>
          <ScrollManager />
          <AppRoutes />
        </AppProviders>
      </BrowserRouter>
    </ErrorBoundary>
  );
}
