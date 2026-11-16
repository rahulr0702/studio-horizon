import { createContext, useContext, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../lib/api";

const CapabilitiesContext = createContext({
  capabilities: null,
  loading: true,
  error: null,
});

export function CapabilitiesProvider({ children }) {
  const [state, setState] = useState({
    capabilities: null,
    loading: true,
    error: null,
  });

  useEffect(() => {
    let cancelled = false;
    api
      .capabilities()
      .then((capabilities) => {
        if (!cancelled) setState({ capabilities, loading: false, error: null });
      })
      .catch((error) => {
        if (!cancelled) {
          setState({ capabilities: null, loading: false, error });
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const value = useMemo(() => state, [state]);
  return (
    <CapabilitiesContext.Provider value={value}>
      {children}
    </CapabilitiesContext.Provider>
  );
}

export function useCapabilities() {
  return useContext(CapabilitiesContext);
}

/** After a failed submit, move keyboard focus to the first invalid field. */
export function focusFirstInvalid(formRef) {
  window.setTimeout(() => {
    formRef.current?.querySelector('[aria-invalid="true"]')?.focus();
  }, 0);
}

export function useDocumentTitle(title) {
  useEffect(() => {
    document.title = title
      ? `${title} · ReelIQ`
      : "ReelIQ by Studio Horizon — Your videos. Smarter clips.";
  }, [title]);
}

export function useJob(
  videoId,
  { interval = 1600, enabled = true, pollKey = 0 } = {},
) {
  const [job, setJob] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const timerRef = useRef(null);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    if (!enabled || !videoId) {
      setLoading(false);
      return undefined;
    }
    // Per-run flag: a flag shared across runs stays "cancelled" after a
    // remount (StrictMode does one), leaving the page on "Loading" forever.
    let cancelled = false;
    const run = async () => {
      try {
        const next = await api.getJob(videoId);
        if (cancelled) return;
        setJob(next);
        setError(null);
        if (
          ["queued", "processing", "downloading", "normalizing", "transcribing", "analyzing", "clip_detecting", "rendering", "exporting", "retrying"].includes(
            next.status,
          ) ||
          next.queue?.state === "stopping"
        ) {
          timerRef.current = window.setTimeout(run, interval);
        }
      } catch (err) {
        if (cancelled) return;
        setError(err);
        timerRef.current = window.setTimeout(run, Math.max(interval, 3000));
      } finally {
        if (!cancelled) setLoading(false);
      }
    };
    setLoading(true);
    run();
    return () => {
      cancelled = true;
      mountedRef.current = false;
      if (timerRef.current) window.clearTimeout(timerRef.current);
    };
  }, [enabled, videoId, interval, pollKey]);

  const refresh = async () => {
    try {
      const next = await api.getJob(videoId);
      setJob(next);
      setError(null);
      return next;
    } catch (err) {
      setError(err);
      return null;
    }
  };

  return { job, setJob, loading, error, refresh };
}

export function useClips(videoId, { enabled = true, interval = 2500 } = {}) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    if (!enabled || !videoId) {
      setLoading(false);
      return undefined;
    }
    let cancelled = false;
    let timer;

    const run = async () => {
      try {
        const next = await api.listClips(videoId);
        if (cancelled) return;
        setData(next);
        setError(null);
        setLoading(false);
        const stillRendering = next.clips?.some(
          (clip) => clip.render_status === "rendering" || clip.render_status === "pending",
        );
        if (stillRendering) {
          timer = window.setTimeout(run, interval);
        }
      } catch (err) {
        if (cancelled) return;
        setError(err);
        setLoading(false);
        timer = window.setTimeout(run, 4000);
      }
    };

    run();
    return () => {
      cancelled = true;
      if (timer) window.clearTimeout(timer);
    };
  }, [videoId, enabled, interval]);

  return { data, loading, error, setData };
}

export function useClip(clipId, { interval = 1600, enabled = true, pollKey = 0 } = {}) {
  const [clip, setClip] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    if (!enabled || !clipId) {
      setLoading(false);
      return undefined;
    }
    let cancelled = false;
    let timer;

    const run = async () => {
      try {
        const next = await api.getClip(clipId);
        if (cancelled) return;
        setClip(next);
        setError(null);
        setLoading(false);
        if (next.render_status === "rendering") {
          timer = window.setTimeout(run, interval);
        }
      } catch (err) {
        if (cancelled) return;
        setError(err);
        setLoading(false);
        timer = window.setTimeout(run, 3000);
      }
    };

    run();
    return () => {
      cancelled = true;
      if (timer) window.clearTimeout(timer);
    };
  }, [clipId, interval, enabled, pollKey]);

  return { clip, setClip, loading, error };
}
