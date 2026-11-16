import { useEffect, useMemo, useRef, useState } from "react";
import { Link, useParams } from "react-router-dom";
import {
  ArrowLeft,
  Captions,
  Check,
  CircleAlert,
  Download,
  Loader2,
  RotateCcw,
  Save,
  Scissors,
  Sparkles,
  TriangleAlert,
  Type,
  Wand2,
} from "lucide-react";
import {
  api,
  formatClipRange,
  formatDuration,
  mediaUrlWithVersion,
  relativeTime,
} from "../lib/api";
import { useCapabilities, useClip, useClips, useDocumentTitle, useJob } from "../lib/hooks";
import CaptionEditor from "../components/CaptionEditor";
import StatusBadge from "../components/StatusBadge";
import { useToast } from "../components/Toast";

function formatTimeInput(value) {
  return Number(value || 0).toFixed(1);
}

export default function ClipEditor() {
  const { videoId, clipId } = useParams();
  const { capabilities } = useCapabilities();
  const { job } = useJob(videoId, { enabled: Boolean(videoId), interval: 5000 });
  const [pollKey, setPollKey] = useState(0);
  const { clip, setClip, loading, error } = useClip(clipId, { pollKey });
  const { data: clipList } = useClips(videoId, { interval: 15000 });
  const clips = clipList?.clips || [];
  // Turning captions back on restores the project's creation-time style.
  const captionOnStyle = [job?.config?.caption_style, "tiktok"].find((name) => name && name !== "none");
  const { toast } = useToast();
  useDocumentTitle(clip ? `Clip ${clip.rank}` : "Clip editor");

  const [form, setForm] = useState(null);
  const [saving, setSaving] = useState(false);
  const [rendering, setRendering] = useState(false);
  const [formError, setFormError] = useState(null);
  const [dirty, setDirty] = useState(false);
  const [cropEnabled, setCropEnabled] = useState(false);
  const initializedClip = useRef(null);
  const previousStatus = useRef(null);

  useEffect(() => {
    if (!clip) return;
    if (initializedClip.current === clip.clip_id && dirty) return;
    if (initializedClip.current === clip.clip_id && clip.render_status === "rendering") return;
    const crop = clip.edits?.crop;
    initializedClip.current = clip.clip_id;
    setForm({
      start_time: formatTimeInput(clip.start_time),
      end_time: formatTimeInput(clip.end_time),
      caption_style: clip.caption_style || job?.config?.caption_style || "tiktok",
      profile: clip.profile || job?.config?.profile || "tiktok",
      crop: {
        x: Number(crop?.x ?? 0),
        y: Number(crop?.y ?? 0),
        width: Number(crop?.width ?? job?.config?.source_width ?? 1080),
        height: Number(crop?.height ?? job?.config?.source_height ?? 1920),
      },
    });
    setCropEnabled(Boolean(crop));
    setDirty(false);
  }, [clip, job, dirty]);

  useEffect(() => {
    if (!clip) return;
    if (previousStatus.current === "rendering" && clip.render_status === "ready") {
      toast("Render finished. The preview is up to date.", "success");
    }
    if (previousStatus.current === "rendering" && clip.render_status === "failed") {
      toast(clip.render_error || "The render failed.", "error");
    }
    previousStatus.current = clip.render_status;
  }, [clip, toast]);

  const sourceWidth = job?.config?.source_width;
  const sourceHeight = job?.config?.source_height;
  const jobDuration = job?.duration_seconds;

  const duration = useMemo(() => {
    if (!form) return 0;
    return Math.max(0, Number(form.end_time) - Number(form.start_time));
  }, [form]);

  const update = (key, value) => {
    setForm((current) => ({ ...current, [key]: value }));
    setDirty(true);
    setFormError(null);
  };

  const updateCrop = (key, value) => {
    setForm((current) => ({
      ...current,
      crop: { ...current.crop, [key]: value },
    }));
    setDirty(true);
  };

  const validate = () => {
    const start = Number(form.start_time);
    const end = Number(form.end_time);
    if (!Number.isFinite(start) || !Number.isFinite(end)) {
      return "Start and end times must be numbers.";
    }
    if (start < 0) return "Start time cannot be negative.";
    if (end <= start) return "End time must be after start time.";
    if (end - start < (capabilities?.min_clip_seconds || 5) - 0.01) {
      return `Clips must be at least ${capabilities?.min_clip_seconds || 5} seconds long.`;
    }
    if (end - start > (capabilities?.max_clip_seconds || 60) + 0.01) {
      return `Clips cannot be longer than ${capabilities?.max_clip_seconds || 60} seconds.`;
    }
    if (jobDuration && end > Number(jobDuration) + 0.05) {
      return "End time is beyond the source duration.";
    }
    if (cropEnabled) {
      const crop = form.crop;
      if (crop.width < 2 || crop.height < 2) return "Crop width and height must be at least 2 pixels.";
      if (sourceWidth && crop.x + crop.width > sourceWidth) return "Crop exceeds the source width.";
      if (sourceHeight && crop.y + crop.height > sourceHeight) return "Crop exceeds the source height.";
    }
    return null;
  };

  const buildPayload = () => ({
    start_time: Number(form.start_time),
    end_time: Number(form.end_time),
    caption_style: form.caption_style,
    profile: form.profile,
    ...(cropEnabled
      ? {
          crop: {
            x: Math.round(Number(form.crop.x)),
            y: Math.round(Number(form.crop.y)),
            width: Math.round(Number(form.crop.width)),
            height: Math.round(Number(form.crop.height)),
          },
        }
      : { reset_crop: true }),
  });

  const save = async ({ rerender = false } = {}) => {
    const validation = validate();
    if (validation) {
      setFormError(validation);
      return;
    }
    setSaving(true);
    setFormError(null);
    try {
      const updated = await api.updateClip(clipId, buildPayload());
      setClip(updated);
      setDirty(false);
      if (rerender) {
        setRendering(true);
        await api.renderClip(clipId);
        setClip({ ...updated, render_status: "rendering", media_url: null, download_url: null });
        setPollKey((value) => value + 1);
        toast("Re-render started. The preview will refresh when it is ready.", "info");
      } else {
        toast("Edits saved. Re-render to update the MP4.", "success");
      }
    } catch (err) {
      setFormError(err.message);
    } finally {
      setSaving(false);
      setRendering(false);
    }
  };

  if (loading && !clip) {
    return (
      <div className="shell page">
        <div className="project-loading">
          <Loader2 size={24} className="spin" />
          <span>Loading clip…</span>
        </div>
      </div>
    );
  }

  if (error && !clip) {
    return (
      <div className="shell page">
        <div className="empty-panel">
          <TriangleAlert size={28} />
          <h2>Clip not found</h2>
          <p>{error.message}</p>
          <Link to={`/app/projects/${videoId}`} className="button button--secondary">
            Back to project
          </Link>
        </div>
      </div>
    );
  }

  if (!clip || !form) return null;

  const isRendering = clip.render_status === "rendering" || rendering;
  const previewUrl = mediaUrlWithVersion(
    clip.media_url,
    clip.rendered_at || clip.updated_at,
  );
  const activeProfile = (capabilities?.profiles || []).find(
    (item) => item.name === form.profile,
  );

  return (
    <div className="shell page">
      <Link to={`/app/projects/${videoId}`} className="back-link">
        <ArrowLeft size={15} /> Back to project
      </Link>

      <div className="project-header project-header--editor">
        <div className="project-header-copy">
          <div className="project-title-row">
            <h1>Clip {clip.rank}</h1>
            <StatusBadge status={clip.render_status} pulse={isRendering} />
            {clip.has_edits ? <span className="edited-pill">Edited</span> : null}
          </div>
          <div className="project-header-meta">
            <span>{formatClipRange(clip.start_time, clip.end_time)}</span>
            <span>·</span>
            <span>{formatDuration(clip.duration_seconds)}</span>
            <span>·</span>
            <span>Score {Number(clip.engagement_score || 0).toFixed(2)}</span>
            {clip.rendered_at ? (
              <>
                <span>·</span>
                <span>Rendered {relativeTime(clip.rendered_at)}</span>
              </>
            ) : null}
          </div>
        </div>
        <div className="project-header-actions">
          {clip.download_url ? (
            <a href={clip.download_url} className="button button--secondary button--sm">
              <Download size={15} /> Download clip
            </a>
          ) : null}
          <Link to={`/app/projects/${videoId}`} className="button button--ghost button--sm">
            All clips
          </Link>
        </div>
      </div>

      <div className="editor-layout">
        <div className="editor-stage-column">
          <div className="editor-stage">
            <div
              className={`editor-video-frame ${activeProfile && activeProfile.height > activeProfile.width ? "is-vertical" : ""}`}
            >
              {previewUrl ? (
                <video
                  key={previewUrl}
                  src={previewUrl}
                  controls
                  playsInline
                  preload="metadata"
                  onLoadedMetadata={(event) => {
                    // Show the first real frame rather than an empty black box.
                    if (event.currentTarget.duration > 0.2) {
                      event.currentTarget.currentTime = 0.1;
                    }
                  }}
                />
              ) : (
                <div className="editor-video-placeholder">
                  {isRendering ? (
                    <>
                      <Loader2 size={26} className="spin" />
                      <strong>Rendering this clip</strong>
                      <span>The preview will appear when FFmpeg finishes.</span>
                    </>
                  ) : (
                    <>
                      <Scissors size={26} />
                      <strong>
                        {clip.render_status === "failed"
                          ? "The last render failed"
                          : "No current render"}
                      </strong>
                      <span>
                        {clip.render_status === "failed"
                          ? clip.render_error || "Adjust the edit and try again."
                          : "Save and re-render to produce a preview."}
                      </span>
                    </>
                  )}
                </div>
              )}
            </div>
            <div className="editor-stage-meta">
              <span>
                <Captions size={14} /> Captions are burned into the MP4
              </span>
              <span>
                {activeProfile
                  ? `${activeProfile.width}×${activeProfile.height} · ${activeProfile.fps} fps`
                  : "Format follows the job profile"}
              </span>
            </div>
          </div>

          <div className="editor-context">
            <div>
              <span className="side-panel-title">Why this clip</span>
              {clip.reasons?.length ? (
                <ul className="reason-list">
                  {clip.reasons.map((reason) => (
                    <li key={reason}>
                      <Sparkles size={13} /> {reason}
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="side-panel-note">No scoring reasons were persisted.</p>
              )}
            </div>
            <div>
              <span className="side-panel-title">Transcript excerpt</span>
              <p className="quote quote--small">
                {clip.transcript_excerpt || "No transcript excerpt is available for this clip."}
              </p>
            </div>
          </div>
        </div>

        <div className="editor-panel">
          <div className="editor-panel-heading">
            <div>
              <span className="eyebrow">Edit clip</span>
              <h2>Shape the moment</h2>
            </div>
            {dirty ? <span className="unsaved-pill">Unsaved changes</span> : null}
          </div>

          <div className="form-section form-section--tight">
            <h3>
              <Scissors size={16} /> Timing
            </h3>
            <div className="timing-grid">
              <label className="field">
                <span className="field-label">Start (seconds)</span>
                <input
                  type="number"
                  className="text-input"
                  min={0}
                  max={jobDuration ? Math.max(0, jobDuration - 1) : undefined}
                  step={0.1}
                  value={form.start_time}
                  onChange={(event) => update("start_time", event.target.value)}
                />
              </label>
              <label className="field">
                <span className="field-label">End (seconds)</span>
                <input
                  type="number"
                  className="text-input"
                  min={0}
                  max={jobDuration || undefined}
                  step={0.1}
                  value={form.end_time}
                  onChange={(event) => update("end_time", event.target.value)}
                />
              </label>
            </div>
            <div className="timing-summary">
              <span>Duration</span>
              <strong>{formatDuration(duration)}</strong>
              <span className="timing-limits">
                {capabilities
                  ? `${capabilities.min_clip_seconds}–${capabilities.max_clip_seconds}s allowed`
                  : ""}
              </span>
            </div>
            {jobDuration ? (
              <div className="timeline-track" aria-hidden="true">
                <span
                  className="timeline-selection"
                  style={{
                    left: `${Math.min(100, (Number(form.start_time) / jobDuration) * 100)}%`,
                    width: `${Math.max(0.5, Math.min(100, (duration / jobDuration) * 100))}%`,
                  }}
                />
              </div>
            ) : null}
          </div>

          <div className="form-section form-section--tight">
            <h3>
              <Type size={16} /> Captions &amp; format
            </h3>
            <label className="checkbox-field">
              <input
                type="checkbox"
                checked={form.caption_style !== "none"}
                onChange={(event) =>
                  update("caption_style", event.target.checked ? captionOnStyle : "none")
                }
              />
              <span>Burn captions into the MP4</span>
            </label>
            <p className="field-hint">
              Text, timing, position and style are edited in the caption editor below. The
              export uses exactly what the editor shows.
            </p>
            <label className="field">
              <span className="field-label">Format</span>
              <select
                className="select-input"
                value={form.profile}
                onChange={(event) => update("profile", event.target.value)}
              >
                {(capabilities?.profiles || []).map((item) => (
                  <option key={item.name} value={item.name}>
                    {item.label} · {item.width}×{item.height}
                  </option>
                ))}
              </select>
            </label>
          </div>

          <div className="form-section form-section--tight">
            <div className="section-title-row">
              <h3>
                <Wand2 size={16} /> Crop
              </h3>
              <button
                type="button"
                className="button button--ghost button--xs"
                onClick={() => {
                  setCropEnabled((value) => !value);
                  setDirty(true);
                }}
              >
                {cropEnabled ? "Use centre crop" : "Custom crop"}
              </button>
            </div>
            {cropEnabled ? (
              <>
                <p className="field-note">
                  Source-relative pixels. The default profile still scales and
                  fits the result into the export frame.
                </p>
                <div className="crop-grid">
                  {[
                    ["x", "X"],
                    ["y", "Y"],
                    ["width", "Width"],
                    ["height", "Height"],
                  ].map(([key, label]) => (
                    <label className="field" key={key}>
                      <span className="field-label">{label}</span>
                      <input
                        type="number"
                        className="text-input"
                        min={key === "x" || key === "y" ? 0 : 2}
                        max={
                          key === "width"
                            ? sourceWidth || 16384
                            : key === "height"
                              ? sourceHeight || 16384
                              : undefined
                        }
                        value={form.crop[key]}
                        onChange={(event) => updateCrop(key, event.target.value)}
                      />
                    </label>
                  ))}
                </div>
                <button
                  type="button"
                  className="text-link text-link--small"
                  onClick={() => {
                    setCropEnabled(false);
                    setDirty(true);
                  }}
                >
                  <RotateCcw size={13} /> Reset to centre crop
                </button>
              </>
            ) : (
              <p className="field-note">
                The clip uses the profile’s aspect-fill centre crop. Enable
                custom crop when the subject sits off-centre.
              </p>
            )}
          </div>

          {formError ? (
            <div className="inline-alert inline-alert--error" role="alert">
              <CircleAlert size={17} />
              <span>{formError}</span>
            </div>
          ) : null}

          {clip.render_error && !formError ? (
            <div className="inline-alert inline-alert--error" role="alert">
              <TriangleAlert size={17} />
              <span>{clip.render_error}</span>
            </div>
          ) : null}

          <div className="editor-actions">
            <button
              type="button"
              className="button button--secondary"
              onClick={() => save({ rerender: false })}
              disabled={saving || isRendering || !dirty}
            >
              {saving ? <Loader2 size={16} className="spin" /> : <Save size={16} />}
              Save changes
            </button>
            <button
              type="button"
              className="button button--primary"
              onClick={() => save({ rerender: true })}
              disabled={saving || isRendering}
            >
              {saving || isRendering ? (
                <Loader2 size={16} className="spin" />
              ) : (
                <Sparkles size={16} />
              )}
              Save &amp; re-render
            </button>
          </div>
          <p className="editor-footnote">
            Saving marks the clip stale. Re-rendering runs the real FFmpeg
            pipeline for this clip only; the rest of the project is untouched.
          </p>
        </div>
      </div>

      <CaptionEditor
        key={clip.caption_style === "none" ? "captions-off" : "captions-on"} // reload when captions are switched
        clip={clip}
        clips={clips}
        profile={activeProfile}
        onSaved={() => setClip((current) => ({ ...current, render_status: "stale" }))}
        onRender={async () => {
          try {
            setRendering(true);
            await api.renderClip(clipId);
            setClip((current) => ({ ...current, render_status: "rendering", media_url: null, download_url: null }));
            setPollKey((value) => value + 1);
            toast("Re-render started with the edited captions.", "info");
          } catch (err) {
            toast(err.message, "error");
          } finally {
            setRendering(false);
          }
        }}
      />
    </div>
  );
}
