import { useEffect, useMemo, useRef, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import {
  ArrowLeft,
  ArrowRight,
  Captions,
  Check,
  ChevronDown,
  CircleAlert,
  Clapperboard,
  FileVideo2,
  Info,
  Loader2,
  ShieldCheck,
  Sparkles,
  UploadCloud,
  Wand2,
  X,
} from "lucide-react";
import { api, formatBytes, uploadJob } from "../lib/api";
import { useCapabilities, useDocumentTitle } from "../lib/hooks";
import { useToast } from "../components/Toast";

const PIPELINE_STAGES = [
  "Ingest media",
  "Prepare video",
  "Transcribe speech",
  "Understand content",
  "Find the best moments",
  "Render clips",
  "Package downloads",
];

function SourceTab({ active, onClick, icon: Icon, children, disabled, hint }) {
  return (
    <button
      type="button"
      role="tab"
      aria-selected={active}
      disabled={disabled}
      className={`source-tab ${active ? "is-active" : ""}`}
      onClick={onClick}
      title={hint}
    >
      <Icon size={17} />
      {children}
      {disabled && <span className="source-tab-note">Unavailable</span>}
    </button>
  );
}

function FieldLabel({ htmlFor, children, hint }) {
  return (
    <label className="field-label" htmlFor={htmlFor}>
      <span>{children}</span>
      {hint ? <span className="field-hint">{hint}</span> : null}
    </label>
  );
}

export default function NewProject() {
  useDocumentTitle("New project");
  const { capabilities } = useCapabilities();
  const navigate = useNavigate();
  const { toast } = useToast();

  const [sourceType, setSourceType] = useState("upload");
  const [file, setFile] = useState(null);
  const [dragging, setDragging] = useState(false);
  const [youtubeUrl, setYoutubeUrl] = useState("");
  const [title, setTitle] = useState("");
  const [clipCount, setClipCount] = useState(5);
  const [profile, setProfile] = useState("tiktok");
  const [captionStyle, setCaptionStyle] = useState("tiktok");
  const [direction, setDirection] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [error, setError] = useState(null);
  const fileInputRef = useRef(null);
  const abortRef = useRef(null);
  const initializedRef = useRef(false);

  useEffect(() => {
    if (!capabilities || initializedRef.current) return;
    initializedRef.current = true;
    setClipCount(capabilities.default_clip_count || 5);
    if (capabilities.profiles?.length) {
      const preferred = capabilities.profiles.find((item) => item.name === "tiktok");
      setProfile(preferred?.name || capabilities.profiles[0].name);
    }
    if (capabilities.caption_styles?.length) {
      const preferred = capabilities.caption_styles.find((item) => item.name === "tiktok");
      setCaptionStyle(preferred?.name || capabilities.caption_styles[0].name);
    }
  }, [capabilities]);

  const allowedExtensions = capabilities?.allowed_extensions || [".mp4", ".mov", ".webm", ".m4v", ".mkv"];
  const maxUploadMb = capabilities?.max_upload_size_mb || 1024;
  const maxClips = capabilities?.max_clip_count || 10;
  const youtubeAvailable = capabilities?.youtube_available ?? true;

  const profiles = capabilities?.profiles || [];
  const captionStyles = capabilities?.caption_styles || [];
  const selectedProfile = profiles.find((item) => item.name === profile);

  const fileError = useMemo(() => {
    if (!file) return null;
    const extension = `.${file.name.split(".").pop()?.toLowerCase()}`;
    if (!allowedExtensions.includes(extension)) {
      return `Unsupported file type. Use ${allowedExtensions.join(", ")}.`;
    }
    if (file.size > maxUploadMb * 1024 * 1024) {
      return `This file is larger than the ${maxUploadMb} MB upload limit.`;
    }
    return null;
  }, [file, allowedExtensions, maxUploadMb]);

  const chooseFile = (nextFile) => {
    setError(null);
    if (!nextFile) return;
    setFile(nextFile);
    if (!title) {
      setTitle(nextFile.name.replace(/\.[^.]+$/, "").replace(/[_-]+/g, " ").slice(0, 200));
    }
  };

  const handleDrop = (event) => {
    event.preventDefault();
    setDragging(false);
    const dropped = event.dataTransfer.files?.[0];
    if (dropped) chooseFile(dropped);
  };

  const submit = async (event) => {
    event.preventDefault();
    setError(null);

    if (sourceType === "upload" && !file) {
      setError("Choose a video file to upload.");
      return;
    }
    if (sourceType === "upload" && fileError) {
      setError(fileError);
      return;
    }
    if (sourceType === "youtube" && !youtubeUrl.trim()) {
      setError("Paste a YouTube URL to continue.");
      return;
    }
    if (sourceType === "youtube" && !youtubeAvailable) {
      setError("YouTube ingest is not available in this runtime. Upload a file instead.");
      return;
    }

    setSubmitting(true);
    setUploadProgress(0);
    try {
      let result;
      if (sourceType === "upload") {
        const controller = new AbortController();
        abortRef.current = controller;
        result = await uploadJob(
          file,
          {
            title: title.trim() || undefined,
            clip_count: clipCount,
            profile,
            caption_style: captionStyle,
            direction: direction.trim() || undefined,
          },
          {
            signal: controller.signal,
            onProgress: (percent) => setUploadProgress(percent),
          },
        );
      } else {
        result = await api.submitYoutube({
          source_type: "youtube",
          source_url: youtubeUrl.trim(),
          title: title.trim() || undefined,
          clip_count: clipCount,
          profile,
          caption_style: captionStyle,
          direction: direction.trim() || undefined,
        });
      }
      toast("Project created. The pipeline is starting.", "success");
      navigate(`/app/projects/${result.job_id}`);
    } catch (err) {
      setError(err.message);
      setSubmitting(false);
      abortRef.current = null;
    }
  };

  const cancelSubmission = () => {
    abortRef.current?.abort();
    abortRef.current = null;
    setSubmitting(false);
    setUploadProgress(0);
  };

  return (
    <div className="shell page">
      <Link to="/app" className="back-link">
        <ArrowLeft size={15} /> All projects
      </Link>

      <div className="page-heading page-heading--compact">
        <div>
          <span className="eyebrow">New project</span>
          <h1>Turn a recording into clips.</h1>
          <p className="page-subtitle">
            Choose a source and a few defaults. You can edit every clip after
            the first render.
          </p>
        </div>
      </div>

      <form className="new-project-grid" onSubmit={submit}>
        <div className="form-panel">
          <div className="source-tabs" role="tablist" aria-label="Video source">
            <SourceTab
              active={sourceType === "upload"}
              onClick={() => setSourceType("upload")}
              icon={UploadCloud}
            >
              Upload a file
            </SourceTab>
            <SourceTab
              active={sourceType === "youtube"}
              onClick={() => setSourceType("youtube")}
              icon={Clapperboard}
              disabled={!youtubeAvailable}
              hint={
                youtubeAvailable
                  ? "Download a public YouTube video"
                  : "YouTube ingest is unavailable in this runtime"
              }
            >
              YouTube link
            </SourceTab>
          </div>

          {sourceType === "upload" ? (
            <div className="source-panel">
              <div
                className={`dropzone ${dragging ? "is-dragging" : ""} ${file ? "has-file" : ""}`}
                onDragOver={(event) => {
                  event.preventDefault();
                  setDragging(true);
                }}
                onDragLeave={() => setDragging(false)}
                onDrop={handleDrop}
              >
                <input
                  ref={fileInputRef}
                  id="video-file"
                  type="file"
                  accept={allowedExtensions.join(",")}
                  className="sr-only"
                  onChange={(event) => chooseFile(event.target.files?.[0])}
                />
                {file ? (
                  <div className="selected-file">
                    <span className="selected-file-icon">
                      <FileVideo2 size={26} />
                    </span>
                    <div className="selected-file-copy">
                      <strong>{file.name}</strong>
                      <span>{formatBytes(file.size)} · ready to upload</span>
                    </div>
                    <button
                      type="button"
                      className="icon-button"
                      onClick={() => {
                        setFile(null);
                        if (fileInputRef.current) fileInputRef.current.value = "";
                      }}
                      aria-label="Remove selected file"
                    >
                      <X size={17} />
                    </button>
                  </div>
                ) : (
                  <div className="dropzone-empty">
                    <span className="dropzone-icon">
                      <UploadCloud size={26} />
                    </span>
                    <strong>Drop a video here, or browse</strong>
                    <span>
                      {allowedExtensions.join(", ")} · up to {maxUploadMb} MB
                    </span>
                    <button
                      type="button"
                      className="button button--secondary button--sm"
                      onClick={() => fileInputRef.current?.click()}
                    >
                      Choose file
                    </button>
                  </div>
                )}
              </div>
              {fileError ? (
                <p className="field-error">
                  <CircleAlert size={14} /> {fileError}
                </p>
              ) : (
                <p className="field-note">
                  The file is uploaded to this server before processing begins.
                  FFprobe validates the actual media, not just the extension.
                </p>
              )}
            </div>
          ) : (
            <div className="source-panel">
              <FieldLabel htmlFor="youtube-url">YouTube URL</FieldLabel>
              <input
                id="youtube-url"
                type="url"
                className="text-input"
                placeholder="https://www.youtube.com/watch?v=…"
                value={youtubeUrl}
                onChange={(event) => setYoutubeUrl(event.target.value)}
                disabled={!youtubeAvailable}
                autoComplete="off"
              />
              <p className="field-note">
                {youtubeAvailable
                  ? "Public videos only. The server downloads the source with yt-dlp, so the URL must be reachable from this machine."
                  : "This runtime is missing a required YouTube download component (yt-dlp, yt-dlp-ejs, or Node.js/Deno). Upload a local file instead."}
              </p>
            </div>
          )}

          <div className="form-section">
            <h2>Project details</h2>
            <div className="field">
              <FieldLabel htmlFor="project-title" hint="Optional">
                Title
              </FieldLabel>
              <input
                id="project-title"
                className="text-input"
                placeholder="e.g. Product launch interview"
                maxLength={200}
                value={title}
                onChange={(event) => setTitle(event.target.value)}
              />
            </div>

            <div className="field">
              <FieldLabel htmlFor="clip-count" hint={`1–${maxClips} clips`}>
                How many clips?
              </FieldLabel>
              <div className="range-field">
                <input
                  id="clip-count"
                  type="range"
                  min={1}
                  max={maxClips}
                  step={1}
                  value={clipCount}
                  onChange={(event) => setClipCount(Number(event.target.value))}
                />
                <output htmlFor="clip-count" className="range-output">
                  {clipCount}
                </output>
              </div>
              <p className="field-note">
                The detector may return fewer if the source does not contain
                enough standalone moments.
              </p>
            </div>
          </div>

          <div className="form-section">
            <h2>Format</h2>
            <div className="profile-grid" role="radiogroup" aria-label="Export profile">
              {profiles.map((item) => (
                <button
                  key={item.name}
                  type="button"
                  role="radio"
                  aria-checked={profile === item.name}
                  className={`profile-option ${profile === item.name ? "is-active" : ""}`}
                  onClick={() => setProfile(item.name)}
                >
                  <span
                    className={`profile-shape profile-shape--${item.width === item.height ? "square" : item.height > item.width ? "vertical" : "wide"}`}
                    aria-hidden="true"
                  />
                  <span className="profile-option-copy">
                    <strong>{item.label}</strong>
                    <span>
                      {item.width}×{item.height} · {item.fps} fps
                    </span>
                  </span>
                  {profile === item.name && <Check size={15} />}
                </button>
              ))}
              {profiles.length === 0 && (
                <div className="profile-option profile-option--loading">
                  <Loader2 size={16} className="spin" /> Loading formats…
                </div>
              )}
            </div>
            {selectedProfile?.description ? (
              <p className="field-note">{selectedProfile.description}</p>
            ) : null}
          </div>

          <div className="form-section">
            <h2>Captions &amp; direction</h2>
            <div className="field">
              <FieldLabel htmlFor="caption-style">Caption style</FieldLabel>
              <div className="select-wrap">
                <select
                  id="caption-style"
                  className="select-input"
                  value={captionStyle}
                  onChange={(event) => setCaptionStyle(event.target.value)}
                >
                  {captionStyles.map((item) => (
                    <option key={item.name} value={item.name}>
                      {item.label}
                    </option>
                  ))}
                </select>
                <ChevronDown size={16} aria-hidden="true" />
              </div>
              <p className="field-note">
                Captions are burned into the MP4. You can change or disable them
                per clip later.
              </p>
            </div>

            <div className="field">
              <FieldLabel htmlFor="direction" hint={`${direction.length}/500`}>
                Focus instruction
              </FieldLabel>
              <textarea
                id="direction"
                className="text-area"
                rows={3}
                maxLength={500}
                placeholder="e.g. favour practical advice and strong opening hooks"
                value={direction}
                onChange={(event) => setDirection(event.target.value)}
              />
              <p className="field-note">
                <Wand2 size={13} />{" "}
                {capabilities?.llm_configured
                  ? "A configured language model interprets this instruction."
                  : "Keyword matching only in this runtime. This is not semantic understanding; it nudges transcript-based scoring."}
              </p>
            </div>
          </div>

          {error ? (
            <div className="inline-alert inline-alert--error" role="alert">
              <CircleAlert size={17} />
              <span>{error}</span>
            </div>
          ) : null}

          <div className="form-actions">
            <Link to="/app" className="button button--ghost">
              Cancel
            </Link>
            {submitting && sourceType === "upload" ? (
              <button type="button" className="button button--secondary" onClick={cancelSubmission}>
                Stop upload
              </button>
            ) : null}
            <button type="submit" className="button button--primary" disabled={submitting}>
              {submitting ? (
                <>
                  <Loader2 size={16} className="spin" />
                  {sourceType === "upload" && uploadProgress < 100
                    ? `Uploading ${uploadProgress}%`
                    : "Starting pipeline…"}
                </>
              ) : (
                <>
                  Create project <ArrowRight size={16} />
                </>
              )}
            </button>
          </div>
          {submitting && sourceType === "upload" ? (
            <div className="upload-progress">
              <div className="upload-progress-label">
                <span>Uploading source</span>
                <span>{uploadProgress}%</span>
              </div>
              <div className="progress">
                <span className="progress-fill" style={{ width: `${uploadProgress}%` }} />
              </div>
            </div>
          ) : null}
        </div>

        <aside className="side-panel">
          <div className="side-panel-card">
            <span className="eyebrow">
              <Sparkles size={13} /> What happens next
            </span>
            <ol className="pipeline-list">
              {PIPELINE_STAGES.map((stage, index) => (
                <li key={stage}>
                  <span className="pipeline-index">{String(index + 1).padStart(2, "0")}</span>
                  <span>{stage}</span>
                </li>
              ))}
            </ol>
            <p className="side-panel-note">
              Progress is written to the project record between stages. You can
              refresh or leave the page and come back.
            </p>
          </div>

          <div className="side-panel-card side-panel-card--quiet">
            <span className="side-panel-title">
              <Captions size={16} /> Editing after render
            </span>
            <p>
              Timing, caption copy, style, size, crop, and export format are all
              editable. A change marks the clip “Needs re-render” until FFmpeg
              produces the updated file.
            </p>
          </div>

          <div className="side-panel-card side-panel-card--quiet">
            <span className="side-panel-title">
              <ShieldCheck size={16} /> Local handling
            </span>
            <p>
              Projects belong to your account and are visible only to you.
              Media is stored under the server’s configured storage directory,
              so whoever operates the server can access the files.
            </p>
            <Link to="/legal/privacy" className="text-link text-link--small">
              Privacy details <ArrowRight size={13} />
            </Link>
          </div>

          {capabilities?.notes?.length ? (
            <div className="side-panel-card side-panel-card--notes">
              <span className="side-panel-title">
                <Info size={16} /> Runtime notes
              </span>
              <ul>
                {capabilities.notes.slice(0, 4).map((note) => (
                  <li key={note}>{note}</li>
                ))}
              </ul>
            </div>
          ) : null}
        </aside>
      </form>
    </div>
  );
}
