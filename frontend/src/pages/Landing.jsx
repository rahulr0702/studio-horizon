import { Link } from "react-router-dom";
import {
  ArrowRight,
  ArrowUpRight,
  Captions,
  Check,
  CirclePlay,
  Clock3,
  Cpu,
  Crop,
  FileVideo2,
  Gauge,
  HardDrive,
  Layers,
  Scissors,
  ShieldCheck,
  Sparkles,
  Upload,
  Wand2,
} from "lucide-react";
import { useCapabilities, useDocumentTitle } from "../lib/hooks";
import { formatBytes } from "../lib/api";

const STEPS = [
  {
    number: "01",
    title: "Bring the long version",
    body: "Upload an MP4, MOV, WebM, or point ReelIQ at a YouTube link when the optional downloader is available.",
    icon: Upload,
  },
  {
    number: "02",
    title: "Let the transcript lead",
    body: "Whisper transcribes the audio, then the pipeline scores hooks, payoffs, pacing, and standalone moments.",
    icon: Wand2,
  },
  {
    number: "03",
    title: "Shape the short version",
    body: "Adjust timing, captions, crop, format, and caption placement. Every edit is saved to the project.",
    icon: Scissors,
  },
  {
    number: "04",
    title: "Export real files",
    body: "FFmpeg renders vertical, square, or landscape MP4s. Preview them in the browser or download a ZIP.",
    icon: FileVideo2,
  },
];

const FEATURES = [
  {
    icon: Captions,
    title: "Captions that belong in the frame",
    body: "Burned-in captions with multiple implemented styles, adjustable size, and vertical offset. Turn them off per clip when you want a clean plate.",
  },
  {
    icon: Crop,
    title: "Aspect-fill, not letterbox",
    body: "Clips are scaled and centre-cropped to the selected format. Custom source-relative crops are available when the subject is off-centre.",
  },
  {
    icon: Layers,
    title: "Edits are persisted, not decorative",
    body: "Timing, caption copy, style, crop, and format changes mark the clip stale and drive the actual re-render.",
  },
  {
    icon: HardDrive,
    title: "Local by default",
    body: "In local task mode, media, SQLite state, and rendered MP4s stay on this machine. No cloud account or upload queue is involved.",
  },
];

function HeroConsole() {
  return (
    <div className="hero-console" aria-label="ReelIQ interface preview">
      <div className="console-topbar">
        <div className="console-dots" aria-hidden="true">
          <span />
          <span />
          <span />
        </div>
        <span className="console-title">ReelIQ / Product launch interview</span>
        <span className="console-chip">Processing</span>
      </div>
      <div className="console-body">
        <aside className="console-rail" aria-hidden="true">
          <span className="console-rail-item is-active" />
          <span className="console-rail-item" />
          <span className="console-rail-item" />
          <span className="console-rail-item" />
        </aside>
        <div className="console-main">
          <div className="console-wave">
            <div className="console-wave-meta">
              <span>Transcript-led detection</span>
              <span>7 stages</span>
            </div>
            <div className="waveform" aria-hidden="true">
              {Array.from({ length: 46 }).map((_, index) => (
                <span
                  key={index}
                  style={{
                    height: `${18 + ((index * 37) % 62)}%`,
                    opacity: 0.35 + ((index * 13) % 55) / 100,
                  }}
                />
              ))}
            </div>
            <div className="console-timeline" aria-hidden="true">
              <span className="timeline-clip timeline-clip--a" />
              <span className="timeline-clip timeline-clip--b" />
              <span className="timeline-clip timeline-clip--c" />
            </div>
          </div>
          <div className="console-grid">
            {[
              { label: "Strong opening", meta: "0:12 – 0:47", tone: "violet" },
              { label: "The turning point", meta: "3:04 – 3:41", tone: "blue" },
              { label: "A clean payoff", meta: "8:18 – 8:52", tone: "amber" },
            ].map((clip) => (
              <div className="console-clip" key={clip.label}>
                <div className={`console-thumb console-thumb--${clip.tone}`}>
                  <CirclePlay size={22} />
                </div>
                <div className="console-clip-copy">
                  <strong>{clip.label}</strong>
                  <span>{clip.meta}</span>
                </div>
                <span className="console-clip-badge">Ready</span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}

export default function Landing() {
  useDocumentTitle(null);
  const { capabilities } = useCapabilities();

  return (
    <>
      <section className="hero">
        <div className="hero-glow" aria-hidden="true" />
        <div className="shell hero-grid">
          <div className="hero-copy">
            <span className="eyebrow">
              <Sparkles size={14} />
              Video repurposing, without the busywork
            </span>
            <h1>
              Your videos.
              <br />
              <span className="gradient-text">Smarter clips.</span>
            </h1>
            <p className="hero-lede">
              ReelIQ turns long recordings into short, editable clips. Upload a
              file, let the transcript surface the strongest moments, then shape
              and export real MP4s — all from one focused workspace.
            </p>
            <div className="hero-actions">
              <Link to="/app/new" className="button button--primary button--lg">
                Start a project
                <ArrowRight size={18} />
              </Link>
              <Link to="/app" className="button button--secondary button--lg">
                Open dashboard
              </Link>
            </div>
            <ul className="hero-points" aria-label="Product characteristics">
              <li>
                <Check size={14} /> Private accounts
              </li>
              <li>
                <Check size={14} /> Real FFmpeg renders
              </li>
              <li>
                <Check size={14} /> Local-first storage
              </li>
            </ul>
          </div>
          <div className="hero-visual">
            <HeroConsole />
            <div className="hero-float hero-float--one">
              <Captions size={15} />
              <span>Captions burned in</span>
            </div>
            <div className="hero-float hero-float--two">
              <Gauge size={15} />
              <span>Real stage progress</span>
            </div>
          </div>
        </div>
        <div className="shell stack-strip">
          <span className="stack-label">Built on a working pipeline</span>
          <div className="stack-items">
            <span>FFmpeg</span>
            <span>faster-whisper</span>
            <span>FastAPI</span>
            <span>SQLite / PostgreSQL</span>
            <span>React</span>
          </div>
        </div>
      </section>

      <section className="section" id="how-it-works">
        <div className="shell">
          <div className="section-heading section-heading--split">
            <div>
              <span className="eyebrow">How it works</span>
              <h2>From a full recording to a focused cut.</h2>
            </div>
            <p>
              Four steps, one persisted project. The pipeline runs the same
              stages whether you launch it locally or through the Celery stack.
            </p>
          </div>
          <ol className="step-grid">
            {STEPS.map((step) => (
              <li className="step-card" key={step.number}>
                <div className="step-top">
                  <span className="step-number">{step.number}</span>
                  <step.icon size={19} />
                </div>
                <h3>{step.title}</h3>
                <p>{step.body}</p>
              </li>
            ))}
          </ol>
        </div>
      </section>

      <section className="section section--feature">
        <div className="shell feature-grid">
          <div className="feature-copy">
            <span className="eyebrow">The workspace</span>
            <h2>Make the cut you meant to make.</h2>
            <p className="section-lede">
              ReelIQ does not hide the edit behind a single “generate” button.
              You get a reviewable set of clips, a real editor, and a render
              status that tells you what is ready and what changed.
            </p>
            <ul className="check-list">
              <li>
                <Check size={16} />
                Edit timing with the source duration enforced by the API.
              </li>
              <li>
                <Check size={16} />
                Change caption copy, style, size, and vertical placement.
              </li>
              <li>
                <Check size={16} />
                Switch between vertical, square, and landscape profiles.
              </li>
              <li>
                <Check size={16} />
                Re-render one clip without disturbing the rest of the project.
              </li>
            </ul>
            <Link to="/app/new" className="text-link">
              Try the workflow <ArrowRight size={15} />
            </Link>
          </div>
          <div className="editor-preview" aria-label="Clip editor preview">
            <div className="editor-preview-stage">
              <div className="editor-preview-phone">
                <div className="phone-caption">
                  <span>That is the part</span>
                  <span>worth clipping.</span>
                </div>
                <div className="phone-progress">
                  <span />
                </div>
              </div>
              <div className="editor-preview-controls">
                <span className="control-label">Captions</span>
                <div className="control-pills">
                  <span className="control-pill is-active">Bold</span>
                  <span className="control-pill">Clean</span>
                  <span className="control-pill">Off</span>
                </div>
                <span className="control-label">Placement</span>
                <div className="control-slider">
                  <span />
                </div>
                <div className="control-row">
                  <span>9:16</span>
                  <span className="control-ready">Ready to export</span>
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      <section className="section">
        <div className="shell">
          <div className="section-heading">
            <span className="eyebrow">What is inside</span>
            <h2>Purposeful controls, honest limits.</h2>
            <p className="section-lede">
              Every option below maps to code in this build. Nothing is a
              placeholder button waiting for a future release.
            </p>
          </div>
          <div className="feature-card-grid">
            {FEATURES.map((feature) => (
              <article className="feature-card" key={feature.title}>
                <span className="feature-icon">
                  <feature.icon size={20} />
                </span>
                <h3>{feature.title}</h3>
                <p>{feature.body}</p>
              </article>
            ))}
          </div>
        </div>
      </section>

      <section className="section section--capabilities" id="capabilities">
        <div className="shell capability-grid">
          <div>
            <span className="eyebrow">This runtime</span>
            <h2>Configured by what is actually available.</h2>
            <p className="section-lede">
              The interface reads the live capabilities endpoint instead of
              hard-coding formats, upload limits, or engine names.
            </p>
            <div className="capability-list">
              <div>
                <Cpu size={17} />
                <span>Task mode</span>
                <strong>{capabilities?.task_mode || "Checking…"}</strong>
              </div>
              <div>
                <CirclePlay size={17} />
                <span>FFmpeg</span>
                <strong>
                  {capabilities
                    ? capabilities.ffmpeg_available
                      ? "Available"
                      : "Not found"
                    : "Checking…"}
                </strong>
              </div>
              <div>
                <Captions size={17} />
                <span>Transcription</span>
                <strong>{capabilities?.transcription_engine || "Checking…"}</strong>
              </div>
              <div>
                <Upload size={17} />
                <span>Upload ceiling</span>
                <strong>
                  {capabilities ? formatBytes(capabilities.max_upload_size_mb * 1024 * 1024) : "Checking…"}
                </strong>
              </div>
              <div>
                <Clock3 size={17} />
                <span>Clip range</span>
                <strong>
                  {capabilities
                    ? `${capabilities.min_clip_seconds}–${capabilities.max_clip_seconds}s`
                    : "Checking…"}
                </strong>
              </div>
              <div>
                <ShieldCheck size={17} />
                <span>Focus mode</span>
                <strong>
                  {capabilities?.llm_configured
                    ? "Semantic model"
                    : "Keyword matching"}
                </strong>
              </div>
            </div>
          </div>
          <div className="profile-panel">
            <div className="panel-heading">
              <span>Implemented export profiles</span>
              <span className="panel-count">
                {capabilities?.profiles?.length ?? "—"}
              </span>
            </div>
            <div className="profile-list">
              {(capabilities?.profiles || []).map((profile) => (
                <div className="profile-row" key={profile.name}>
                  <span className="profile-name">{profile.label}</span>
                  <span className="profile-meta">
                    {profile.width}×{profile.height} · {profile.fps} fps
                  </span>
                </div>
              ))}
              {!capabilities && <div className="profile-row skeleton-row" />}
            </div>
            <div className="panel-footnote">
              <span>Rendered by FFmpeg as H.264/AAC MP4.</span>
              <Link to="/app/settings">
                Runtime details <ArrowUpRight size={13} />
              </Link>
            </div>
          </div>
        </div>
      </section>

      <section className="section section--honesty" id="honesty">
        <div className="shell honesty-grid">
          <div className="honesty-copy">
            <span className="eyebrow">What to expect</span>
            <h2>A prototype that tells you what it is.</h2>
            <p>
              ReelIQ is an early build. It is designed to do one
              workflow well and to be clear about the edges of that workflow.
            </p>
            <Link to="/legal/terms" className="text-link">
              Read the terms and limitations <ArrowRight size={15} />
            </Link>
          </div>
          <ul className="honesty-list">
            <li>
              <strong>Private accounts, early-stage security.</strong>
              <span>
                Projects are visible only to the account that created them.
                Email verification and password reset are not available yet.
              </span>
            </li>
            <li>
              <strong>Focus instructions are keyword-matched.</strong>
              <span>
                Natural-language direction uses deterministic transcript
                matching unless an LLM endpoint is configured.
              </span>
            </li>
            <li>
              <strong>Clip quality depends on the source.</strong>
              <span>
                Clean speech and a clear narrative produce better candidates.
                Music-only or heavily noisy footage may yield weak results.
              </span>
            </li>
            <li>
              <strong>Storage is local and retained.</strong>
              <span>
                Uploads and renders stay under the configured storage
                directory. This build does not add cloud retention or cleanup.
              </span>
            </li>
          </ul>
        </div>
      </section>

      <section className="section cta-section">
        <div className="shell cta-panel">
          <div className="cta-glow" aria-hidden="true" />
          <div>
            <span className="eyebrow">Ready when you are</span>
            <h2>Give the long version a second life.</h2>
            <p>
              Start with one recording. ReelIQ will persist the project, show
              real progress, and hand you the clips it actually rendered.
            </p>
          </div>
          <div className="cta-actions">
            <Link to="/app/new" className="button button--primary button--lg">
              Start a project <ArrowRight size={18} />
            </Link>
            <Link to="/app" className="button button--ghost button--lg">
              See existing projects
            </Link>
          </div>
        </div>
      </section>
    </>
  );
}
