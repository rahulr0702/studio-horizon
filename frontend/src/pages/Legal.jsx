import { Link, NavLink, useParams } from "react-router-dom";
import { ArrowLeft, Database, FileText, ShieldCheck, TriangleAlert } from "lucide-react";
import { useDocumentTitle } from "../lib/hooks";

const SECTIONS = [
  { key: "terms", label: "Terms of use", icon: FileText },
  { key: "privacy", label: "Privacy", icon: Database },
  { key: "acceptable-use", label: "Acceptable use", icon: ShieldCheck },
];

function Terms() {
  return (
    <>
      <p className="legal-lede">
        ReelIQ is a working prototype from Studio Horizon. These terms describe
        the build in this repository, not a hosted commercial service.
      </p>
      <h2>1. What this software is</h2>
      <p>
        ReelIQ accepts a video source, transcribes its audio, proposes short clip
        candidates, renders MP4 files with FFmpeg, and exposes an editing
        interface. It is provided as-is for evaluation and local use.
      </p>
      <h2>2. No warranty</h2>
      <p>
        The software is provided without warranties of any kind, express or
        implied, including fitness for a particular purpose, non-infringement,
        or uninterrupted availability. Clip detection is probabilistic. Renders
        can fail. Always review the output before publishing it.
      </p>
      <h2>3. Your responsibilities</h2>
      <ul>
        <li>
          You are responsible for the media you upload and for having the rights
          needed to process, edit, and publish it.
        </li>
        <li>
          You are responsible for reviewing captions, cuts, crops, and exports
          for accuracy and context before they are published.
        </li>
        <li>
          You are responsible for securing the machine and network where this
          build runs. It has no accounts, authentication, or per-user isolation.
        </li>
      </ul>
      <h2>4. No service-level commitment</h2>
      <p>
        This prototype does not include a hosted service, support agreement,
        uptime commitment, billing, or data-processing agreement. Local jobs run
        in a single-process worker pool and can be interrupted by a restart or
        by exhausting machine resources.
      </p>
      <h2>5. Third-party components</h2>
      <p>
        The pipeline uses open-source components including FFmpeg, faster-whisper,
        FastAPI, React, SQLite, and optionally yt-dlp, Redis, PostgreSQL, and
        Celery. Those components carry their own licenses and terms. YouTube
        downloads, when enabled, are subject to YouTube’s terms and the rights of
        the content owner.
      </p>
      <h2>6. Changes</h2>
      <p>
        Because this is a prototype, behavior and these terms may change as the
        implementation changes. The repository is the authoritative description
        of what the build does.
      </p>
    </>
  );
}

function Privacy() {
  return (
    <>
      <p className="legal-lede">
        This build is designed to keep the workflow on the machine that runs it.
        It does not include analytics, advertising pixels, or a cloud account
        system.
      </p>
      <h2>What is stored</h2>
      <ul>
        <li>
          The uploaded or downloaded source media, normalized video, extracted
          audio, transcript JSON, clip candidates, rendered MP4s, thumbnails, and
          export archives.
        </li>
        <li>
          Project metadata in the configured database: titles, source details,
          stage progress, errors, clip timing, captions, edit history, and render
          status.
        </li>
        <li>
          Application logs under the configured storage directory. Logs may
          include project identifiers, stage names, and error text.
        </li>
      </ul>
      <h2>Where it is stored</h2>
      <p>
        By default, local mode stores data under <code>data/reeliq</code> in the
        repository and uses a SQLite database there. The Compose configuration
        uses PostgreSQL and Redis plus mounted storage directories. The operator
        of a deployment can change these locations through environment
        variables.
      </p>
      <h2>What leaves the machine</h2>
      <ul>
        <li>
          If you submit a YouTube URL, the server contacts YouTube (through
          yt-dlp) to download the source.
        </li>
        <li>
          If an external language-model endpoint is configured, focus
          instructions or transcript context may be sent to that endpoint. The
          default build does not configure one and uses keyword matching only.
        </li>
        <li>
          The first transcription run may download a Whisper model from its
          configured model source.
        </li>
      </ul>
      <p>
        This build does not send product analytics or telemetry to Studio
        Horizon. It does not create user accounts.
      </p>
      <h2>Retention and deletion</h2>
      <p>
        This prototype does not implement automatic retention or a delete-project
        button. Files remain until the operator removes them from the storage
        directory and database. Cancelling a job stops future stages but keeps
        artifacts already produced.
      </p>
      <h2>Access control</h2>
      <p>
        Projects, media and exports are visible only to the account that created
        them. Security is early-stage: there is no email verification or password
        reset yet, and whoever operates the server can read the stored files.
        Run it on a trusted machine before exposing it to a network.
      </p>
    </>
  );
}

function AcceptableUse() {
  return (
    <>
      <p className="legal-lede">
        Use ReelIQ only with media you have the right to process. The tool does
        not grant rights to third-party video, music, voices, or footage.
      </p>
      <h2>Do not use this build to</h2>
      <ul>
        <li>
          Process or publish content you do not own or have permission to use.
        </li>
        <li>
          Remove watermarks, attribution, or access controls from content you do
          not own.
        </li>
        <li>
          Create misleading edits that change the meaning of a person’s statement
          in a way that could harm them or deceive viewers.
        </li>
        <li>
          Harass, threaten, defame, or expose private information about others.
        </li>
        <li>
          Circumvent platform terms, paywalls, or technical protections when
          acquiring source media.
        </li>
      </ul>
      <h2>Review before publishing</h2>
      <p>
        Automatic clipping can remove necessary context. Captions can mishear
        words. Check names, numbers, qualifications, and sensitive statements in
        the final render. You are responsible for what you publish.
      </p>
      <h2>Security</h2>
      <p>
        Do not expose this unauthenticated build to the public internet. Do not
        submit secrets or private footage to a deployment you do not control.
      </p>
    </>
  );
}

const CONTENT = { terms: Terms, privacy: Privacy, "acceptable-use": AcceptableUse };

export default function Legal() {
  const { section = "terms" } = useParams();
  const Active = CONTENT[section] || Terms;
  useDocumentTitle(SECTIONS.find((item) => item.key === section)?.label || "Legal");

  return (
    <div className="shell legal-page">
      <Link to="/" className="back-link">
        <ArrowLeft size={15} /> Back to ReelIQ
      </Link>
      <div className="legal-layout">
        <aside className="legal-nav">
          <span className="eyebrow">Prototype policy</span>
          <nav aria-label="Legal sections">
            {SECTIONS.map((item) => (
              <NavLink
                key={item.key}
                to={`/legal/${item.key}`}
                className={({ isActive }) => `legal-nav-link ${isActive ? "is-active" : ""}`}
              >
                <item.icon size={15} />
                {item.label}
              </NavLink>
            ))}
          </nav>
          <div className="legal-note">
            <TriangleAlert size={16} />
            <p>
              This is product documentation for a prototype, not legal advice.
              Have counsel review any public deployment.
            </p>
          </div>
        </aside>
        <article className="legal-content">
          <span className="eyebrow">ReelIQ by Studio Horizon</span>
          <h1>{SECTIONS.find((item) => item.key === section)?.label || "Terms of use"}</h1>
          <p className="legal-updated">Last updated: October 2026</p>
          <Active />
        </article>
      </div>
    </div>
  );
}
