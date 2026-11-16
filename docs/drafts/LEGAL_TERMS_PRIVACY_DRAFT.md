# DRAFT: ReelIQ Terms of Use and Privacy Notice

> **Status: draft for owner review. Not published.** The live pages
> (`frontend/src/pages/Legal.jsx`) are unchanged.
>
> - This draft describes what the code does as of 2026-11-13. It is not legal
>   advice.
> - Before launch in India, a lawyer should review it, in particular against
>   the Digital Personal Data Protection Act, 2023, the IT Act / IT Rules 2021
>   (grievance officer), and consumer-protection rules for paid plans.
> - Items marked **[OWNER]** need your input.
> - Items marked **[NOT YET BUILT]** describe a gap that should be closed, or
>   the wording changed, before publishing.

---

## Terms of Use

### 1. Who we are
ReelIQ is operated by **[OWNER: legal entity name, registered address]**
("Studio Horizon", "we"). Contact: **[OWNER: support email]**.

### 2. Accounts
- You need an account to use ReelIQ. You sign up with an email address and a
  password, and you must accept these Terms and the Privacy Notice.
- Keep your password confidential. You are responsible for activity under
  your account. You can sign out of a session at any time; changing your
  password signs out all other sessions.
- You must be at least **[OWNER: 18, or the minimum age you choose]** years
  old to create an account.
- Email verification and password reset are **[NOT YET BUILT]**.

### 3. Your content
- "Your content" means videos you upload, links you submit, and the
  transcripts, captions, clips and exports created from them.
- You keep ownership of your content. You give us permission to store,
  process and transform it only to provide the service to you: downloading
  a link you submit, transcribing, detecting clips, rendering and
  packaging exports.
- You confirm that you have the rights needed to upload, process, edit and
  publish your content, including any music, footage or likeness in it.
- Projects are private to the account that created them. Other users cannot
  see, edit or download them.

### 4. Links to other platforms
When you submit a link (for example YouTube), our server attempts to
download that video for you. You must have the right to do so under that
platform's terms and the rights of the content owner. We do not use
cookies, accounts or other means to get around access controls. If a
platform blocks the download, upload the file instead.

### 5. Acceptable use
Do not use ReelIQ to process content you have no rights to; to create
content that is unlawful, defamatory, harassing or sexually exploitative,
or that infringes privacy; or to probe, overload or bypass the security of
the service. **[OWNER: confirm or extend; link the Acceptable Use page.]**

### 6. AI output
Clip selection, captions and transcripts are generated automatically and
can be wrong: misheard words, cut-off moments, framing errors. Review every
clip before you publish it. You are responsible for what you publish.

### 7. Plans and usage
- ReelIQ records usage per account (completed jobs, minutes of source
  video processed, rendered clips, uploaded data). You can see it under
  Account.
- Plan limits are **not currently enforced**, and paid plans are not
  available yet.
- **[OWNER: pricing, billing, refunds and taxes (INR, GST) to be added
  before any paid plan launches.]**

### 8. Availability
We try to keep ReelIQ available, but we do not guarantee uninterrupted
service. Processing can be delayed when many jobs are queued, and can fail
for reasons outside our control (for example a platform blocking
downloads). Failed and cancelled projects can be retried.

### 9. Ending your account
You can stop using ReelIQ at any time.
- Account deletion and project deletion from inside the app are
  **[NOT YET BUILT]**. Until they are, deletion requests go to
  **[OWNER: email]** and are completed within **[OWNER: N]** days.
- We may suspend accounts that break these Terms.

### 10. Liability
**[OWNER / lawyer: limitation of liability, governing law (India),
jurisdiction (city), dispute resolution.]**

### 11. Changes
We will notify you of material changes to these Terms
**[OWNER: by email or in-app notice, N days before they apply]**.

---

## Privacy Notice

### What we collect

| Data | Why | Where |
|---|---|---|
| Email address, optional display name | Your account and sign-in | Database |
| Password | Sign-in. Stored only as a salted scrypt hash; we cannot read it. | Database |
| Sign-in records: last login time, failed-attempt counter, temporary lockout, terms-acceptance time, password-change time | Account security | Database |
| Sessions: a hash of the session token, created / last-seen / expiry times, browser user-agent | Keeping you signed in; signing other devices out | Database |
| Your content: uploaded or downloaded videos, normalised copies, extracted audio, transcripts, clip timings, caption text, edits, rendered clips, thumbnails, exports | Providing the service | Server storage and database |
| Usage records: job, minutes, clip and upload counts with dates; no titles, links, filenames or transcripts | Showing your usage; future plan limits | Database |
| Diagnostic logs: project and account IDs, processing stage, error messages, timings. Passwords, tokens, cookies and credentials in links are redacted before writing. | Investigating failures and security | Server log files (rotated, at most 60 MB in total) |

**Not stored:**
- IP addresses. These are used only in memory, briefly, to limit repeated
  sign-in attempts.
- Payment data (no payments yet).
- Advertising or analytics identifiers.

**Not used:** third-party analytics, advertising pixels or tracking cookies.

**The single cookie** we set is the session cookie, which is required for
sign-in. It is HttpOnly and cannot be read by page scripts.

### Who receives data
- **Video platforms you link to (e.g. YouTube):** when you submit a link,
  our server requests that video from the platform. The platform sees our
  server's request, not your account.
- **Speech recognition:** runs on our server (Whisper). Your audio is not
  sent to a third party. The model files are downloaded once from their
  public source.
- **Optional AI provider:** **[NOT CONFIGURED]** If we ever enable an
  external language-model provider, we will name it here first and say what
  is sent (transcript excerpts) and how long they keep it.
- **Hosting provider:** **[OWNER: name and region once deployed; data
  location (India or abroad).]**
- No sale of personal data. No sharing for advertising.

### Retention
- Account data is kept while your account exists.
- Your content is kept until you delete it or your account. Automatic
  retention periods per plan are planned **[OWNER: confirm periods; the
  current placeholders are 7/30/90 days for Free/Starter/Pro, and they are
  not enforced yet. NOT YET BUILT]**.
- Diagnostic logs rotate automatically. Old log files are overwritten once
  the 60 MB limit is reached.
- Backups of the database may keep deleted data for up to **[OWNER: N]**
  days.

### Your rights
You can ask to access, correct or delete your personal data, or withdraw
consent, by contacting **[OWNER: email / grievance officer name and contact
as required under Indian law]**. In-app deletion is **[NOT YET BUILT]**. We
respond within **[OWNER: N]** days.

### Security
- Passwords are hashed with scrypt.
- Sessions are server-side and can be revoked.
- State-changing requests are protected against cross-site request forgery.
- Every project is checked against its owner on every request.
- Uploads are size-checked before they are accepted.

No system is perfectly secure. Tell us at **[OWNER: security contact]** if
you find a problem.

### Changes
We will update this notice when what we collect or share changes, and tell
you about material changes in advance.

---

## Product copy still saying "no accounts" (to fix with the published version)

- `Legal.jsx` Terms §3: "It has no accounts, authentication, or per-user
  isolation."
- `Legal.jsx` Privacy, "What leaves the machine": "It does not create user
  accounts."
- `Legal.jsx` Privacy, "Access control": "There is no authentication.
  Anyone who can reach the server can list projects…"
- `Legal.jsx` Privacy, "Retention and deletion": still accurate (no delete
  button yet).
