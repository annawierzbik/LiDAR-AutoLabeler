# 0026 Admin panel in the web UI

Status: accepted

## Decision
- A page `web/static/admin.html` at `/admin`, linked from the home page only for role `admin`.
  The link is a convenience; the protection is the API: `/api/v1/users` answers 403 to everyone
  else, and the list endpoints give a non-admin only their own sequences, jobs and sessions
  (ADR 0017). For a non-admin the page says "This page is for administrators." and loads nothing.
- It uses the existing endpoints only:

  | panel | endpoints |
  |---|---|
  | users (paged) and create user | `GET /api/v1/users`, `POST /api/v1/users` |
  | sequences (name, owner, upload/folder, frames), Delete for uploads | `GET /api/v1/sequences`, `DELETE /api/v1/sequences/<id>[?force=true]` |
  | jobs (kind, queue, state, progress, owner, age), Cancel for queued / running, refreshed every 3 s while the page is visible | `GET /api/v1/jobs`, `POST /api/v1/jobs/<id>/cancel` |
  | sessions (owner, sequence, mode, status, last change), read only | `GET /api/v1/sessions` |

  Owner and sequence names are joined in the page from the users and sequences lists.
- Two small changes made it possible, no new endpoint: the job view gained `queue` (the queue
  is a column of `jobs`; the page would otherwise have to copy the kind -> queue mapping), and
  the shared `web/static/client.js` now sends the CSRF header with every method but GET / HEAD
  (before, only POST had it, so a DELETE from a page was refused with `csrf_failed`).
- Deleting asks inside the table row (no `window.confirm`). When the API answers 409
  `in_use` with sessions, the row offers "Delete with sessions", which asks a second time and
  then calls `force=true`. Registered folders have no Delete button (the API refuses them).
- Every value from the API is put in with `textContent`; the page has no CDN asset and gets the
  hash-based CSP of the other pages (ADR 0019).

## Not in the panel
- The reviewed fraction of a session: the session list holds metadata only; computing it would
  read every frame of every listed session. Changing roles, resetting passwords and deleting
  users have no endpoint; they stay CLI / database tasks (README).

## Tests
`tests/test_api/test_admin.py` (page and CSP, refusals to an annotator, `queue` in the job view,
CSRF on DELETE) and `tests/e2e/test_admin_ui.py` (create a user with the API's error messages; the
new user gets no link and a refusal at `/admin`; delete uploads, also through 409 and force;
cancel a queued job).
