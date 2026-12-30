# 0017 Ownership, browser tabs in the database, session build on the worker, locks per (user, client)

Status: accepted (phase 4)

## Context
Before phase 4 the API process built sessions in a thread and kept, per open browser tab, a handle
(session key, sequence, point source) in memory, and the lock owner was that tab's id. A restart
lost the handles (the page had to be opened again and had to wait for the lock to expire), and two
API replicas could not serve the same tab.

## Decision
- **Ownership.** `sequences`, `sessions` and `jobs` have an `owner_id`; a tab belongs to the user
  who opened it. A user sees and reaches only their own; an admin sees all. A request for another
  user's resource answers **404**, exactly like an id that does not exist, so ids of other users'
  resources cannot be confirmed (tested for every endpoint in `tests/test_api/test_ownership.py`).
  Session keys start with `u<owner id>_`, so every user has their own session of a sequence.
- **Opening = a job.** `POST /api/v1/tabs {sequence_id, mode}` stores a row of `tabs` (id = the
  `sid` of `/annotate?sid=`, user, client id, sequence, job) and submits `open_session` on the cpu
  queue, which hands over to `open_session_detect` on the gpu queue only when detection must run
  (ADR 0015); the tab follows that chain. The worker resumes the session or builds it (from the
  detection cache, or by running detection + tracking inside the same job, with progress and
  cooperative cancellation) and returns `{session_key, num_frames, frame_offset}` as the job
  result. The API only reads job state from the database; `GET /api/v1/tabs/<sid>` shows
  loading (with progress) | ready | error | finished.
- **Every request** reads the tab row and the job result (two small queries), refreshes the lock,
  loads the session document (ADR 0011) and serves the request. The process keeps nothing about
  tabs or sessions between requests; only the point-cloud LRU is per process, and it is a cache.
- **Lock owner = (user, client).** The page makes a random client id once per browser tab
  (`sessionStorage`, survives reloads, not a credential) and sends it as `X-Client-Id`. The lock
  owner is `u<user id>/<client id>`. The same owner gets the lock again at once, also after an API
  restart, since the lock check (`PgSessionStore.lock`) accepts its own owner; another tab or user
  gets 409 `locked` until the holder finishes or stops sending heartbeats for
  `LAL_LOCK_TTL_SECONDS`. When the opening job is done, the tab takes the lock on its next status
  poll, so a second tab on the same session sees the "open in another tab" message on the start
  page. An admin may read another user's tab, but the lock still protects a live session.
- **Finish** releases the lock, marks the session finished and the tab `finished`; later requests
  of that tab get 409 `finished`.

## Consequences
- Tabs of the same owner that open the same sequence (same mode and range) while an opening is
  queued or running share that job: the payload names no tab (review after phase 4), and each tab
  row points to the shared job. A finished
  opening is not reused: opening again resumes the session in a new job. Different owners still
  run their own openings; the detection cache keeps a second detection from running when the first
  has finished.
- Sessions stored before phase 4 have no owner and no `u<id>_` prefix: admins see them in
  `GET /api/v1/sessions`, but no tab opens them until they are assigned.
  `python -m scripts.import_sessions --owner <user>` imports files straight to a user;
  `python -m scripts.assign_session_owner <user> --all | <key>...` (`--list`, `--dry-run`) assigns
  rows already in the database. Both give the session the key a tab of that user computes for the
  same sequence, range and mode (`pipeline.session_builder.key_for_owner`: `u<id>_` prefix, and a
  legacy KITTI key `<sequence>...` becomes `training_<sequence>...`, ADR 0006).
  `PgSessionStore.assign_owner` moves the row, frames, history and events in one transaction and
  refuses sessions that already have an owner, are locked, or whose new key is taken. A folder
  session opens again when the folder is registered at the same path (the key contains a hash of
  the path); a session of a folder that is now uploaded instead does not match and stays as it is.
- Tab rows are never deleted yet; they are small (one per opening).
- **Note: Cancel in one tab cancels the opening for every tab sharing it.** Two tabs of one user
  that open the same sequence, mode and range share one opening job (and its gpu follow-up), so
  `POST /api/v1/tabs/<sid>/cancel` from either tab stops it, and the other tab then shows the
  opening as cancelled; it has to be opened again. A per-tab cancel would need a count of the tabs
  waiting on a job (not done: two tabs opening the same session at once is rare, and only one of
  them can hold the lock afterwards anyway).

## Implementation notes (moved from module docstrings, ADR 0045)

### `api/routes_tabs.py`

```text
Browser tabs on sessions (docs/adr/0017).

A tab is opened on a sequence: the API stores the tab row and submits the job that builds the
session on a worker (open_session on the gpu queue, open_session_manual on the cpu queue). The
start page polls the tab; once the job is done the tab takes the session's lock for its owner
`u<user id>/<client id>` (X-Client-Id, kept per browser tab in sessionStorage). Every request of
the annotation page reads the tab row and the job result, refreshes that lock and loads the
session document; nothing is kept in the API process between requests (docs/adr/0011). The same
owner gets the lock back at once (also after a server restart); another tab or user gets 409
until the lock is released (Finish) or has expired (LAL_LOCK_TTL_SECONDS without a heartbeat).
```
