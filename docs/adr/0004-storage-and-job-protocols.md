# 0004 Storage and job protocols with local implementations

Status: accepted (phase 1). `SessionManager` was removed in phase 4 (ADR 0017); the lock owner
is now `u<user id>/<client id>`. `JobQueue` / `ThreadJobQueue` were removed after phase 4
(unused since openings became tasks); the task queues of ADR 0015 replace them.

## Decision
`infra/` defines typing protocols and local implementations that reproduce the single-process
behaviour:

| Protocol | Methods | Local implementation |
|---|---|---|
| `SessionStore` | `load`, `save(key, session, expected_revision)`, `list`, `lock`, `unlock`, `locked_by` | `FileSessionStore`: one JSON file per session (`results/sessions/<key>.json`), locks in memory |
| `BlobStore` | `get`, `put` (atomic), `exists`, `list` | `LocalBlobStore`: files under a root; keys are relative POSIX paths, `..`/absolute keys rejected |
| `JobQueue` | `submit(fn, title, job_id)`, `status`, `cancel` | `ThreadJobQueue`: a daemon thread per job, or inline for tests |
| `PointSource` | `__len__`, `xyz(index)` | `BlobPointSource` over a `LocalBlobStore` on the velodyne folder |

- `ReviewService` and `SessionManager` use only these protocols. The second-tab refusal is now the
  SessionStore lock (owner = the tab's sid); phase 2 replaces it with an expiring lock.
- `save` raises `RevisionConflict` when the stored revision differs from `expected_revision`
  (optimistic locking, also in the file store); the service reports it as `save_error`.
- `ThreadJobQueue.cancel` succeeds only before a job starts; a running thread cannot be stopped.
- Detection/tracking cache files are written through `LocalBlobStore.put` (atomic). Reading them
  still uses the path-based `verification/cache.py`; the workers of phase 3 move that behind the
  BlobStore. `evaluation/` (not to be touched) still writes its cache non-atomically.

## Implementation notes (moved from module docstrings, ADR 0045)

### `infra/__init__.py`

```text
Storage, job and settings abstractions behind the web layer (see docs/adr/).

SessionStore: FileSessionStore (default) and PgSessionStore (LAL_SESSION_STORE=postgres).
BlobStore: LocalBlobStore and S3BlobStore (LAL_BLOB_STORE=s3; the areas are in infra/storage.py).
TaskQueue: ThreadTaskQueue and CeleryTaskQueue (infra/jobs.py, infra/celery_queue.py).
Settings: LAL_* environment variables.
```

### `infra/jobs.py`

```text
Background jobs.

TaskQueue: submit a named task (infra.tasks.TASKS) with a JSON payload; status with progress;
cooperative cancel. ThreadTaskQueue (the default, LAL_JOB_QUEUE=thread; used by the tests, no script uses a
queue) runs tasks in threads of this process; CeleryTaskQueue (infra/celery_queue.py) sends them to worker processes
(always used by the web API, ADR 0003).
```

### `infra/sessions.py`

```text
Session storage: annotation sessions by key, with optimistic locking, an append-only event log
and an expiring exclusive lock.

Contract (FileSessionStore here, PgSessionStore in infra/pg_sessions.py):
- `load(key)` returns the session document; its `events` list is empty (the log is read with
  `events(key)`), so a session loaded for one request only holds the events of that request.
- `create(key, session)` stores a new session and its events; SessionExists if the key is taken.
- `save(key, session, expected_revision)` stores the document and appends `session.events`.
  RevisionConflict when the stored revision is not `expected_revision`; there is no unchecked save
  (starting a session over is `replace`).
- `append_events(key, events)` only appends to the log: the revision does not change, so looking
  at a frame or playing back never conflicts with an edit (docs/adr/0013).
- `lock(key, owner)` gives one owner (a browser tab's session id) the session for `lock_ttl`
  seconds; calling it again refreshes the lock (heartbeat). Someone else gets SessionLocked until
  the lock expires. `finish(key, owner)` releases it and marks the session finished.

FileSessionStore: one JSON file per session (<root>/<key>.json, written atomically, events in the
file). Its locks live in the memory of one process (docs/adr/0012).
```
