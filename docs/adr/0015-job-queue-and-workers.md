# 0015 Job queue and workers (Celery + Redis)

Status: accepted (phase 3)

## Decision
- **Tasks** (`infra/tasks.py`) are plain functions `fn(payload, ctx) -> result`, independent of the
  queue: `detect_track` (queue `gpu`: detection + tracking into the detection cache) and `export`
  (queue `cpu`: label zip into the export BlobStore). `ctx.progress(fraction)` and
  `ctx.should_stop()` are their only link to the queue.
- **TaskQueue** (`submit(kind, payload)`, `status`, `cancel`), chosen with `LAL_JOB_QUEUE`:
  - `thread` (default): `ThreadTaskQueue`, tasks in threads of the API process, state in memory.
  - `celery`: `CeleryTaskQueue`; the broker message carries only the job id; payload, state,
    progress, attempts, result and error are rows of the `jobs` table (`infra/pg_jobs.py`, migration
    0003). Needs `LAL_REDIS_URL` and `LAL_DATABASE_URL`. Redis runs in `docker-compose.db.yml`.
- **Opening a session** (phase 4, ADR 0017; split after the review of phase 4) starts on the
  **cpu** queue (`open_session`): it resumes an existing session, builds a manual one, or builds an
  assisted one from the detection cache. Only when real detection is needed does it submit
  `open_session_detect` (**gpu** queue, detection + tracking in that job) and finish with
  `{"next_job": id}`; the tab follows the chain (`api/routes_tabs.py: _job`), and Cancel cancels
  the job the chain is at. So an opening that needs no detection never waits behind detection
  jobs. Whether the cache has a result depends on the model, which only GPU workers have on disk:
  a worker that has the weights publishes its fingerprint (`detector_config_hash`,
  `checkpoint_hash`; Redis key `lal:detector-fingerprint`) with a TTL
  (`LAL_DETECTOR_FINGERPRINT_TTL_SECONDS`, 90 s) that a daemon thread of the worker refreshes every
  third of it, like a heartbeat, and again at every gpu opening
  (`infra.worker_detector.start_fingerprint_heartbeat`, `publish_fingerprint`); the cpu step
  compares the cache with it. A stopped or reconfigured worker's fingerprint expires, so the cpu
  step no longer builds from that model's cache. Without a published fingerprint (no GPU worker
  alive, Redis unreachable) the cpu step does not judge the cache at all and hands over to the
  gpu queue, where the worker decides itself. Every assisted session records which model made its
  system boxes (`AnnotationSession.detector`: `detector_config_hash`, `checkpoint_hash`,
  `score_threshold` of the cache entry it was built from; stored in the session metadata). `open_session_manual` remains as
  an alias of the cpu step for jobs queued before. Exports run only as tasks
  (`POST /api/v1/tabs/<sid>/exports`, `GET /api/v1/jobs/<id>`, `GET /api/v1/jobs/<id>/download`,
  ADR 0018). Before phase 4 an opening was a thread of the API process that waited for a
  `detect_track` job.
- **One detector per GPU worker process** (`infra/worker_detector.py`): a process loads the configuration
  of `LAL_WORKER_DETECTOR_*` (config, checkpoint, score threshold, factory) once, on its first job.
  (Superseded by ADR 0040: a worker holds one model of the registry at a time and switches on demand.)
  A job whose cache metadata needs another configuration fails with a message naming both; it never
  runs on the wrong model. The FOV crop is a per-job setting of the loaded detector.
- **Cooperative cancellation** (plan of ADR 0014): `should_stop()` is checked before every frame; a
  stopped run raises and writes nothing (the cache entry is written once, atomically, at the end).
  Queued jobs are cancelled at once; running ones go `cancelling` -> `cancelled`.
- **Progress, throttled**: a worker thread writes heartbeat + progress + checks the cancel flag every
  `LAL_JOB_HEARTBEAT_SECONDS` (default 2 s), not once per frame.
- **Worker death**: messages are acknowledged late (`task_acks_late`, `task_reject_on_worker_lost`,
  prefetch 1). A running job whose heartbeat is older than `LAL_JOB_STALE_SECONDS` is requeued and
  sent again (noticed on `status` and when a worker starts), or failed after `LAL_JOB_MAX_ATTEMPTS`
  runs. Running a job twice is harmless: `PgJobStore.start` lets one claim win, and `detect_track`
  first looks in the detection cache (a finished run is never repeated).
- **Duplicate submits** return the existing queued, running, cancelling or done job with the same
  kind and payload (`dedupe_key`, stored in `jobs.cache_key`; an export's payload includes the
  session revision). Since migration 0005 the database enforces it for active jobs: the partial
  unique index `ux_jobs_active_cache_key` on `cache_key WHERE state IN ('queued', 'running')`.
  `PgJobStore.create` inserts with `ON CONFLICT DO NOTHING` on that index, so of two concurrent
  requests one inserts and the other reads the job it made (test:
  `tests/test_infra/test_pg_jobs.py::test_two_concurrent_requests_get_one_job`). Migration 0005
  marks older duplicates that already exist as failed, keeping the newest. A done job serves a
  new request only if the submitter's `reuse_done(result)` accepts it: an export while its zip is
  still there, an opening never (review after phase 4). An opening's payload names no tab, so two
  tabs opening the same sequence at the same time share one job (ADR 0017).
- **Storage**: tasks read point clouds and calibration through BlobStores (`infra/sequences.py`) and
  read / write the detection cache through `BlobStore` (`verification.cache.choose_blob`,
  `output_key`); the path-based helpers remain as thin adapters for `evaluation/`.

## Windows (local development)
```
celery -A infra.celery_app worker -Q gpu -P solo -n gpu@%h
celery -A infra.celery_app worker -Q cpu -P solo -n cpu@%h
celery -A infra.celery_app beat          # one scheduler: periodic tasks (lal.prune_exports)
```
Periodic tasks are housekeeping, not jobs: no `jobs` row; a message older than its interval
expires, so a scheduler running without workers does not pile them up. Exactly one beat process
may run (two would send every task twice; harmless for pruning, but wasted).
The `solo` pool runs one job at a time in the worker process itself (prefork does not work on
Windows); start more cpu workers for more parallel exports. Linux containers follow in phase 5.

## Consequences
- With `LAL_JOB_QUEUE=thread` every detection job makes a detector with its own configuration
  (including its score threshold) and releases it afterwards, as before the queue existed; only GPU
  worker processes keep a model loaded (and only that one configuration).
- Since phase 4 the web API always uses `celery` (ADR 0003); `thread` serves the CLI and tests. An
  API restart does not affect an opening: the job runs on the worker and the page keeps polling
  the tab (ADR 0017).

## Implementation notes (moved from module docstrings, ADR 0045)

### `infra/celery_app.py`

```text
Celery application and worker side of the job queue (LAL_JOB_QUEUE=celery, docs/adr/0015).

Workers (Windows: the "solo" pool, one job at a time per process):
    celery -A infra.celery_app worker -Q gpu -P solo -n gpu@%h        # detection + tracking, one model at a time
    celery -A infra.celery_app worker -Q cpu -P solo -n cpu@%h        # export (start several for more)
    celery -A infra.celery_app beat                                  # the scheduler (periodic tasks), one
Environment: LAL_REDIS_URL (broker), LAL_DATABASE_URL (jobs table, sessions), LAL_RESULTS_DIR, and
for gpu workers the model registry (detection/registry.yaml, LAL_DETECTOR_REGISTRY; infra/worker_detector.py).
A removed setting (LAL_WORKER_DETECTOR_CONFIG / _CHECKPOINT, LAL_WORKER_SCORE_THRESHOLD) that is
still set stops the worker at start with a message saying what replaces it (docs/adr/0040).

The broker message carries only the job id; payload, state, progress and errors are rows of the
`jobs` table. Messages are acknowledged late (after the task) and a worker takes one at a time, so a
worker that dies mid-job leaves the message to be delivered again (Redis visibility timeout); a
started job's heartbeat lets anyone see that it stopped (PgJobStore.recover_stale), and a worker
that starts requeues such jobs. Running a job twice is harmless (PgJobStore.start lets one run win;
the tasks are idempotent on the detection cache).

Periodic tasks (sent by exactly one `celery beat` process, run by a cpu worker): `lal.prune_exports`
deletes expired export zips every LAL_EXPORT_PRUNE_MINUTES. They are housekeeping, not jobs: no row
of `jobs`, and a message older than one interval is dropped (`expires`), so a scheduler that ran
while no worker did does not pile them up.
```

### `infra/pg_jobs.py`

```text
Job state in the PostgreSQL `jobs` table, shared by the API and the Celery workers (docs/adr/0015).

States: queued -> running -> done | failed | cancelled; running -> cancelling -> cancelled.
- `create` dedupes: a queued, running, cancelling or done job with the same dedupe key is returned
  instead; a partial unique index (migration 0005) keeps concurrent requests to one active job.
- `start` is one conditional UPDATE (queued -> running, attempts + 1): if the broker hands the same
  job to two workers, only one runs it; the other sees no row and returns.
- A running job writes a heartbeat; `recover_stale` turns a running job whose heartbeat is older
  than `stale_seconds` (its worker died) back into queued, or into failed after `max_attempts`
  runs, so no job stays "running" forever. The caller sends requeued jobs to the broker again.
- Cancellation is a flag the worker reads between frames; a queued job is cancelled at once.
```

### `infra/tasks.py`

```text
Background tasks, independent of the queue that runs them (ThreadTaskQueue or Celery workers).

Each task is `fn(payload: dict, ctx: TaskContext) -> dict` (JSON-able result):
    detect_track         gpu queue: detection + tracking of a sequence into the detection cache
    open_session         cpu queue: resume a user's session of a sequence, or build it (manual
                         mode, or from the detection cache); when real detection is needed it
                         submits open_session_detect and returns {"next_job": id} (docs/adr/0017)
    open_session_detect  gpu queue: the same with detection + tracking in the job
    open_session_hints   gpu queue: the hints of a ready session whose hints are not cached
                         (docs/adr/0041); a failure opens the session without hints
    detect_hints         gpu queue: the hints-only computation against cached proposals
    open_session_manual  cpu queue: open_session (kept for jobs queued before the split)
    export               cpu queue: label files of a session as a zip in the export BlobStore,
                         deleted after LAL_EXPORT_TTL_HOURS

Tasks are idempotent (docs/adr/0015): detect_track first looks for a cache entry with the run's
settings and returns it without loading a model; a run that is stopped (cancelled, or its worker
died) writes nothing, because the cache entry is written once, atomically, at the end.
```
