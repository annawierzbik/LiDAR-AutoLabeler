# LiDAR AutoLabeler — target state (after phase 6)

This describes the deployed system as it is implemented after phase 6 (docker-compose.yml) and,
at the end, what is still missing for the target. Decisions are in `docs/adr/` (numbers in
brackets).

## Components

```mermaid
flowchart LR
    browser["Browser<br/>pages: /, /login, /annotate<br/>(three.js, vendored)"]
    subgraph edge["gateway"]
        nginx["nginx<br/>TLS, X-Request-ID,<br/>upload limit, login rate limit,<br/>security headers [0019]"]
    end
    subgraph app["application (stateless, scalable)"]
        api["api × N<br/>FastAPI, JWT cookies + CSRF [0016],<br/>ownership [0017], /metrics [0023]"]
    end
    subgraph workers["workers"]
        cpu["worker-cpu × N<br/>open_session (resume / manual /<br/>from cache), export [0015]"]
        gpu["worker-gpu × 1<br/>open_session_detect: PointPillars<br/>+ tracking; fingerprint heartbeat"]
        beat["scheduler (celery beat)<br/>prune expired exports"]
    end
    subgraph state["state"]
        pg[("PostgreSQL<br/>users, sequences, tabs,<br/>sessions (+frames, history,<br/>events), jobs")]
        redis[("Redis<br/>Celery broker,<br/>detector fingerprint (TTL)")]
        s3[("MinIO (S3) bucket<br/>uploads/ cache/ exports/ [0020, 0022]")]
        data[("data root<br/>registered folders, read-only")]
        weights[("model weights<br/>read-only, GPU worker only")]
    end
    prom["Prometheus<br/>(profile monitoring)"]

    browser -- HTTPS --> nginx -- HTTP --> api
    api --> pg
    api -- send job id --> redis
    api --> s3
    api --> data
    redis -- gpu queue --> gpu
    redis -- cpu queue --> cpu
    beat -- prune task --> redis
    cpu --> pg & s3 & data
    gpu --> pg & s3 & data & weights
    gpu -- fingerprint --> redis
    cpu -- reads fingerprint --> redis
    prom -. scrape /metrics .-> api & cpu & gpu
```

- **API replicas keep no state between requests**: a tab, its session and its job are rows;
  every request re-reads them (ADR 0017). The gateway spreads requests over all replicas.
- **Jobs**: the API stores the job (payload, state, progress) in PostgreSQL and sends only its id
  through Redis. A worker claims it with one conditional UPDATE, writes heartbeats and progress,
  and stops cooperatively when asked (ADR 0015).
- **Storage**: frames of uploads, the detection cache and export zips are objects in one bucket
  under three prefixes. Registered folders and the weights are the only files, mounted
  read-only (ADR 0020).
- **Observability**: one JSON log line per event with `request_id` and `job_id`, from nginx,
  API and workers alike. Prometheus metrics cover request latency, queue length, job duration
  and GPU jobs (ADR 0023).

## Request flows

### Upload a sequence

```mermaid
sequenceDiagram
    autonumber
    participant B as Browser
    participant N as nginx
    participant A as api
    participant S as MinIO (uploads/)
    participant P as PostgreSQL
    B->>N: POST /api/v1/sequences/upload?name=… (zip, cookies, X-CSRF-Token)
    N->>A: streamed body (client_max_body_size = LAL_UPLOAD_MAX_BYTES), X-Request-ID
    A->>A: auth + CSRF; archive to a temporary file (size limit)
    A->>S: thread pool: check members (names, links, one folder), PUT seq-<random>/<frame>.bin,<br/>count unpacked bytes (limit), validate the first frame
    A->>S: list the frames once (natural order)
    A->>P: INSERT sequences (owner, spec {blob_prefix, frames})
    A-->>B: 201 {id, name, num_frames}
```

A rejected archive leaves nothing behind (written frames are deleted). An admin registers a
folder below the data root instead (`POST /api/v1/sequences/register`, no copy).

### Open a sequence (run detection when needed)

```mermaid
sequenceDiagram
    autonumber
    participant B as Browser
    participant A as api
    participant P as PostgreSQL
    participant R as Redis
    participant C as worker-cpu
    participant G as worker-gpu
    participant S as MinIO (cache/)
    B->>A: POST /api/v1/tabs {sequence_id, mode}
    A->>P: tab row; job open_session (cpu), deduplicated per owner/sequence/mode/range
    A->>R: job id -> cpu queue
    A-->>B: {sid, job_id}
    loop every second
        B->>A: GET /api/v1/tabs/{sid} (follows the job chain; progress)
    end
    C->>P: claim job
    alt the user's session exists
        C->>P: resume (log event)
    else manual mode
        C->>P: create an empty session
    else assisted, fingerprint published and cache has the result
        C->>R: read detector fingerprint
        C->>S: read cache entry of that model
        C->>P: create session (records the detector)
    else detection needed
        C->>P: job open_session_detect (gpu)
        C->>R: job id -> gpu queue
        C->>P: result {next_job}
        G->>P: claim job; heartbeat + progress per frame; cancel checked
        G->>S: read frames; PointPillars + Kalman/Hungarian tracking
        G->>S: write cache entry (atomic, with model metadata)
        G->>P: create session (records the detector)
    end
    B->>A: GET /api/v1/tabs/{sid} -> ready; takes the session lock (user, client)
```

### Review

```mermaid
sequenceDiagram
    autonumber
    participant B as Browser (annotate page)
    participant A as api (any replica)
    participant P as PostgreSQL
    participant S as MinIO (uploads/)
    B->>A: GET /api/v1/tabs/{sid}/state?frame=f (X-Client-Id)
    A->>P: tab + job, refresh lock (u<user>/<client>), load session (metadata, frames, newest history step)
    A-->>B: boxes of frame f, statistics, marks
    B->>A: GET /api/v1/tabs/{sid}/points/f
    A->>S: frame f by its stored key (per-process LRU cache)
    A-->>B: float32 xyz
    B->>A: POST /api/v1/tabs/{sid}/action {accept|reject|add|edit|undo|redo|…}
    A->>P: one transaction: UPDATE … WHERE revision = expected (409 on conflict),<br/>changed frames, history ops, events
    A-->>B: new state + revision
    B->>A: POST /api/v1/tabs/{sid}/heartbeat (keeps the lock)
```

### Export

```mermaid
sequenceDiagram
    autonumber
    participant B as Browser
    participant A as api
    participant P as PostgreSQL
    participant R as Redis
    participant C as worker-cpu
    participant S as MinIO (exports/)
    participant K as scheduler
    B->>A: POST /api/v1/tabs/{sid}/exports {format, include_*}
    A->>P: job export (dedupe by session revision; a finished one is reused only while its zip exists)
    A->>R: job id -> cpu queue
    A-->>B: 202 {job_id}
    C->>P: claim; load the session as it is now
    C->>S: PUT <expiry>/<job id>/<archive>.zip
    C->>P: result {blob, expires_at, revision, requested_revision, summary}
    B->>A: GET /api/v1/jobs/{job_id} -> done
    B->>A: GET /api/v1/jobs/{job_id}/download
    A->>S: GET the zip (410 once expired or pruned)
    A-->>B: application/zip
    K->>R: every LAL_EXPORT_PRUNE_MINUTES: lal.prune_exports
    R->>C: delete expired zips
```

## Not yet at the target
- **One GPU worker, one model**: detection does not scale beyond one GPU. Workers check the
  model they must run, and there is a fingerprint per model, but there is no scheduling of
  several models or GPUs.
- **Single-node data services**: PostgreSQL, Redis and MinIO each run as one container, with
  volume backups (README) but no replication or failover. MinIO's community edition is archived
  (ADR 0022).
- **Sharing a sequence among annotators**: only proposed (ADR 0021).
- **CI**: the worker-gpu image, e2e and s3 tests are not run in CI yet (ADR 0024).
- **Metrics**: no alert rules or dashboards; logs are not collected centrally (ADR 0023).
