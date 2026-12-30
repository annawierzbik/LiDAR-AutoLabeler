# 0005 Settings from environment variables

Status: accepted (phase 1)

## Decision
`infra/settings.py` uses pydantic-settings; every setting comes from an environment variable with
the prefix `LAL_`. Defaults reproduce the behaviour before settings existed:

| Variable | Default | Used by |
|---|---|---|
| `LAL_RESULTS_DIR` | `<project>/results` (relative values are relative to the project) | `verification.paths.RESULTS_DIR`, FileSessionStore (`<results>/sessions`) |
| `LAL_HOST`, `LAL_PORT` | `127.0.0.1`, `8000` | `scripts.web` defaults (command-line flags still win) |
| `LAL_POINT_CACHE_FRAMES` | `8` | point clouds kept per open session |
| `LAL_SESSION_STORE`, `LAL_BLOB_STORE`, `LAL_JOB_QUEUE` | `file`, `local`, `thread` | only value allowed so far; later phases add backends |
| `LAL_SESSION_STORE` | `file` | `postgres` selects PgSessionStore (phase 2, ADR 0010) |
| `LAL_DATABASE_URL` | none | SQLAlchemy URL for `postgres`, e.g. `postgresql+psycopg://lal:...@127.0.0.1:55432/lal` |
| `LAL_LOCK_TTL_SECONDS` | `120` | session lock expiry without a heartbeat (ADR 0012) |
| `LAL_JOB_QUEUE` | `thread` | `celery` sends tasks to worker processes (ADR 0015) |
| `LAL_REDIS_URL` | none | Celery broker, e.g. `redis://127.0.0.1:56379/0` |
| `LAL_JOB_HEARTBEAT_SECONDS`, `LAL_JOB_STALE_SECONDS`, `LAL_JOB_MAX_ATTEMPTS` | `2`, `60`, `3` | worker heartbeat, lost-worker detection, retries |
| `LAL_CELERY_VISIBILITY_TIMEOUT` | `3600` | seconds before Redis redelivers an unacknowledged job |
| `LAL_WORKER_DETECTOR_FACTORY` | `detection.detector:Detector` | what builds a detector (tests: FakeDetector). `_CONFIG`, `_CHECKPOINT` and `LAL_WORKER_SCORE_THRESHOLD` were removed by ADR 0040 (model registry); set, they stop start-up |
| `LAL_DETECTOR_REGISTRY`, `LAL_DEFAULT_DETECTOR`, `LAL_DETECTOR_IDLE_SECONDS` | `detection/registry.yaml`, the registry's default, `600` | detector models (ADR 0040) |

Sessions always live in `<results>/sessions`: a separate sessions setting could make the session
builder (`verification.paths.session_file`) and the web store disagree.

## Implementation notes (moved from module docstrings, ADR 0045)

### `infra/settings.py`

```text
Runtime settings, read from environment variables (prefix LAL_, e.g. LAL_RESULTS_DIR).

The defaults reproduce the behaviour before the settings existed: results under <project>/results,
sessions in results/sessions, the web server on 127.0.0.1:8000, 8 point clouds cached per session.
The web API (api/app.py) additionally needs LAL_DATABASE_URL, LAL_REDIS_URL, LAL_JWT_SECRET,
LAL_SESSION_STORE=postgres and LAL_JOB_QUEUE=celery (docs/adr/0003, 0016-0018).
```
