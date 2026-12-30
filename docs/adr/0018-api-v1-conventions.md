# 0018 API v1 conventions: paths, errors, pagination, OpenAPI, health, exports, statelessness

Status: accepted (phase 4)

## Decision
- **Paths.** Every data endpoint is under `/api/v1` (`api/app.py` and `api/routes_*.py`); the pages
  `/`, `/login`, `/annotate` and `/static` stay at the root. The old `/api/...` endpoints, the
  in-process `web/manager.py` and `web/server.py` are removed.
- **Errors.** Every non-2xx answer has the body
  `{"error": {"code": "...", "message": "...", "details": ...}}` (`api/errors.py`). `code` is
  stable for programs (`not_found`, `unauthorized`, `invalid_credentials`, `csrf_failed`,
  `forbidden`, `outside_data_root`, `validation_error`, `conflict`, `not_ready`, `locked`,
  `finished`, `revision_conflict`, `unknown_action`, `payload_too_large`, `gone`,
  `in_use`, `not_an_upload`, `internal_error`); `message` is for people; validation errors list `{field, message}` in
  `details`. Unexpected exceptions are logged and answered 500 without internals.
- **Pagination.** List endpoints (`/sequences`, `/jobs`, `/sessions`, `/users`) take `limit`
  (1..`LAL_PAGE_MAX`, default 50) and `offset` and answer `{"items", "total", "limit", "offset"}`,
  newest first (users: by id).
- **OpenAPI** at `/api/v1/openapi.json`, UI at `/api/v1/docs` (behind the gateway only on the ops
  host swagger.localhost, ADR 0027); endpoints carry descriptions, the
  error responses and the `ErrorResponse` schema.
- **Health.** `GET /healthz` answers 200 while the process runs (no dependency checked);
  `GET /readyz` checks the database (`SELECT 1`), Redis (`PING`) and the three blob areas, and
  answers 200 `ready` or 503 `not_ready` with `{"ok": true|false}` per check. The reason of a
  failure (exception text: hosts, paths, driver messages) is logged by the API, never sent to the
  client (review after phase 4).
- **Exports** go through the cpu queue only: `POST /api/v1/tabs/<sid>/exports` returns a job id
  (202), `GET /api/v1/jobs/<id>` shows progress and, when done, the summary;
  `GET /api/v1/jobs/<id>/download` returns the stored zip. The zip is a blob named
  `<expiry epoch>/<job id>/<archive>`; after `LAL_EXPORT_TTL_HOURS` (24) the download answers 410
  `gone`. Expired zips are deleted by the periodic task `lal.prune_exports`
  (`celery beat` sends it every `LAL_EXPORT_PRUNE_MINUTES`, 15, to the cpu queue) and by every
  export run. A format that cannot be produced fails the
  job with the exporter's message. The direct in-request export and its preview are removed.
  The job exports the session as it is when the job runs; its result records that `revision` and
  the `requested_revision` of the request.
  A request for an unchanged session reuses a finished export only while its zip is still
  available (`infra.tasks.export_reusable`: not pruned, at least 60 s left); otherwise it gets a
  new export job (`reuse_done` of `TaskQueue.submit`).
- **Statelessness.** The API keeps no per-session or per-tab state between requests (ADR 0017);
  users, sequences, tabs, sessions and jobs are database rows, the queue is Redis, frames and
  exports are blobs. `tests/e2e/test_annotate_ui.py::test_two_api_processes_behind_a_round_robin_gateway`
  runs the whole UI scenario (login, opening, review, undo / redo, export, finish) with every
  request going to the next of two API processes.

## Consequences
- The API refuses to start without `LAL_DATABASE_URL`, `LAL_REDIS_URL`, `LAL_JWT_SECRET`,
  `LAL_SESSION_STORE=postgres` and `LAL_JOB_QUEUE=celery` (ADR 0003).
- A client that relied on the old paths or on `{"detail": ...}` errors must change.

## Implementation notes (moved from module docstrings, ADR 0045)

### `api/app.py`

```text
The FastAPI application: pages, /api/v1, /healthz, /readyz (docs/adr/0016-0018).

    GET  /, /login, /annotate?sid=   pages (data only through /api/v1, after login)
    GET  /static/...                 vendored three.js and font, client.js
    GET  /api/v1/docs                OpenAPI UI (schema: /api/v1/openapi.json)

The API holds no per-session state between requests: users, sequences, tabs, sessions and jobs are
rows in PostgreSQL, the queue is Redis (Celery), frames and exports are in BlobStores. Any number
of API processes can serve the same users behind a load balancer. It therefore needs
LAL_DATABASE_URL, LAL_REDIS_URL, LAL_JWT_SECRET, LAL_SESSION_STORE=postgres and LAL_JOB_QUEUE=celery
(the workers read the same settings).
```

### `api/errors.py`

```text
One error shape for every response that is not 2xx (docs/adr/0018):

    {"error": {"code": "not_found", "message": "unknown tab 1a2b", "details": null}}

`code` is stable and meant for programs; `message` is for people; `details` is optional structured
data (validation errors list the fields). Unexpected exceptions are logged and answered with 500
"internal_error" without internals.
```
