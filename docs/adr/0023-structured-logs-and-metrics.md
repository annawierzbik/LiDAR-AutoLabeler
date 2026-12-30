# 0023 Structured logs with request and job ids; Prometheus metrics

Status: accepted (phase 6)

## Decision
- **Logs** (`infra/observability.py`): every process logs one JSON object per line to stdout
  (`LAL_LOG_FORMAT=json`, the default; `text` for reading in a console): `ts`, `level`, `logger`,
  `msg`, `request_id`, `job_id` and the `extra` fields of the call. The API (`app_factory`,
  `scripts.web`) and Celery workers / the scheduler (`setup_logging` signal) configure it;
  uvicorn's loggers propagate to it and its access log is replaced by one `request` line per
  request (`method`, `route` template, `status`, `duration_ms`).
- **Ids**: nginx makes `$request_id`, sends it as `X-Request-ID` and logs it in its own JSON
  access line; the API keeps a sane incoming id (`[A-Za-z0-9._-]{1,64}`) or makes one, answers it
  in `X-Request-ID`, and every job submitted while serving the request carries it in its payload
  (`request_id`, not part of the dedupe key). A worker sets `job_id` and that `request_id` while
  it runs the job (`job started`, `job finished` with `kind`, `queue`, `state`, `duration_ms`);
  follow-up jobs it submits inherit the request id. One id therefore finds a request in the
  nginx, API and worker logs (tested in `tests/smoke`).
- **Metrics** (`prometheus_client`):

  | metric | type | where |
  |---|---|---|
  | `lal_http_request_duration_seconds{method,route,status}` | histogram | API |
  | `lal_queue_length{queue,state}` (queued, running, cancelling) | gauge, read from the `jobs` table at scrape time | API |
  | `lal_job_duration_seconds{kind,queue,state}` | histogram | worker |
  | `lal_gpu_jobs_total{kind,state}` | counter of gpu-queue jobs | worker |
  | `lal_gpu_jobs_running` | gauge | worker |

  The API serves `/metrics` on its own port; nginx answers 404 for it. A worker serves
  `/metrics` on `LAL_METRICS_PORT` (9100 in docker-compose.yml) from an HTTP server thread.
  The queue length comes from the jobs table, the state of the queue (ADR 0015): every API
  replica reports the same values (aggregate with `max`).
- **Prometheus** (profile `monitoring`, `prom/prometheus:v3.5.0`,
  `deploy/prometheus/prometheus.yml`) finds every replica of `api`, `worker-cpu` and `worker-gpu`
  through Docker's DNS (`dns_sd_configs`, type A), so scaled services are scraped without a
  config change. No published port.

## Consequences
- Per-process metrics: counters restart with a worker; use `rate()` / `increase()`.
- The scheduler and the one-shot migration log JSON but serve no metrics.
- Logs go to stdout only; collecting them (Loki, ELK) is the deployment's choice.

## Implementation notes (moved from module docstrings, ADR 0045)

### `infra/observability.py`

```text
Structured logs and Prometheus metrics (docs/adr/0023).

Logs: one JSON object per line (LAL_LOG_FORMAT=json, the default; `text` for a human-readable
console) with `ts`, `level`, `logger`, `msg`, the `request_id` of the HTTP request being served
and the `job_id` of the job being run, plus any `extra` fields. The API takes the request id from
the `X-Request-ID` header (nginx sets one) or makes one, answers it in the same header, stores it
in the payload of every job the request submits, and a worker running that job logs with both ids
(also in follow-up jobs the job submits).

Metrics (prometheus_client):
    lal_http_request_duration_seconds{method,route,status}   histogram, API
    lal_queue_length{queue,state}                            gauge from the jobs table (API, at scrape)
    lal_job_duration_seconds{kind,queue,state}               histogram, worker
    lal_gpu_jobs_total{kind,state}                           counter, gpu-queue jobs, worker
    lal_gpu_jobs_running                                     gauge, worker
The API serves them at /metrics (not through the gateway); a worker serves them on
LAL_METRICS_PORT (an HTTP server thread) when that is set.
```
