"""Structured logs and Prometheus metrics (docs/adr/0023).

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
"""
from __future__ import annotations

import contextvars
import json
import logging
import re
import sys
import time
import uuid

from prometheus_client import Counter, Gauge, Histogram
from prometheus_client.core import GaugeMetricFamily

request_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("request_id", default=None)
job_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("job_id", default=None)

_VALID_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def request_id_from(header: str | None) -> str:
    """The client's (or gateway's) request id if it is a sane token, else a new one."""
    return header if header and _VALID_ID.match(header) else uuid.uuid4().hex


# ------------------------------------------------------------------------- logs
_STANDARD = set(vars(logging.LogRecord("", 0, "", 0, "", (), None))) | {"message", "asctime", "taskName"}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        out = {"ts": round(record.created, 3), "level": record.levelname, "logger": record.name,
               "msg": record.getMessage(), "request_id": request_id_var.get(), "job_id": job_id_var.get()}
        for k, v in vars(record).items():                       # extra={...} of the call
            if k not in _STANDARD and k not in out:
                out[k] = v if isinstance(v, (str, int, float, bool, type(None))) else str(v)
        if record.exc_info:
            out["exc"] = self.formatException(record.exc_info)
        return json.dumps(out, ensure_ascii=False)


class _TextFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        ids = " ".join(f"{k}={v}" for k, v in (("request", request_id_var.get()), ("job", job_id_var.get())) if v)
        return super().format(record) + (f" [{ids}]" if ids else "")


def configure_logging(fmt: str | None = None, level: str | None = None) -> None:
    """Root logger -> stdout in `fmt` (LAL_LOG_FORMAT). uvicorn's loggers propagate to it and its
    access log is replaced by the API's request log line."""
    from infra.settings import get_settings

    s = get_settings()
    fmt, level = fmt or s.log_format, level or s.log_level
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter() if fmt == "json" else
                         _TextFormatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level.upper())
    for name in ("uvicorn", "uvicorn.error", "celery", "kombu"):
        lg = logging.getLogger(name)
        lg.handlers[:] = []
        lg.propagate = True
    logging.getLogger("uvicorn.access").disabled = True


# ---------------------------------------------------------------------- metrics
REQUEST_SECONDS = Histogram("lal_http_request_duration_seconds", "API request latency",
                            ["method", "route", "status"],
                            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30))
JOB_SECONDS = Histogram("lal_job_duration_seconds", "Run time of a job in a worker", ["kind", "queue", "state"],
                        buckets=(0.1, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600, 1800))
GPU_JOBS = Counter("lal_gpu_jobs_total", "Jobs run on the gpu queue", ["kind", "state"])
GPU_JOBS_RUNNING = Gauge("lal_gpu_jobs_running", "gpu-queue jobs running in this worker")


class QueueCollector:
    """lal_queue_length{queue,state}: queued / running / cancelling jobs per queue, read from the
    jobs table when Prometheus scrapes (the table is the queue's state, ADR 0015; every API replica
    reports the same numbers)."""

    def __init__(self, engine) -> None:
        self.engine = engine

    def collect(self):
        from sqlalchemy import func, select

        from infra.db import JobRow

        g = GaugeMetricFamily("lal_queue_length", "Jobs waiting or running, per queue", labels=["queue", "state"])
        with self.engine.connect() as c:
            rows = c.execute(select(JobRow.queue, JobRow.state, func.count())
                             .where(JobRow.state.in_(("queued", "running", "cancelling")))
                             .group_by(JobRow.queue, JobRow.state)).all()
        counts = {(q, s): n for q, s, n in rows}
        for queue in ("cpu", "gpu"):
            for state in ("queued", "running", "cancelling"):
                g.add_metric([queue, state], counts.get((queue, state), 0))
        yield g


def observe_job(kind: str, queue: str, state: str, seconds: float) -> None:
    JOB_SECONDS.labels(kind, queue, state).observe(seconds)
    if queue == "gpu":
        GPU_JOBS.labels(kind, state).inc()


def start_metrics_server(port: int | None) -> bool:
    """A worker's /metrics on `port` (LAL_METRICS_PORT); False when not configured."""
    if not port:
        return False
    from prometheus_client import start_http_server

    start_http_server(int(port))
    return True


def now() -> float:
    return time.perf_counter()
