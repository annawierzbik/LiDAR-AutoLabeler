"""Celery application and worker side of the job queue (LAL_JOB_QUEUE=celery, docs/adr/0015).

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
"""
from __future__ import annotations

import logging
import socket
import sys
import threading
import time

from celery import Celery
from celery.signals import setup_logging, worker_ready

from infra.observability import (
    GPU_JOBS_RUNNING,
    configure_logging,
    job_id_var,
    observe_job,
    request_id_var,
    start_metrics_server,
)
from infra.settings import RemovedSetting, get_settings

log = logging.getLogger(__name__)
try:
    settings = get_settings()
except RemovedSetting as exc:                 # a readable message instead of a traceback
    print(f"ERROR: {exc}", file=sys.stderr)
    raise SystemExit(2) from None

app = Celery("lal", broker=settings.redis_url or "redis://127.0.0.1:56379/0")
app.conf.update(
    task_acks_late=True,                     # acknowledge after the task: a dead worker's job is delivered again
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,            # take one job at a time
    broker_transport_options={"visibility_timeout": settings.celery_visibility_timeout},
    broker_connection_retry_on_startup=True,
    task_default_queue="cpu",
    task_ignore_result=True,                 # results live in the jobs table
    worker_hijack_root_logger=False,
    beat_schedule={
        "prune-exports": {"task": "lal.prune_exports", "schedule": settings.export_prune_minutes * 60,
                          "options": {"queue": "cpu", "expires": settings.export_prune_minutes * 60}},
    },
)

_store = None


def job_store():
    global _store  # noqa: PLW0603  (one job store per worker process, made on first use)
    if _store is None:
        from infra.db import make_engine
        from infra.pg_jobs import PgJobStore

        if not settings.database_url:
            raise RuntimeError("LAL_JOB_QUEUE=celery needs LAL_DATABASE_URL (the jobs table)")
        _store = PgJobStore(make_engine(settings.database_url), stale_seconds=settings.job_stale_seconds,
                            max_attempts=settings.job_max_attempts)
    return _store


def dispatch(job_id: str, queue: str) -> None:
    app.send_task("lal.run_job", args=[job_id], queue=queue)


class _WorkerContext:
    """Progress and cancellation for one running job. A daemon thread writes the heartbeat every
    LAL_JOB_HEARTBEAT_SECONDS (also while the model loads); progress is written with it, so the
    table gets one write per interval, not one per frame. should_stop() reads the flag at the same
    rate."""

    keeps_detector = True       # a GPU worker holds one model at a time and keeps it between jobs

    def __init__(self, store, job_id: str, send=None) -> None:
        self.store, self.job_id, self.send = store, job_id, send or dispatch
        self.interval = settings.job_heartbeat_seconds
        self._progress, self._message = 0.0, None
        self._stop_seen = False
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._beat, daemon=True)
        self._thread.start()

    def _beat(self) -> None:
        while not self._done.wait(self.interval):
            try:
                self.store.heartbeat(self.job_id, self._progress, self._message)
                self._stop_seen = self._stop_seen or self.store.cancel_requested(self.job_id)
            except Exception:
                log.exception("heartbeat of job %s failed", self.job_id)

    def progress(self, fraction: float, message: str = "") -> None:
        self._progress = max(0.0, min(1.0, float(fraction)))
        if message:
            self._message = message

    def should_stop(self) -> bool:
        return self._stop_seen

    def submit(self, kind: str, payload: dict, title: str = "", reuse_done=None) -> str:
        from infra.celery_queue import CeleryTaskQueue

        return CeleryTaskQueue(self.store, send=self.send).submit(kind, payload, title, reuse_done)

    def close(self) -> None:
        self._done.set()
        self._thread.join(self.interval + 5)


def run_job(job_id: str, worker: str | None = None, store=None, send=None) -> str:
    """Run one job in this process; returns its final state (or "skipped" if it was not queued).
    `store`: the PgJobStore (default: the worker's, from LAL_DATABASE_URL); `send(job_id, queue)`:
    how follow-up jobs a task submits are dispatched (default: the broker)."""
    from infra.tasks import TASKS, JobCancelled, TaskFailed
    from infra.worker_detector import ModelUnavailable

    store = store or job_store()
    payload = store.start(job_id, worker or f"{socket.gethostname()}")
    if payload is None:
        return "skipped"
    kind = store.status(job_id).kind
    queue = TASKS[kind][0] if kind in TASKS else "?"
    tokens = (job_id_var.set(job_id), request_id_var.set(payload.get("request_id")))
    started = time.perf_counter()
    if queue == "gpu":
        GPU_JOBS_RUNNING.inc()
    log.info("job started", extra={"kind": kind, "queue": queue})
    ctx = _WorkerContext(store, job_id, send)
    state = "failed"
    try:
        result = TASKS[kind][1](payload, ctx)
        ctx.close()
        store.finish(job_id, result)
        state = "done"
    except JobCancelled as exc:
        ctx.close()
        store.cancelled(job_id, str(exc) or "cancelled")
        state = "cancelled"
    except (ModelUnavailable, TaskFailed) as exc:
        ctx.close()
        store.fail(job_id, str(exc))
    except Exception as exc:
        ctx.close()
        log.exception("job %s failed", job_id)
        store.fail(job_id, f"{type(exc).__name__}: {exc}")
    finally:
        seconds = time.perf_counter() - started
        if queue == "gpu":
            GPU_JOBS_RUNNING.dec()
        observe_job(kind, queue, state, seconds)
        log.info("job finished", extra={"kind": kind, "queue": queue, "state": state,
                                        "duration_ms": round(seconds * 1000, 1)})
        job_id_var.reset(tokens[0])
        request_id_var.reset(tokens[1])
    return state


@app.task(name="lal.run_job", bind=True)
def run_job_task(self, job_id: str) -> str:
    return run_job(job_id, self.request.hostname)


@app.task(name="lal.prune_exports")
def prune_exports_task() -> int:
    """Delete the export zips whose expiry has passed (LAL_EXPORT_TTL_HOURS after they were made)."""
    from infra.tasks import export_blobs, prune_exports

    gone = prune_exports(export_blobs(), time.time())
    if gone:
        log.info("deleted %d expired export(s)", len(gone))
    return len(gone)


@setup_logging.connect
def _logging(**_) -> None:
    """Workers and the scheduler log JSON lines like the API (LAL_LOG_FORMAT, docs/adr/0023)."""
    configure_logging()


@worker_ready.connect
def _metrics_on_start(sender=None, **_) -> None:  # noqa: ARG001  (Celery passes sender by keyword)
    try:
        if start_metrics_server(settings.metrics_port):
            log.info("metrics on port %s", settings.metrics_port)
    except Exception:
        log.exception("starting the metrics server failed")


@worker_ready.connect
def _recover_on_start(sender=None, **_) -> None:  # noqa: ARG001  (Celery passes sender by keyword)
    """A starting worker requeues jobs whose worker died and sends queued jobs again (a lost broker
    message must not leave a job queued forever; a duplicate message is harmless)."""
    try:
        from infra.worker_detector import (
            start_fingerprint_heartbeat,
            start_idle_release,
        )

        if start_fingerprint_heartbeat() is not None:   # only a worker that has weights publishes (and refreshes)
            start_idle_release()                        # and frees its model after LAL_DETECTOR_IDLE_SECONDS
    except Exception:
        log.exception("publishing the detector fingerprints failed")
    try:
        store = job_store()
        store.recover_stale()
        for job_id, queue in store.queued():
            dispatch(job_id, queue)
    except Exception:
        log.exception("recovering stale jobs failed")
