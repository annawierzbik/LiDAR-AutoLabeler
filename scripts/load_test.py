"""Load tests (docs/adr/0025). Raw results are written as CSV; a summary is printed.

1. N simulated annotators against a running API (through the gateway):

    python scripts/smoke_stack.py --up-only --env LAL_LOGIN_RATE=600r/m    # a stack to test against
    python scripts/load_test.py annotators --url https://localhost:8443 --admin-password <pw> \\
        --users 10 --duration 60 --out results/load/annotators.csv

   Each annotator is a user of its own (made by the admin): it logs in, uploads a small sequence,
   opens it in manual mode (cpu queue) and then, until --duration is over, repeats a review mix:
   read the state of a random frame, load its points, add a box, undo it, send the heartbeat, with
   --think seconds between requests. One CSV row per request: start time, user, operation, HTTP
   status, latency.

2. Throughput of the cpu queue for 1, 2 and 4 workers (local Celery processes, solo pool):

    docker compose -f docker-compose.db.yml up -d
    python scripts/load_test.py queue --workers 1,2,4 --jobs 40 --out results/load/queue.csv

   For every worker count: a fresh throw-away database, k worker processes on the cpu queue,
   --jobs export jobs of one session (--frames frames x --boxes boxes) submitted at once, timed
   until all are done. One CSV row per job: workers, job id, worker, submitted / started /
   finished times; the summary gives jobs per second from the first submit to the last finish.
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import random
import secrets
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    k = (len(s) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


# =============================================================================== annotators
def frames_zip(n: int, points: int, seed: int) -> bytes:
    import numpy as np

    rng = np.random.default_rng(seed)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for i in range(n):
            z.writestr(f"load/{i:06d}.bin", rng.uniform(-40, 40, (points, 4)).astype("<f4").tobytes())
    return buf.getvalue()


class Annotator(threading.Thread):
    def __init__(self, url: str, name: str, password: str, args, rows: list, lock: threading.Lock) -> None:
        super().__init__(name=name, daemon=True)
        self.url, self.username, self.password, self.args = url, name, password, args
        self.rows, self.lock, self.error = rows, lock, None

    def record(self, op: str, started: float, status: int, seconds: float) -> None:
        with self.lock:
            self.rows.append({"t": f"{started:.3f}", "user": self.username, "op": op, "status": status,
                              "latency_ms": f"{seconds * 1000:.2f}"})

    def call(self, client, op: str, method: str, path: str, **kw):
        started, t0 = time.time(), time.perf_counter()
        r = client.request(method, path, **kw)
        self.record(op, started, r.status_code, time.perf_counter() - t0)
        return r

    def run(self) -> None:
        import httpx

        a = self.args
        try:
            with httpx.Client(base_url=self.url, verify=not a.insecure, timeout=60) as c:
                while True:                                   # the gateway limits logins per address
                    r = self.call(c, "login", "POST", "/api/v1/auth/login",
                                  json={"username": self.username, "password": self.password})
                    if r.status_code != 429:
                        break
                    time.sleep(float(r.headers.get("retry-after", "5")))
                r.raise_for_status()
                c.headers.update({"X-CSRF-Token": c.cookies["lal_csrf"], "X-Client-Id": f"load-{self.username}"})
                data = frames_zip(a.frames, a.points, hash(self.username) % 1000)
                r = self.call(c, "upload", "POST", f"/api/v1/sequences/upload?name={self.username}", content=data,
                              headers={"Content-Type": "application/zip"})
                r.raise_for_status()
                r = self.call(c, "open", "POST", "/api/v1/tabs", json={"sequence_id": r.json()["id"], "mode": "manual"})
                r.raise_for_status()
                sid = r.json()["sid"]
                deadline = time.time() + 120
                while self.call(c, "tab_status", "GET", f"/api/v1/tabs/{sid}").json()["status"] != "ready":
                    if time.time() > deadline:
                        raise RuntimeError("the session did not open in 120 s")
                    time.sleep(0.5)
                rng = random.Random(self.username)
                end = time.time() + a.duration
                while time.time() < end:
                    f = rng.randrange(a.frames)
                    self.call(c, "state", "GET", f"/api/v1/tabs/{sid}/state?frame={f}")
                    self.call(c, "points", "GET", f"/api/v1/tabs/{sid}/points/{f}")
                    self.call(c, "add", "POST", f"/api/v1/tabs/{sid}/action", json={"name": "add", "frame": f, "label": "Car"})
                    self.call(c, "undo", "POST", f"/api/v1/tabs/{sid}/action", json={"name": "undo", "frame": f})
                    self.call(c, "heartbeat", "POST", f"/api/v1/tabs/{sid}/heartbeat")
                    time.sleep(a.think)
                self.call(c, "finish", "POST", f"/api/v1/tabs/{sid}/finish")
        except Exception as exc:  # noqa: BLE001  (reported in the summary)
            self.error = f"{type(exc).__name__}: {exc}"


def annotators(a) -> int:
    import httpx

    url = a.url.rstrip("/")
    with httpx.Client(base_url=url, verify=not a.insecure, timeout=30) as admin:
        admin.post("/api/v1/auth/login", json={"username": a.admin_user, "password": a.admin_password}).raise_for_status()
        admin.headers["X-CSRF-Token"] = admin.cookies["lal_csrf"]
        run = uuid.uuid4().hex[:6]
        users = []
        for i in range(a.users):
            name, pw = f"load-{run}-{i}", secrets.token_urlsafe(16)
            admin.post("/api/v1/users", json={"username": name, "password": pw, "role": "annotator"}).raise_for_status()
            users.append((name, pw))
    rows: list[dict] = []
    lock = threading.Lock()
    threads = [Annotator(url, n, p, a, rows, lock) for n, p in users]
    t0 = time.time()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.time() - t0
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["t", "user", "op", "status", "latency_ms"])
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["t"]))
    print(f"{a.users} annotators, {a.duration} s review each, wall {wall:.1f} s, {len(rows)} requests -> {out}")
    review = [r for r in rows if r["op"] in ("state", "points", "add", "undo", "heartbeat")]
    if review:
        span = max(float(r["t"]) for r in review) - min(float(r["t"]) for r in review)
        print(f"review requests: {len(review)} in {span:.1f} s = {len(review) / max(span, 1e-9):.1f} req/s")
    print(f"{'op':<11}{'n':>6}{'non-2xx':>9}{'p50 ms':>9}{'p95 ms':>9}{'p99 ms':>9}{'max ms':>9}")
    for op in ("login", "upload", "open", "tab_status", "state", "points", "add", "undo", "heartbeat", "finish"):
        sel = [r for r in rows if r["op"] == op]
        if not sel:
            continue
        lat = [float(r["latency_ms"]) for r in sel]
        bad = sum(1 for r in sel if not 200 <= int(r["status"]) < 300)
        print(f"{op:<11}{len(sel):>6}{bad:>9}{percentile(lat, .5):>9.1f}{percentile(lat, .95):>9.1f}"
              f"{percentile(lat, .99):>9.1f}{max(lat):>9.1f}")
    failed = [t for t in threads if t.error]
    for t in failed:
        print(f"annotator {t.username} stopped: {t.error}")
    return 1 if failed else 0


# ==================================================================================== queue
def queue(a) -> int:
    from sqlalchemy import create_engine, select, text

    from common.boxes import BoundingBox3D
    from infra.celery_queue import CeleryTaskQueue
    from infra.db import JobRow
    from infra.migrate import upgrade
    from infra.pg_jobs import PgJobStore
    from infra.pg_sessions import PgSessionStore
    from pipeline.session_builder import make_args
    from verification.session import AnnotationSession

    rows, summary = [], []
    for k in [int(x) for x in a.workers.split(",")]:
        admin = create_engine(a.db_admin_url, isolation_level="AUTOCOMMIT")
        name = f"lal_load_{uuid.uuid4().hex[:8]}"
        with admin.connect() as c:
            c.execute(text(f'CREATE DATABASE "{name}"'))
        db_url = a.db_admin_url.rsplit("/", 1)[0] + f"/{name}"
        work = Path(tempfile.mkdtemp(prefix="lal-load-"))
        procs = []
        try:
            upgrade(db_url)
            import redis

            redis.Redis.from_url(a.redis_url).flushdb()
            engine = create_engine(db_url)
            folder = work / "frames"
            folder.mkdir()
            import numpy as np

            rng = np.random.default_rng(0)
            for i in range(a.frames):
                rng.uniform(-40, 40, (200, 4)).astype("<f4").tofile(folder / f"{i:06d}.bin")
            per_frame = [[BoundingBox3D(float(j), 0.0, -1.0, 4.0, 1.8, 1.5, 0.0, "Car", 0.9, j) for j in range(a.boxes)]
                         for _ in range(a.frames)]
            session = AnnotationSession.from_tracking("load", per_frame, "assisted")
            for f in range(a.frames):                          # reviewed, so every frame is exported
                for j in range(a.boxes):
                    session.accept(f, j)
            PgSessionStore(engine).create("load_session", session)
            env = {**os.environ, "LAL_JOB_QUEUE": "celery", "LAL_REDIS_URL": a.redis_url, "LAL_DATABASE_URL": db_url,
                   "LAL_SESSION_STORE": "postgres", "LAL_RESULTS_DIR": str(work / "results"), "LAL_LOG_FORMAT": "json",
                   "LAL_LOG_LEVEL": "WARNING", "PYTHONUNBUFFERED": "1"}
            for w in range(k):
                log = (work / f"worker{w}.log").open("wb")
                procs.append((subprocess.Popen(
                    [sys.executable, "-m", "celery", "-A", "infra.celery_app", "worker", "-Q", "cpu", "-P", "solo",
                     "-n", f"cpu{w}@load", "--without-gossip", "--without-mingle", "--without-heartbeat"],
                    cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT), log))
            from celery import Celery

            sender = Celery("lal-load", broker=a.redis_url)
            store = PgJobStore(engine, stale_seconds=600)
            q = CeleryTaskQueue(store, send=lambda job_id, qu, s=sender: s.send_task("lal.run_job", args=[job_id], queue=qu))
            seq = vars(make_args(folder=str(folder)))
            time.sleep(a.warmup)                             # workers connect and import before the clock starts
            submitted = {}
            t0 = time.time()
            for i in range(a.jobs):
                jid = q.submit("export", {"session_key": "load_session", "revision": session.revision, "sequence": seq,
                                          "format": "lidar", "include_unreviewed": False, "include_empty": False,
                                          "nonce": i}, title=f"load {i}")
                submitted[jid] = time.time()
            deadline = time.time() + a.timeout
            while True:
                with engine.connect() as c:
                    states = dict(c.execute(select(JobRow.id, JobRow.state).where(JobRow.id.in_(list(submitted)))).all())
                if all(s in ("done", "failed", "cancelled") for s in states.values()):
                    break
                if time.time() > deadline:
                    raise RuntimeError(f"{k} worker(s): jobs not finished after {a.timeout} s: {states}")
                time.sleep(0.05)
            with engine.connect() as c:
                done = c.execute(select(JobRow.id, JobRow.state, JobRow.worker, JobRow.started_at, JobRow.finished_at)
                                 .where(JobRow.id.in_(list(submitted)))).all()
            finish = max(r.finished_at.timestamp() for r in done)
            for r in done:
                rows.append({"workers": k, "job_id": r.id, "state": r.state, "worker": r.worker,
                             "submitted": f"{submitted[r.id]:.3f}", "started": f"{r.started_at.timestamp():.3f}",
                             "finished": f"{r.finished_at.timestamp():.3f}",
                             "run_ms": f"{(r.finished_at - r.started_at).total_seconds() * 1000:.1f}"})
            wall = finish - t0
            runs = [(r.finished_at - r.started_at).total_seconds() for r in done]
            failed = sum(1 for r in done if r.state != "done")
            summary.append((k, len(done), failed, wall, len(done) / wall, statistics.median(runs),
                            len({r.worker for r in done})))
            engine.dispose()
        finally:
            for p, log in procs:
                p.terminate()
                try:
                    p.wait(15)
                except subprocess.TimeoutExpired:
                    p.kill()
                log.close()
            with admin.connect() as c:
                c.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
            admin.dispose()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["workers", "job_id", "state", "worker", "submitted", "started", "finished", "run_ms"])
        w.writeheader()
        w.writerows(rows)
    print(f"export jobs of one session ({a.frames} frames x {a.boxes} boxes) -> {out}")
    print(f"{'workers':>7}{'jobs':>6}{'failed':>8}{'wall s':>9}{'jobs/s':>8}{'median job s':>14}{'workers used':>14}")
    for k, n, bad, wall, rate, med, used in summary:
        print(f"{k:>7}{n:>6}{bad:>8}{wall:>9.2f}{rate:>8.2f}{med:>14.3f}{used:>14}")
    return 1 if any(s[2] for s in summary) else 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    an = sub.add_parser("annotators")
    an.add_argument("--url", required=True)
    an.add_argument("--admin-user", default="admin")
    an.add_argument("--admin-password", default=os.environ.get("LAL_LOAD_ADMIN_PASSWORD"))
    an.add_argument("--users", type=int, default=10)
    an.add_argument("--duration", type=float, default=60, help="seconds of review per annotator")
    an.add_argument("--think", type=float, default=0.2, help="seconds between two review rounds")
    an.add_argument("--frames", type=int, default=20)
    an.add_argument("--points", type=int, default=20000, help="points per frame")
    an.add_argument("--insecure", action="store_true", help="accept a self-signed certificate")
    an.add_argument("--out", default=str(ROOT / "results" / "load" / "annotators.csv"))
    qu = sub.add_parser("queue")
    qu.add_argument("--workers", default="1,2,4")
    qu.add_argument("--jobs", type=int, default=40)
    qu.add_argument("--frames", type=int, default=200)
    qu.add_argument("--boxes", type=int, default=20)
    qu.add_argument("--warmup", type=float, default=8.0)
    qu.add_argument("--timeout", type=float, default=900)
    qu.add_argument("--db-admin-url", default=os.environ.get(
        "LAL_TEST_DATABASE_URL", "postgresql+psycopg://lal:lal_local@127.0.0.1:55432/lal"))
    qu.add_argument("--redis-url", default=os.environ.get("LAL_LOAD_REDIS_URL", "redis://127.0.0.1:56379/6"))
    qu.add_argument("--out", default=str(ROOT / "results" / "load" / "queue.csv"))
    a = p.parse_args(argv)
    if a.mode == "annotators" and not a.admin_password:
        p.error("--admin-password (or LAL_LOAD_ADMIN_PASSWORD) is needed")
    return annotators(a) if a.mode == "annotators" else queue(a)


if __name__ == "__main__":
    sys.exit(main())
