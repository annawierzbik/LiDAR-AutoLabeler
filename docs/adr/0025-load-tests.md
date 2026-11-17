# 0025 Load tests: simulated annotators and cpu-queue throughput

Status: accepted (phase 6)

## Decision
`scripts/load_test.py` measures two things and writes every raw measurement as CSV
(`docs/benchmarks/load/`); the summaries below were printed by the script from those rows.

- **`annotators`**: N users (made by the admin), each in its own thread with its own client
  through the gateway (`https://localhost:8443`): log in (retrying on 429), upload a sequence of
  20 synthetic frames of 20 000 points, open it in manual mode, then for `--duration` seconds
  repeat a review round — state of a random frame, its points, add a box, undo, heartbeat — with
  0.2 s between rounds; then finish. One row per request (start time, user, operation, status,
  latency).
- **`queue`**: for 1, 2 and 4 local Celery cpu workers (solo pool), a fresh database, one
  reviewed session of 200 frames x 20 boxes, 40 export jobs submitted at once, timed from the
  first submit to the last finish. One row per job.

## Results (2026-11-17, one Windows 11 machine: 12 logical CPUs, AMD family 25 model 97; Docker
Desktop with 12 CPUs / 15.2 GiB; load generator on the same machine; one run each)

cpu queue (`queue_cpu_workers.csv`), export jobs of about 0.1 s each:

| workers | jobs | wall s | jobs/s | median job s |
|---|---|---|---|---|
| 1 | 40 | 4.63 | 8.64 | 0.102 |
| 2 | 40 | 2.57 | 15.56 | 0.112 |
| 4 | 40 | 1.39 | 28.73 | 0.119 |

Annotators through nginx, smoke stack (`python scripts/smoke_stack.py --up-only --env
LAL_LOGIN_RATE=600r/m --env LAL_LOGIN_BURST=50 --env LAL_UPLOAD_MAX_BYTES=64000000`, fake
detector, MinIO, one worker-cpu), 45 s of review per annotator, no non-2xx answer in any run:

| annotators | API replicas | review req/s | state p50 / p95 ms | points p50 / p95 ms | add p50 / p95 ms |
|---|---|---|---|---|---|
| 1 | 1 | 13.7 | 16.5 / 25.8 | 8.8 / 11.9 | 63.3 / 68.0 |
| 5 | 1 | 56.0 | 21.1 / 68.3 | 21.2 / 54.6 | 83.4 / 130.1 |
| 10 | 1 | 57.7 | 131.6 / 179.1 | 89.4 / 124.3 | 163.2 / 213.7 |
| 10 | 2 | 104.1 | 22.5 / 104.4 | 18.4 / 81.4 | 73.0 / 162.1 |

## Reading
- The cpu queue scales almost linearly with workers for short jobs (8.6 -> 15.6 -> 28.7 jobs/s);
  the per-job time grows a little (0.102 -> 0.119 s) as the workers share the database.
- One API replica (one uvicorn process) saturates at about 57 review requests/s: from 5 to 10
  annotators the throughput stays flat and the latency rises about sixfold. A second replica
  (`--scale api=2`) almost doubles the throughput (104 req/s) and brings the median latency
  back to the 1-replica, 5-annotator level: the API is stateless (ADR 0017, 0018), so replicas are
  the scaling unit.
- Limits: everything (stack, Docker VM, load generator) shares one machine; one run per point;
  synthetic sequences and a fake detector; the review mix is fixed. The numbers compare
  configurations on this machine; they are not capacity figures for a server.
