# Code coverage: unit tests and all test levels (without gpu and smoke)

Measured on 2026-12-29 at commit `fe99def` (state after ADR 0040-0043; application and tests unchanged
since then), Windows 11, Python 3.11, coverage.py 7.10.7 with branch measurement, services of
`docker-compose.db.yml` (PostgreSQL, Redis, MinIO) plus the SeaweedFS of
`tests/s3compat/docker-compose.s3compat.yml` for the S3 compatibility tests. Measured packages: common,
ingestion, detection, tracking, verification, export, pipeline, infra, api, evaluation (67 files, every
file of these packages is in the report, also files no test imports). The previous measurement
(2026-12-09, `c99fe7a`, 64 files, 4418 statements): git history of this folder.

| run | command | result |
|---|---|---|
| unit | `pytest` (default markers: not gpu, e2e, postgres, worker, s3, smoke) | 630 passed |
| all levels | `pytest -m "not gpu and not smoke"` (unit, postgres, worker, s3, e2e) | 808 passed, 1 skipped, 1 failed (+ 1 teardown error of the same test) |

The failed test is `tests/e2e/test_user_study_rehearsal.py::test_rehearsal_of_one_participant`: the
export shows 9 instead of 10 boxes and the browser logs a 409. It is flaky, not caused by this state:
run alone it failed 2 of 3 times both here and at `371e796` (before ADR 0043). Its coverage up to the
failing step is included. The skipped test needs the privilege to create symbolic links (runs in CI).

## Per package

Statements and branches covered, in percent. "branches" = number of branch destinations (coverage.py);
"combined" = statements and branches together, coverage.py's own figure.

| package | statements | branches | unit: stmt % | unit: branch % | all levels: stmt % | all levels: branch % | combined: unit % | combined: all levels % |
|---|---|---|---|---|---|---|---|---|
| common | 119 | 32 | 99.2 | 96.9 | 99.2 | 96.9 | 98.7 | 98.7 |
| ingestion | 193 | 42 | 97.9 | 90.5 | 97.9 | 90.5 | 96.6 | 96.6 |
| detection | 263 | 60 | 75.3 | 68.3 | 76.0 | 70.0 | 74.0 | 74.9 |
| tracking | 171 | 48 | 98.8 | 95.8 | 98.8 | 95.8 | 98.2 | 98.2 |
| verification | 729 | 188 | 96.4 | 93.1 | 97.0 | 94.1 | 95.7 | 96.4 |
| export | 176 | 48 | 98.3 | 91.7 | 98.3 | 91.7 | 96.9 | 96.9 |
| pipeline | 364 | 96 | 86.8 | 76.0 | 90.4 | 81.2 | 84.6 | 88.5 |
| infra | 2061 | 404 | 55.4 | 28.7 | 91.9 | 81.7 | 51.0 | 90.3 |
| api | 735 | 98 | 12.1 | 0.0 | 95.1 | 89.8 | 10.7 | 94.5 |
| evaluation | 290 | 88 | 86.9 | 80.7 | 86.9 | 80.7 | 85.4 | 85.4 |
| **TOTAL** | 5101 | 1104 | 65.7 | 57.5 | 92.7 | 85.6 | 64.2 | 91.5 |

coverage.py's own combined figure for the whole report: unit 64.21 %, all levels 91.47 %.

* **detection** is at 76 %: `detection/detector.py` (32.1 %) is exercised by the gpu tests, which are
  excluded here (they need CUDA, OpenPCDet and the weights); the model registry of ADR 0040 is covered.
* **api** and **infra** are covered mostly by the postgres, worker, s3 and e2e levels: the API runs in
  uvicorn processes of the e2e tests, Celery workers and beat run as separate processes. Those processes
  are measured too (see below); without them these two packages would be underestimated.
* **evaluation** is the same on both levels: only unit tests reach it.

## Files
* `coverage_unit.txt`, `coverage_all.txt`: `coverage report` per file (statements, missed, branches,
  partial branches, combined percentage).
* `coverage_unit.json`, `coverage_all.json`: `coverage json` (per file: executed and missing lines and
  branches, summaries).
* `summary.json`: the per-package numbers of the table (`make_tables.py`).
* `coveragerc`, `subprocess_hook.py`, `make_tables.py`: how it was measured.

## Method: child processes
Every Python process of the test run measures itself: pytest, `tests/e2e/app_server.py` (uvicorn),
`tests/e2e/worker.py` and the Celery workers and beat of `tests/test_worker`. A `.pth` file in the
venv's site-packages (not in the repository) runs `subprocess_hook.py` at interpreter start when
`COVERAGE_PROCESS_START` is set; the hook calls `coverage.process_startup()` with `coveragerc`
(`branch = True`, `parallel = True`), so each process writes its own data file, joined afterwards with
`coverage combine` (all levels: 72 data files; unit: 2).

The tests stop their child processes with `Popen.terminate()`, which on Windows ends a process without
running `atexit`, where coverage normally saves. The hook therefore also saves the data every 2 s from a
daemon thread; the last up to 2 s before a process is terminated can be missed. Checked: on
tests/test_tracking + tests/test_verification the hook gives exactly the numbers of `coverage run`
(3751 statements, 866 branches, 38.88 %), and a child ended with `terminate()` after 8 s leaves its data.
A first attempt without a working periodic save produced one data file (pytest only).

To reproduce (with the services running):

```
pip install -r requirements-dev.txt
echo import os; exec(open(os.environ["LAL_COV_HOOK"]).read(), {"__name__": "lal_coverage_hook"}) if os.environ.get("COVERAGE_PROCESS_START") and os.environ.get("LAL_COV_HOOK") else None > venv/Lib/site-packages/zz_lal_coverage_hook.pth
set COVERAGE_PROCESS_START=<repo>/docs/benchmarks/coverage/coveragerc
set LAL_COV_HOOK=<repo>/docs/benchmarks/coverage/subprocess_hook.py
set COVERAGE_FILE=<empty folder>/.coverage
python -m pytest -p no:cacheprovider -m "not gpu and not smoke"
python -m coverage combine --rcfile=docs/benchmarks/coverage/coveragerc --data-file=<folder>/.coverage <folder>
python -m coverage report --rcfile=docs/benchmarks/coverage/coveragerc --data-file=<folder>/.coverage
```

Limits: one run per level; the tests run in random order (pytest-randomly), which does not change
which code runs but may change timing-dependent paths; gpu and smoke levels are not included.
