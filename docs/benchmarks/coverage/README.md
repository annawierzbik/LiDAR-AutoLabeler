# Code coverage: unit tests and all test levels (without gpu and smoke)

Measured on 2026-12-09 at commit `c99fe7a` (application and tests unchanged), Windows 11, Python 3.11,
coverage.py 7.10.7 with branch measurement, services of `docker-compose.db.yml` (PostgreSQL, Redis,
MinIO) plus the SeaweedFS of `tests/s3compat/docker-compose.s3compat.yml` for the S3 compatibility tests.
Measured packages: common, ingestion, detection, tracking, verification, export, pipeline, infra, api,
evaluation (64 files, every file of these packages is in the report, also files no test imports).

| run | command | result |
|---|---|---|
| unit | `pytest` (default markers: not gpu, e2e, postgres, worker, s3, smoke) | 538 passed |
| all levels | `pytest -m "not gpu and not smoke"` (unit, postgres, worker, s3, e2e) | 699 passed, 1 skipped |

## Per package

Statements and branches covered, in percent. "branches" = number of branch destinations (coverage.py).

| package | statements | unit: stmt % | unit: branch % | all levels: stmt % | all levels: branch % | branches |
|---|---|---|---|---|---|---|
| common | 119 | 97.5 | 93.8 | 99.2 | 96.9 | 32 |
| ingestion | 188 | 97.9 | 90.5 | 97.9 | 90.5 | 42 |
| detection | 139 | 63.3 | 53.3 | 63.3 | 53.3 | 30 |
| tracking | 171 | 98.8 | 95.8 | 98.8 | 95.8 | 48 |
| verification | 608 | 96.2 | 94.2 | 97.4 | 95.5 | 154 |
| export | 176 | 97.2 | 87.5 | 98.3 | 91.7 | 48 |
| pipeline | 217 | 87.6 | 75.9 | 88.9 | 79.3 | 58 |
| infra | 1844 | 52.3 | 25.7 | 91.4 | 79.8 | 366 |
| api | 667 | 13.3 | 0.0 | 96.6 | 90.2 | 82 |
| evaluation | 289 | 81.7 | 77.3 | 81.7 | 77.3 | 88 |
| **TOTAL** | 4418 | 63.2 | 55.2 | 92.4 | 84.6 | 948 |

coverage.py's own combined figure (statements and branches together, as in the text reports): unit
61.78 %, all levels 91.04 %.

* **detection** stays at 63 %: `detection/detector.py` (31.9 %) is exercised by the gpu tests, which are
  excluded here (they need CUDA, OpenPCDet and the weights).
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
`coverage combine` (all levels: 59 data files; unit: 1, the unit tests start no measured Python child).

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
