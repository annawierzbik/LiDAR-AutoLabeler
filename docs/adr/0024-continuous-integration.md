# 0024 Continuous integration (GitHub Actions)

Status: accepted (phase 6)

## Decision
`.github/workflows/ci.yml`, on every push to `main` and every pull request, Python 3.11.9 on
`ubuntu-24.04`, four jobs:

| job | what | installs |
|---|---|---|
| `lint` | `ruff check .` (ruff 0.17.2, the version used locally) | ruff |
| `unit` | `pytest` (the default selection: no gpu, e2e, postgres, worker, s3, smoke) in random order (pytest-randomly; the seed is in the log) | `deploy/requirements-app.txt`, `requirements-dev.txt`, `requirements-ci.txt` |
| `integration` | `pytest -m "(postgres or worker) and not e2e and not s3"` against the service containers `postgres:16.4-alpine` and `redis:7.4.1-alpine`, with real Celery worker processes; `LAL_REQUIRE_SYMLINKS=1` makes the symlink-escape test of folder registration fail instead of skipping (it can only run where symlinks can be made: Linux, not this Windows machine) | same |
| `images` | `docker compose config` refuses to run without the secrets and is valid with them (all profiles); builds the app image and the MinIO image; the app image imports and passes `pip check` | Docker |

`requirements-ci.txt` holds what the tests import beyond the app image (httpx, numba, llvmlite,
PyYAML), pinned to the versions of the local venv.

## What CI does not cover, and why
- **The worker-gpu image** is not built: it needs about 14 GB (CUDA devel image, torch cu124,
  OpenPCDet build), more than the free disk of a hosted runner. It is built and tested locally
  (`python scripts/smoke_stack.py --gpu`).
- **Tests that need torch, OpenPCDet or the weights** skip without them (checked in a Linux
  container with exactly the CI requirements: 4 unit tests about the torch-based KITTI evaluation
  and the OpenPCDet configs, 2 unit tests and 1 integration test that build from the detection
  cache of real weights) and `gpu`-marked tests are deselected. They run locally.
- **e2e** (Chromium) and **s3** (MinIO built from source, SeaweedFS) are not in CI yet; they run
  locally with docker-compose.db.yml. The smoke test of the deployment stack is local only.

## Consequences
- The workflow has been checked by running each job's commands in a `python:3.11.9-slim-bookworm`
  container (integration against the services of docker-compose.db.yml); its first run on
  GitHub happens with the next push.
