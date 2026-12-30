"""Bring the deployment stack up, test it through nginx at https://localhost, tear it down.

    python scripts/smoke_stack.py                 # fake detector (tests/smoke/docker-compose.smoke.yml)
    python scripts/smoke_stack.py --keep          # leave the stack running afterwards
    python scripts/smoke_stack.py --ops           # also the ops layer (pgAdmin, Grafana, ops hosts)
    python scripts/smoke_stack.py --gpu           # the real GPU worker (--profile gpu) instead of the
                                                  # fake one, on 6 frames of KITTI tracking 0000
                                                  # (data/raw): only when no experiment uses the GPU
    python scripts/smoke_stack.py --study         # the user-study stack (study/docker-compose.study.yml, real
                                                  # GPU worker with pointpillars_clean, ADR 0042): fragments
                                                  # from KITTI, setup_user_study setup and dump in the API
                                                  # container, instead of tests/smoke

Steps: random secrets in a temporary .env (nothing is written into the repository), a self-signed
certificate for localhost, `docker compose up -d --build` of docker-compose.yml (+ the test-only
override with a fake-detector worker on the gpu queue), wait until api and nginx are healthy,
create the user "admin", run tests/smoke (pytest -m smoke: gateway, the browser scenario of two
users, worker-cpu scaled to 3, the login rate limit), then `docker compose down -v` (also on
failure, unless --keep). Exit code: the tests' exit code (or 1 if the stack did not come up).
Needs Docker with Compose, openssl, and requirements-dev.txt with Chromium for Playwright.
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

UPLOAD_MAX_BYTES = 1_000_000           # small, so the gateway's 413 is cheap to test
UPLOAD_MAX_BYTES_GPU = 64_000_000      # --gpu uploads 6 real KITTI frames (about 11 MB)


def log(msg: str) -> None:
    print(f"[smoke {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def write_env(folder: Path, https_port: int, http_port: int, gpu: bool, extra: dict | None = None) -> Path:
    env = {
        "LAL_DB_PASSWORD": secrets.token_urlsafe(24),
        "LAL_REDIS_PASSWORD": secrets.token_urlsafe(24),
        "LAL_JWT_SECRET": secrets.token_urlsafe(48),
        "LAL_MINIO_USER": "lal-" + secrets.token_hex(6),
        "LAL_MINIO_PASSWORD": secrets.token_urlsafe(24),
        "LAL_HTTPS_PORT": str(https_port),
        "LAL_HTTP_PORT": str(http_port),
        "LAL_TLS_DIR": str(folder / "certs"),
        "LAL_HSTS_MAX_AGE": "0",
        "LAL_ASSISTED_MODE": "true",
        "LAL_UPLOAD_MAX_BYTES": str(UPLOAD_MAX_BYTES_GPU if gpu else UPLOAD_MAX_BYTES),
        "LAL_IMAGE_TAG": "smoke",
    }
    if gpu:
        env["LAL_MODELS_DIR"] = str(ROOT / "checkpoints")
    env.update(extra or {})
    path = folder / ".env"
    path.write_text("".join(f"{k}={v}\n" for k, v in env.items()), encoding="utf-8")
    return path


def wait_healthy(compose: list[str], services: list[str], timeout: float) -> None:
    deadline = time.time() + timeout
    while True:
        out = subprocess.run([*compose, "ps", "--all", "--format", "json"], check=False, capture_output=True,
                             text=True).stdout
        rows = [json.loads(line) for line in out.splitlines() if line.strip().startswith("{")]
        state = {r["Service"]: (r.get("State"), r.get("Health"), r.get("ExitCode")) for r in rows}
        migrate = state.get("migrate")
        if migrate and migrate[0] == "exited" and migrate[2] not in (0, None):
            raise RuntimeError(f"the migration failed: {migrate}")
        if all(state.get(s, (None, None, None))[1] == "healthy" for s in services):
            return
        if time.time() > deadline:
            raise RuntimeError(f"not healthy after {timeout:.0f} s: {state}")
        time.sleep(3)


def study_check(compose: list[str]) -> int:
    """The user-study setup in the API container of the study stack (ADR 0042): accounts, registrations,
    the detections and hints of pointpillars_clean precomputed by the real GPU worker; then the dump."""
    from study.setup_user_study import FRAGMENT_IDS, PARTICIPANTS, STUDY_MODEL

    log("setup_user_study setup in the API container (precomputing on the GPU worker)")
    out = subprocess.run([*compose, "exec", "-T", "api", "python", "-m", "study.setup_user_study", "setup"],
                         check=False, capture_output=True, text=True)
    print("\n".join(line if "password:" not in line else line.split("password:")[0] + "password: <hidden>"
                    for line in out.stdout.splitlines()), flush=True)
    if out.returncode != 0:
        log(f"setup failed ({out.returncode}): {out.stderr[-2000:]}")
        return 1
    problems = [f"fragment {f} not ready" for f in FRAGMENT_IDS
                if not any(line.strip().startswith(f"{f}: ") and "proposals cached, hints " in line
                           and "hints off" not in line for line in out.stdout.splitlines())]
    problems += [f"no password for {p}" for p in PARTICIPANTS if f"  {p}  password: " not in out.stdout]
    dump = subprocess.run([*compose, "exec", "-T", "api", "python", "-m", "study.analyze_user_study", "dump",
                           "--out", "-"], check=False, capture_output=True, text=True)
    if dump.returncode != 0:
        problems.append(f"dump failed ({dump.returncode}): {dump.stderr[-2000:]}")
    else:
        data = json.loads(dump.stdout)
        if data["model"] != STUDY_MODEL or sorted(data["participants"]) != list(PARTICIPANTS):
            problems.append(f"dump: model {data['model']}, participants {sorted(data['participants'])}")
        for f in FRAGMENT_IDS:
            fr = data["fragments"][f]
            if not fr["hints"] or len(fr["hints"]["frames"]) != fr["num_frames"]:
                problems.append(f"dump: no hints for {f}")
            else:
                log(f"{f}: {fr['num_frames']} frames, {sum(map(len, fr['hints']['frames']))} hints of {STUDY_MODEL}")
        if len(data["sequences"]) != len(PARTICIPANTS) * len(FRAGMENT_IDS) or data["sessions"]:
            problems.append(f"dump: {len(data['sequences'])} registrations, {len(data['sessions'])} sessions")
    for msg in problems:
        log(f"FAILED: {msg}")
    log("study stack check " + ("passed" if not problems else "failed"))
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--keep", action="store_true", help="do not tear the stack down")
    p.add_argument("--up-only", action="store_true",
                   help="bring the stack up and create the admin, run no tests, leave it running (load tests)")
    p.add_argument("--env", action="append", default=[], metavar="KEY=VALUE",
                   help="override a setting of the generated .env (e.g. LAL_LOGIN_RATE=600r/m)")
    p.add_argument("--gpu", action="store_true", help="real GPU worker instead of the fake detector")
    p.add_argument("--study", action="store_true",
                   help="the user-study stack (study/docker-compose.study.yml, implies --gpu): setup and dump, no tests/smoke")
    p.add_argument("--ops", action="store_true",
                   help="also the ops layer (docker-compose.ops.yml: pgAdmin, Grafana, ops hosts of the gateway)")
    p.add_argument("--https-port", type=int, default=8443)
    p.add_argument("--http-port", type=int, default=8080)
    p.add_argument("--project", default="lal-smoke")
    p.add_argument("--timeout", type=float, default=900, help="seconds for the stack to become healthy")
    args = p.parse_args(argv)
    args.gpu = args.gpu or args.study

    from scripts.make_dev_cert import make

    work = Path(tempfile.mkdtemp(prefix="lal-smoke-"))
    extra = dict(kv.split("=", 1) for kv in args.env)
    if args.ops:                                       # random secrets of the ops layer, like the others
        extra = {"LAL_OPS_USER": "ops", "LAL_OPS_PASSWORD": secrets.token_urlsafe(18),
                 "LAL_PGADMIN_EMAIL": "ops@example.com", "LAL_PGADMIN_PASSWORD": secrets.token_urlsafe(18),
                 "LAL_GRAFANA_USER": "admin", "LAL_GRAFANA_PASSWORD": secrets.token_urlsafe(18), **extra}
    if args.study:                                     # the fragment folders, written from KITTI on this machine
        extra = {"LAL_DATA_DIR": str(work / "data"), **extra}
        log("writing the user-study fragments from KITTI")
        subprocess.run([sys.executable, "-m", "study.setup_user_study", "fragments", "--data-dir",
                        str(work / "data")], check=True, cwd=ROOT)
    env_file = write_env(work, args.https_port, args.http_port, args.gpu, extra)
    args.keep = args.keep or args.up_only
    make(work / "certs", days=2)
    files = ["-f", str(ROOT / "docker-compose.yml"), "--profile", "monitoring"]
    if args.gpu:
        files = [*files, "--profile", "gpu"]
    else:
        files = [*files, "-f", str(ROOT / "tests" / "smoke" / "docker-compose.smoke.yml")]
    if args.study:
        files = [*files, "-f", str(ROOT / "study" / "docker-compose.study.yml")]
    if args.ops:
        files = [*files, "-f", str(ROOT / "docker-compose.ops.yml"), "--profile", "ops"]
    compose = ["docker", "compose", "-p", args.project, "--project-directory", str(ROOT), "--env-file", str(env_file),
               *files]
    code = 1
    try:
        log("building and starting the stack (the first build takes a while)")
        subprocess.run([*compose, "up", "-d", "--build"], check=True)
        wait_healthy(compose, ["api", "nginx", "worker-cpu", "scheduler", "prometheus",
                               "worker-gpu" if args.gpu else "worker-fake-gpu",
                               *(["pgadmin", "grafana"] if args.ops else [])], args.timeout)
        log("stack healthy; creating the user admin")
        admin_password = secrets.token_urlsafe(18)
        subprocess.run([*compose, "exec", "-T", "api", "python", "-m", "scripts.create_user", "admin", "--role", "admin",
                        "--password-stdin"], input=admin_password + "\n", text=True, check=True)
        test_env = {**os.environ,
                    "LAL_SMOKE_URL": f"https://localhost:{args.https_port}",
                    "LAL_SMOKE_HTTP_URL": f"http://localhost:{args.http_port}",
                    "LAL_SMOKE_ADMIN_PASSWORD": admin_password,
                    "LAL_SMOKE_UPLOAD_MAX_BYTES": str(UPLOAD_MAX_BYTES_GPU if args.gpu else UPLOAD_MAX_BYTES),
                    "LAL_SMOKE_COMPOSE": json.dumps(compose)}
        values = dict(line.split("=", 1) for line in env_file.read_text(encoding="utf-8").splitlines() if "=" in line)
        if args.ops:
            test_env.update({"LAL_SMOKE_OPS": "1", "LAL_SMOKE_OPS_USER": values["LAL_OPS_USER"],
                             "LAL_SMOKE_OPS_PASSWORD": values["LAL_OPS_PASSWORD"],
                             "LAL_SMOKE_GRAFANA_USER": values["LAL_GRAFANA_USER"],
                             "LAL_SMOKE_GRAFANA_PASSWORD": values["LAL_GRAFANA_PASSWORD"],
                             "LAL_SMOKE_MINIO_USER": values["LAL_MINIO_USER"],
                             "LAL_SMOKE_MINIO_PASSWORD": values["LAL_MINIO_PASSWORD"]})
        if args.gpu:                                             # the real model needs real point clouds
            test_env["LAL_SMOKE_FRAMES_DIR"] = str(ROOT / "data" / "raw" / "training" / "velodyne" / "0000")
            test_env["LAL_SMOKE_GPU"] = "1"                       # the real worker-gpu is a scrape target too
        if args.study:
            code = study_check(compose)
            return code
        if args.up_only:
            log(f"up at https://localhost:{args.https_port}; user admin, password {admin_password}")
            if args.ops:
                log(f"ops hosts db. s3. metrics. swagger.localhost:{args.https_port}: gateway user "
                    f"{values['LAL_OPS_USER']} / {values['LAL_OPS_PASSWORD']}; pgAdmin {values['LAL_PGADMIN_EMAIL']} / "
                    f"{values['LAL_PGADMIN_PASSWORD']}; Grafana {values['LAL_GRAFANA_USER']} / "
                    f"{values['LAL_GRAFANA_PASSWORD']}; MinIO console {values['LAL_MINIO_USER']} / "
                    f"{values['LAL_MINIO_PASSWORD']}; the secrets are in {env_file}")
            return 0
        log("running tests/smoke through nginx")
        code = subprocess.run([sys.executable, "-m", "pytest", "-m", "smoke", "tests/smoke", "-v", "-s",
                               "-p", "no:cacheprovider", "-p", "no:randomly"],      # the smoke tests run in file order
                              check=False, cwd=ROOT, env=test_env).returncode
        log(f"tests finished with exit code {code}")
    except (subprocess.CalledProcessError, RuntimeError) as exc:
        log(f"the stack did not come up: {exc}")
        subprocess.run([*compose, "ps", "--all"], check=False)
        subprocess.run([*compose, "logs", "--tail", "60"], check=False)
    finally:
        if args.keep:
            log(f"left running: {' '.join(compose)} down -v   # to remove it")
        else:
            log("tearing down (docker compose down -v)")
            subprocess.run([*compose, "down", "-v", "--remove-orphans"], check=False)
    return code


if __name__ == "__main__":
    sys.exit(main())
