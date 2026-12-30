"""Detectors for detection jobs (docs/adr/0015, docs/adr/0040).

Every job names its model (a registry id, detection/registry.py).

GPU worker processes (Celery): a process holds at most one detector. A job for the model already
loaded reuses it; a job for another model drops the loaded one (del, gc, torch.cuda.empty_cache)
and builds the new one (`use_detector`). After LAL_DETECTOR_IDLE_SECONDS without a detection job
the model is dropped too (`start_idle_release`); the check takes the same lock as the jobs and never
drops a model in use. The switch is logged with its timings.

Thread mode (LAL_JOB_QUEUE=thread, inside the API process): every job makes a detector of its model
and releases it afterwards (`make_for_job`, `release`), so the API process holds no model between jobs.

Fingerprints: a process that has a model's files publishes {detector_config_hash, checkpoint_hash,
score_threshold} of every available model under FINGERPRINT_KEY:<id> (Redis with a TTL, refreshed
by a heartbeat; a module variable in thread mode). Processes without the weights (API, cpu workers)
read them to know which models a GPU worker can run and to judge the detection cache.
"""
from __future__ import annotations

import contextlib
import importlib
import json
import logging
import threading
import time
from collections.abc import Iterator

from infra.settings import get_settings

log = logging.getLogger(__name__)

FINGERPRINT_KEY = "lal:detector-fingerprint"          # + ":<model id>"
FINGERPRINT = ("detector_config_hash", "checkpoint_hash", "score_threshold")

_lock = threading.RLock()
_loaded = None              # the detector this process holds
_loaded_id: str | None = None
_in_use = 0                 # jobs using it right now
_last_used = 0.0            # time.monotonic() when the last job finished with it
_published: dict[str, tuple[dict, float]] = {}    # thread mode: model id -> (fingerprint, expiry)
_heartbeat: threading.Thread | None = None
_idle: threading.Thread | None = None
SWITCHES: list[dict] = []   # timings of the model changes of this process (newest last, at most 50)


class ModelUnavailable(Exception):
    """The job's model cannot run in this process (unknown id, files missing or different)."""


def registry():
    from detection.registry import get_registry

    return get_registry()


def model_config(model_id: str | None) -> dict:
    """The job settings of a model: paths, recorded hashes, thresholds, factory."""
    e = registry().get(model_id)
    return {"model": e.id, "detector_config": str(e.config), "checkpoint": str(e.checkpoint),
            "detector_config_hash": e.config_hash, "checkpoint_hash": e.checkpoint_hash,
            "score_threshold": e.score_threshold, "hint_min_score": e.hint_min_score,
            "factory": get_settings().worker_detector_factory}


def _entry(model_id: str | None):
    from detection.registry import UnknownModel

    try:
        e = registry().get(model_id)
    except UnknownModel as exc:
        raise ModelUnavailable(str(exc)) from None
    if not e.available():
        raise ModelUnavailable(f"model {e.id} is not available on this worker: {e.reason()}")
    return e


# ------------------------------------------------------------------ fingerprints
def _redis():
    import redis

    return redis.Redis.from_url(get_settings().redis_url, socket_timeout=3, socket_connect_timeout=3)


def _celery() -> bool:
    s = get_settings()
    return s.job_queue == "celery" and bool(s.redis_url)


def publish_fingerprints(ttl: float | None = None) -> dict[str, dict]:
    """Publish the fingerprint of every model available in this process; returns them by id
    (empty: nothing to publish, e.g. a process without weights). The TTL makes a stopped or
    reconfigured worker's models disappear."""
    s = get_settings()
    ttl = s.detector_fingerprint_ttl_seconds if ttl is None else ttl
    mine = {e.id: e.fingerprint for e in registry() if e.available()}
    if not mine:
        return {}
    if _celery():
        import redis

        try:
            r = _redis()
            for model_id, fp in mine.items():
                r.set(f"{FINGERPRINT_KEY}:{model_id}", json.dumps(fp), px=max(1, int(ttl * 1000)))
        except redis.RedisError as exc:
            log.warning("could not publish the detector fingerprints: %s", exc)
            return {}
    else:
        expiry = time.time() + ttl
        for model_id, fp in mine.items():
            _published[model_id] = (fp, expiry)
    return mine


def start_fingerprint_heartbeat(ttl: float | None = None) -> threading.Thread | None:
    """In a process that has weights: publish now and again every third of the TTL, in a daemon
    thread (also while a long detection runs). None if there is nothing to publish."""
    global _heartbeat
    s = get_settings()
    ttl = s.detector_fingerprint_ttl_seconds if ttl is None else ttl
    if not publish_fingerprints(ttl):
        return None
    stop = threading.Event()

    def beat():
        while not stop.wait(ttl / 3):
            try:
                publish_fingerprints(ttl)
            except Exception:
                log.exception("refreshing the detector fingerprints failed")

    _heartbeat = threading.Thread(target=beat, name="detector-fingerprint", daemon=True)
    _heartbeat.stop = stop
    _heartbeat.start()
    return _heartbeat


def published_fingerprints() -> dict[str, dict] | None:
    """Fingerprints GPU workers published lately, by model id; None if that cannot be read (Redis
    error). An empty dict: no GPU worker published anything within the TTL."""
    if _celery():
        import redis

        try:
            r = _redis()
            keys = sorted(k.decode() if isinstance(k, bytes) else k for k in r.scan_iter(f"{FINGERPRINT_KEY}:*"))
            values = r.mget(keys) if keys else []
        except redis.RedisError as exc:
            log.warning("could not read the detector fingerprints: %s", exc)
            return None
        return {k.split(":", 2)[2]: json.loads(v) for k, v in zip(keys, values, strict=True) if v}
    now = time.time()
    return {k: fp for k, (fp, expiry) in list(_published.items()) if expiry > now}


def published_fingerprint(model_id: str) -> dict | None:
    """The fingerprint a GPU worker published for `model_id` and that equals the registry's, else None."""
    fps = published_fingerprints() or {}
    fp = fps.get(model_id)
    try:
        want = registry().get(model_id).fingerprint
    except KeyError:
        return None
    return fp if fp is not None and all(fp.get(k) == want[k] for k in FINGERPRINT) else None


def availability() -> list[dict]:
    """Every registry model with `available` (True / False / None = unknown) and `reason`, as this
    process can tell: thread mode from the files; Celery mode from the published fingerprints
    (None for every model when no GPU worker published anything)."""
    reg = registry()
    out = []
    if _celery():
        fps = published_fingerprints()
        for e in reg:
            view = e.view(reg.default)
            if not fps:
                view.update(available=None, reason="status unknown, GPU worker unavailable")
            elif published_fingerprint(e.id) is not None:
                view.update(available=True, reason="")
            else:
                view.update(available=False, reason="no running GPU worker has this model")
            out.append(view)
    else:
        for e in reg:
            out.append({**e.view(reg.default), "available": e.available(), "reason": e.reason()})
    return out


def can_detect(model_id: str | None) -> bool:
    """Whether a detection job for this model can run now: thread mode, its files are here; Celery
    mode, a GPU worker published it (docs/adr/0041: a hints-only job is queued only then)."""
    return any(v["id"] == model_id and v["available"] is True for v in availability())


# ------------------------------------------------------------------ the held model
def _factory():
    module, _, name = get_settings().worker_detector_factory.partition(":")
    return getattr(importlib.import_module(module), name)


def detection_threshold(entry, threshold: float | None = None) -> float:
    """The score threshold the network runs at: the system threshold (the job's, else the model's),
    or the model's `hint_min_score` when that is lower and hints are on (one pass gives proposals and
    hints, docs/adr/0041)."""
    t = entry.score_threshold if threshold is None else threshold
    return min(t, entry.hint_min_score) if get_settings().hints_enabled else t


def _build(entry, fov: str):
    return _factory()(cfg_file=entry.config, checkpoint=entry.checkpoint,
                      score_threshold=detection_threshold(entry), fov=fov)


def _drop() -> float:
    """Drop the held detector and give its GPU memory back; seconds it took. Call under _lock."""
    global _loaded, _loaded_id
    t0 = time.perf_counter()
    _loaded, _loaded_id = None, None
    release()
    return time.perf_counter() - t0


@contextlib.contextmanager
def use_detector(model_id: str | None, fov: str) -> Iterator[object]:
    """The process's detector for `model_id`, loaded or switched to on demand; held (not released by
    the idle check) until the block ends. ModelUnavailable if the model cannot run here."""
    global _loaded, _loaded_id, _in_use, _last_used
    entry = _entry(model_id)
    with _lock:
        if _loaded_id != entry.id:
            old = _loaded_id
            released = _drop() if _loaded is not None else 0.0
            t0 = time.perf_counter()
            _loaded = _build(entry, fov)
            _loaded_id = entry.id
            switch = {"from": old, "to": entry.id, "release_seconds": round(released, 3),
                      "load_seconds": round(time.perf_counter() - t0, 3)}
            SWITCHES.append(switch)
            del SWITCHES[:-50]
            log.info("detector loaded", extra=switch)
        _loaded.fov = fov
        _in_use += 1
        det = _loaded
    try:
        yield det
    finally:
        with _lock:
            _in_use -= 1
            _last_used = time.monotonic()


def release_if_idle(idle_seconds: float | None = None) -> bool:
    """Drop the held model if no job used it for `idle_seconds` (LAL_DETECTOR_IDLE_SECONDS)."""
    idle_seconds = get_settings().detector_idle_seconds if idle_seconds is None else idle_seconds
    with _lock:
        if _loaded is None or _in_use or time.monotonic() - _last_used < idle_seconds:
            return False
        model = _loaded_id
        seconds = _drop()
    log.info("detector released after idle", extra={"model": model, "release_seconds": round(seconds, 3)})
    return True


def start_idle_release(idle_seconds: float | None = None, every: float | None = None) -> threading.Thread:
    """A daemon thread that calls release_if_idle regularly (a tenth of the idle time, at most 30 s)."""
    global _idle
    idle_seconds = get_settings().detector_idle_seconds if idle_seconds is None else idle_seconds
    every = min(30.0, max(0.05, idle_seconds / 10)) if every is None else every
    stop = threading.Event()

    def run():
        while not stop.wait(every):
            try:
                release_if_idle(idle_seconds)
            except Exception:
                log.exception("idle release of the detector failed")

    _idle = threading.Thread(target=run, name="detector-idle-release", daemon=True)
    _idle.stop = stop
    _idle.start()
    return _idle


def make_for_job(model_id: str | None, fov: str, threshold: float | None = None):
    """A detector of the job's model, for one job (thread mode), at the job's score threshold
    (`--threshold` of the command line) or else the registry's."""
    entry = _entry(model_id)
    return _factory()(cfg_file=entry.config, checkpoint=entry.checkpoint,
                      score_threshold=detection_threshold(entry, threshold), fov=fov)


def release() -> None:
    """Give the GPU memory of a dropped detector back. Call it after the last reference is gone."""
    import gc
    import sys

    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def loaded() -> str | None:
    """The id of the model this process holds, or None."""
    return _loaded_id


def reset() -> None:
    """Forget the held detector and the thread-mode fingerprints (tests)."""
    global _loaded, _loaded_id, _in_use, _last_used
    with _lock:
        _loaded, _loaded_id, _in_use, _last_used = None, None, 0, 0.0
    _published.clear()
    SWITCHES.clear()
