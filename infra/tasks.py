"""Background tasks, independent of the queue that runs them (ThreadTaskQueue or Celery workers).

Each task is `fn(payload: dict, ctx: TaskContext) -> dict` (JSON-able result):
    detect_track         gpu queue: detection + tracking of a sequence into the detection cache
    open_session         cpu queue: resume a user's session of a sequence, or build it (manual
                         mode, or from the detection cache); when real detection is needed it
                         submits open_session_detect and returns {"next_job": id} (docs/adr/0017)
    open_session_detect  gpu queue: the same with detection + tracking in the job
    open_session_hints   gpu queue: the hints of a ready session whose hints are not cached
                         (docs/adr/0041); a failure opens the session without hints
    detect_hints         gpu queue: the hints-only computation against cached proposals
    open_session_manual  cpu queue: open_session (kept for jobs queued before the split)
    export               cpu queue: label files of a session as a zip in the export BlobStore,
                         deleted after LAL_EXPORT_TTL_HOURS

Tasks are idempotent (docs/adr/0015): detect_track first looks for a cache entry with the run's
settings and returns it without loading a model; a run that is stopped (cancelled, or its worker
died) writes nothing, because the cache entry is written once, atomically, at the end.
"""
from __future__ import annotations

import hashlib
import json
import logging
from argparse import Namespace
from collections.abc import Callable
from typing import Protocol

from infra.blob import BlobStore
from pipeline import hints_cache

GPU, CPU = "gpu", "cpu"
log = logging.getLogger(__name__)


class TaskContext(Protocol):
    keeps_detector: bool
    """True in a GPU worker process (one detector, loaded once); False in thread mode (a detector
    per job, released afterwards)."""

    def progress(self, fraction: float, message: str = "") -> None:
        """Report progress (0..1); implementations throttle the writes."""

    def should_stop(self) -> bool:
        """True once the job was asked to stop (cooperative cancellation)."""

    def submit(self, kind: str, payload: dict, title: str = "", reuse_done=None) -> str:
        """Queue a follow-up job on the same queue system (TaskQueue.submit); its id."""


class JobCancelled(Exception):
    pass


class TaskFailed(Exception):
    """A failure whose message is meant for the user as it is (no exception class name)."""


class NeedsDetection(Exception):
    """open_session on the cpu queue: the session needs a detection run (no session, no cache)."""


def results_blobs() -> BlobStore:
    """The detection cache (results/, the same store the session builder reads)."""
    from pipeline import session_builder

    return session_builder.results_blobs()


def export_blobs() -> BlobStore:
    from infra.storage import exports_store

    return exports_store()


# ------------------------------------------------------------------ detect_track
def detect_track_payload(args) -> dict:
    """The JSON payload of a detect_track job for session-builder arguments."""
    out = {k: getattr(args, k, None) for k in ("folder", "data_root", "split", "sequence", "start", "stop",
                                               "threshold", "fov", "use_cache_without_weights")}
    out["model"] = getattr(args, "model", None)
    for k in ("blob_prefix", "frames"):                  # an API sequence: its storage and frame list
        if getattr(args, k, None):
            out[k] = getattr(args, k)
    return out


def detect_track(payload: dict, ctx: TaskContext) -> dict:
    from detection.fov import sequence_mode
    from infra.sequences import open_blob_sequence
    from infra.settings import get_settings
    from pipeline.detect_track import current_meta, track_sequence, write_results
    from pipeline.session_builder import (
        _find_cached,
        cache_key_name,
        file_names,
        has_split,
        model_entry,
        threshold_of,
    )
    from verification import cache

    args = Namespace(**{"model": None, **payload})
    seq = open_blob_sequence(args)
    _, name, legacy = file_names(args)
    stop = min(args.stop if args.stop is not None else len(seq), len(seq))
    want = range(args.start, stop)
    if len(want) == 0:
        raise ValueError(f"Empty frame range {args.start}..{args.stop} (the sequence has {len(seq)} frames)")
    try:
        entry = model_entry(args)
    except KeyError as exc:
        raise TaskFailed(str(exc)) from None
    model = entry.id
    threshold = threshold_of(args)
    keeps = getattr(ctx, "keeps_detector", False)
    if keeps and threshold != entry.score_threshold:     # a GPU worker's detector filters at the registry's
        raise TaskFailed(f"the job asks for score threshold {threshold}, but model {model} has "
                         f"{entry.score_threshold} in the model registry, the only source of thresholds "
                         "(docs/adr/0040)")
    meta = current_meta(threshold, sequence_mode(seq, args.fov), args.split if has_split(args) else None, model)
    hint_min = entry.hint_min_score if get_settings().hints_enabled else None
    blobs = results_blobs()
    if _find_cached(name, want, meta, args.use_cache_without_weights, legacy) is not None:
        ctx.progress(1.0, "found in the detection cache")
        return {"cached": True, "frames": len(want)}
    ctx.progress(0.0, f"loading the detector ({model})")
    hints: list = []

    def run(detector):
        return track_sequence(seq, want, threshold, args.fov, detector=detector, should_stop=ctx.should_stop,
                              progress=lambda f: ctx.progress(f, "detecting"), hint_min_score=hint_min,
                              hints_out=hints)

    results = _with_detector(ctx, model, args.fov, threshold, run)
    key = cache.output_key(blobs, cache_key_name(name, want, len(seq)), meta)
    write_results(blobs, key, want, results, meta)
    out = {"cached": False, "frames": len(want), "cache_key": key}
    if hint_min is not None:                     # the same pass gave the hints (docs/adr/0041)
        out["hints_key"] = hints_cache.write(blobs, name, want, len(seq), hints, hints_cache.hints_meta(meta, hint_min))
    return out


def _with_detector(ctx, model: str, fov: str, threshold: float, run):
    """run(detector) with the worker's held detector (GPU worker) or one made for this job (thread
    mode, released afterwards); ModelUnavailable -> TaskFailed, Cancelled -> JobCancelled."""
    from infra.worker_detector import (
        ModelUnavailable,
        make_for_job,
        release,
        use_detector,
    )
    from pipeline.detect_track import Cancelled

    try:
        if getattr(ctx, "keeps_detector", False):
            with use_detector(model, fov) as detector:
                return run(detector)
        detector = make_for_job(model, fov, threshold)              # thread mode: the job's own threshold
        try:
            return run(detector)
        finally:
            detector = None                                         # the only reference
            release()
    except ModelUnavailable as exc:
        raise TaskFailed(str(exc)) from None
    except Cancelled as exc:
        raise JobCancelled(str(exc)) from None


def detect_hints(payload: dict, ctx: TaskContext) -> dict:
    """gpu queue, the hints-only job (docs/adr/0041): hints of a sequence range whose proposals are
    cached. The network runs once at the model's hint_min_score; the system is the cached tracker
    output, so the hints match the proposals a session shows; nothing else is written. Fails (with a
    message) when the proposals are not cached: they are never recomputed for hints."""
    from detection.fov import sequence_mode
    from infra.sequences import open_blob_sequence
    from pipeline.detect_track import current_meta, hints_for_tracked
    from pipeline.session_builder import (
        _find_cached,
        file_names,
        has_split,
        model_entry,
        threshold_of,
    )

    args = Namespace(**{"model": None, **payload})
    seq = open_blob_sequence(args)
    _, name, legacy = file_names(args)
    stop = min(args.stop if args.stop is not None else len(seq), len(seq))
    want = range(args.start, stop)
    try:
        entry = model_entry(args)
    except KeyError as exc:
        raise TaskFailed(str(exc)) from None
    threshold = threshold_of(args)
    meta = current_meta(threshold, sequence_mode(seq, args.fov), args.split if has_split(args) else None, entry.id)
    hmeta = hints_cache.hints_meta(meta, entry.hint_min_score)
    blobs = results_blobs()
    found = hints_cache.find(blobs, name, want, hmeta)
    if found is not None:
        ctx.progress(1.0, "hints found in the cache")
        return {"hints_key": found[0], "cached": True}
    cached = _find_cached(name, want, meta, args.use_cache_without_weights, legacy)
    if cached is None:
        raise TaskFailed("the proposals of this session are not in the detection cache (with this model); "
                         "hints are computed only against cached proposals")
    _, tracked, _ = cached
    ctx.progress(0.0, f"loading the detector ({entry.id}) for hints")

    def run(detector):
        return hints_for_tracked(seq, want, tracked, threshold, entry.hint_min_score, args.fov, detector,
                                 should_stop=ctx.should_stop, progress=lambda f: ctx.progress(f, "computing hints"))

    hints = _with_detector(ctx, entry.id, args.fov, threshold, run)
    return {"hints_key": hints_cache.write(blobs, name, want, len(seq), hints, hmeta), "cached": False}


# ------------------------------------------------------------------ open_session
def open_session_payload(spec: dict, owner_id: int, sequence_id: int, mode: str = "assisted",
                         start: int = 0, stop: int | None = None, model: str | None = None) -> dict:
    """Payload of an open_session(_manual) job: session-builder arguments of the sequence `spec`
    (with the registry id of the model in assisted mode; None in manual mode).
    It names no browser tab, so tabs of one owner opening the same sequence, mode and range at the
    same time get the same job (one detection run; review after phase 4)."""
    from pipeline.session_builder import make_args

    args = make_args(**spec, mode=mode, start=start, stop=stop, model=model if mode == "assisted" else None)
    return {"args": vars(args), "owner_id": owner_id, "sequence_id": sequence_id}


def opening_reusable(_result: dict | None) -> bool:
    """A finished opening never serves a later request: opening again resumes the session (and logs
    it) or rebuilds a deleted one. Only openings still queued or running are shared."""
    return False


def open_session_kind(_mode: str) -> str:
    """Every opening starts on the cpu queue (review after phase 4): one that needs no detection
    never waits behind detection jobs on the gpu queue."""
    return "open_session"


def open_session(payload: dict, ctx: TaskContext) -> dict:
    """cpu queue. Resume the owner's session, or build it in manual mode or from the detection
    cache (judged with the recorded hashes of the job's model, docs/adr/0040: no GPU worker is
    needed for that); if it needs a detection run, submit open_session_detect (gpu queue) with the
    same payload and return {"next_job": id}: the tab follows that job. A ready assisted session
    whose hints are not cached gets an open_session_hints job the same way (docs/adr/0041), when a
    GPU worker has its model; otherwise it opens without hints, with a message."""

    def detect(_args) -> None:
        raise NeedsDetection()

    try:
        out = _open(payload, ctx, detect, recorded=True)
    except NeedsDetection:
        nxt = ctx.submit("open_session_detect", payload, title="detection", reuse_done=opening_reusable)
        ctx.progress(1.0, "waiting for detection on the gpu queue")
        return {"next_job": nxt}
    if out.get("hints_needed"):
        from infra.worker_detector import can_detect

        if can_detect(out["model"]):
            nxt = ctx.submit("open_session_hints", payload, title="hints", reuse_done=opening_reusable)
            ctx.progress(1.0, "waiting for the hints on the gpu queue")
            return {**_opened(out), "next_job": nxt}
        _hints_unavailable(out, f"no running GPU worker has model {out['model']}")
    return _opened(out)


def open_session_detect(payload: dict, ctx: TaskContext) -> dict:
    """gpu queue: open_session with detection + tracking right here, in this job, when the cache
    has no result for the job's model (the same pass writes the hints)."""

    def detect(a) -> None:
        detect_track(detect_track_payload(a), ctx)

    out = _open(payload, ctx, detect, recorded=False)
    if out.get("hints_needed"):                 # proposals were cached meanwhile, hints were not
        out = _with_hints(out, payload, ctx)
    return _opened(out)


def open_session_hints(payload: dict, ctx: TaskContext) -> dict:
    """gpu queue: the hints of a ready session (the hints-only job, docs/adr/0041). A failure never
    fails the opening: the session opens without hints and the result says why."""
    def detect(a) -> None:                     # the session was deleted meanwhile: build it again
        detect_track(detect_track_payload(a), ctx)

    out = _open(payload, ctx, detect, recorded=False)
    return _opened(_with_hints(out, payload, ctx) if out.get("hints_needed") else out)


def _with_hints(out: dict, payload: dict, ctx: TaskContext) -> dict:
    try:
        key = detect_hints(detect_track_payload(Namespace(**payload["args"])), ctx)["hints_key"]
    except JobCancelled:
        raise
    except Exception as exc:  # noqa: BLE001  (job error, model unavailable, ...: no hints, never a failed opening)
        return _hints_unavailable(out, str(exc) if isinstance(exc, TaskFailed) else f"{type(exc).__name__}: {exc}")
    return {**out, "hints_key": key, "hints_needed": False}


HINTS_UNAVAILABLE = "hints unavailable for this session"


def _hints_unavailable(out: dict, reason: str) -> dict:
    """The opening goes on without hints: message for the client, `hints_unavailable` in the event log."""
    import time

    from infra.settings import make_session_store
    from verification.session import Event

    try:
        make_session_store().append_events(out["session_key"], [Event(time.time(), "hints_unavailable",
                                                                      detail={"reason": reason})])
    except Exception:
        log.exception("could not log hints_unavailable for %s", out["session_key"])
    out.update(hints_key=None, hints_needed=False, hints_message=f"{HINTS_UNAVAILABLE}: {reason}")
    return out


def _opened(out: dict) -> dict:
    return {k: v for k, v in out.items() if k != "hints_needed"}


def _open(payload: dict, ctx: TaskContext, detect, recorded: bool, use_cache: bool = True) -> dict:
    """Make sure the owner's session of the sequence exists (resume, manual, cached detections or
    `detect`) and return what a request needs to serve it, with its hints entry (docs/adr/0041):
    `hints_key` (None: no hints), `hints_needed` (assisted, hints on, no entry yet)."""
    from infra.settings import get_settings, make_session_store
    from pipeline.session_builder import hints_lookup, prepare

    args = Namespace(**{"model": None, **payload["args"]}, owner=payload["owner_id"])
    store = make_session_store()
    if ctx.should_stop():
        raise JobCancelled("cancelled")
    try:
        seq, key = prepare(args, store, detect, recorded, use_cache)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        raise TaskFailed(str(exc)) from None
    if hasattr(store, "set_owner"):
        store.set_owner(key, payload["owner_id"], payload["sequence_id"])
    s = store.load(key)
    out = {"session_key": key, "num_frames": s.num_frames, "frame_offset": s.frame_offset,
           "sequence": s.sequence, "model": s.model, "hints_key": None, "hints_needed": False}
    if s.mode == "assisted" and get_settings().hints_enabled and s.model is not None:
        try:
            out["hints_key"] = hints_lookup(args, seq, s, recorded)
            out["hints_needed"] = out["hints_key"] is None
        except Exception as exc:  # noqa: BLE001  (e.g. a model no longer in the registry)
            _hints_unavailable(out, str(exc))
    ctx.progress(1.0, "ready")
    return out


# ------------------------------------------------------------------------ export
def export_key(expires_at: float, job_id: str, archive_name: str) -> str:
    """Export blobs are named <expiry, epoch seconds>/<job id>/<archive>, so expired ones are found
    and deleted without a database."""
    return f"{int(expires_at)}/{job_id}/{archive_name}"


def prune_exports(blobs: BlobStore, now: float) -> list[str]:
    """Delete the export blobs whose expiry has passed; returns their keys."""
    gone = []
    for key in blobs.list():
        head = key.split("/", 1)[0]
        if head.isdigit() and int(head) <= now:
            blobs.delete(key)
            gone.append(key)
    return gone


EXPORT_REUSE_MARGIN = 60.0     # a reused export must stay downloadable at least this long (seconds)


def export_reusable(result: dict | None, now: float | None = None) -> bool:
    """Whether a finished export can serve a new request for the same session state: its zip has
    not expired (with EXPORT_REUSE_MARGIN to spare) and was not pruned. Otherwise the request
    makes a new export job (review after phase 4)."""
    import time

    if not result or "blob" not in result:
        return False
    now = time.time() if now is None else now
    return result.get("expires_at", 0) > now + EXPORT_REUSE_MARGIN and export_blobs().exists(result["blob"])


def export(payload: dict, ctx: TaskContext) -> dict:
    """payload: session_key, revision (so an export of an older state is not reused), sequence
    (session-builder arguments), format, include_unreviewed, include_empty, job_id.
    The session is loaded when the job runs: the result's `revision` is the revision actually
    exported (it is newer than `requested_revision` if the session changed while the job waited).
    The zip is kept for LAL_EXPORT_TTL_HOURS; every export run deletes the expired ones."""
    import time

    from export import ExportError, export_session, zip_files
    from infra.settings import get_settings, make_session_store
    from pipeline.session_builder import open_sequence

    blobs = export_blobs()
    now = time.time()
    prune_exports(blobs, now)
    session = make_session_store().load(payload["session_key"])
    seq = open_sequence(Namespace(**payload["sequence"]))
    ctx.progress(0.2, "rendering labels")
    try:
        result = export_session(session, seq, payload["format"], payload.get("include_unreviewed", False),
                                payload.get("include_empty", False))
    except ExportError as exc:
        raise TaskFailed(str(exc)) from None
    if ctx.should_stop():
        raise JobCancelled("export cancelled")
    data = zip_files(result.files)
    expires_at = now + get_settings().export_ttl_hours * 3600
    key = export_key(expires_at, payload["job_id"], result.archive_name)
    blobs.put(key, data)
    return {"blob": key, "archive_name": result.archive_name, "bytes": len(data), "expires_at": int(expires_at),
            "revision": session.revision, "requested_revision": payload.get("revision"),
            "summary": result.summary.to_dict()}


TASKS: dict[str, tuple[str, Callable[[dict, TaskContext], dict]]] = {
    "detect_track": (GPU, detect_track),
    "open_session": (CPU, open_session),
    "open_session_detect": (GPU, open_session_detect),
    "open_session_manual": (CPU, open_session),
    "open_session_hints": (GPU, open_session_hints),
    "detect_hints": (GPU, detect_hints),
    "export": (CPU, export),
}


def with_request_id(payload: dict) -> dict:
    """The payload plus the id of the request (or of the job's own request) being served, so the
    worker logs the job with it (docs/adr/0023)."""
    from infra.observability import request_id_var

    rid = request_id_var.get()
    return {**payload, "request_id": rid} if rid and "request_id" not in payload else payload


def dedupe_key(kind: str, payload: dict) -> str:
    """Jobs with the same kind and payload are the same job: a duplicate submit returns the first.
    The job id and the request id (which request submitted it, for the logs) are not part of it."""
    body = {k: v for k, v in payload.items() if k not in ("job_id", "request_id")}
    data = json.dumps([kind, body], sort_keys=True, default=str).encode()
    return hashlib.sha1(data, usedforsecurity=False).hexdigest()[:24]
