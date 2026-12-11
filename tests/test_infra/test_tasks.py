"""Tasks (infra/tasks.py) on the ThreadTaskQueue with the fake detector: no GPU, no broker."""
import io
import json
import time
import zipfile
from argparse import Namespace

import numpy as np
import pytest

import pipeline.session_builder
import tests.fakes
import verification.paths
from infra import worker_detector
from infra.jobs import FINAL, ThreadTaskQueue
from infra.settings import get_settings
from infra.tasks import detect_track_payload
from tests.model_registry import use_registry
from verification import cache

FRAMES = 12


@pytest.fixture
def env(tmp_path, monkeypatch):
    folder = tmp_path / "drive"
    folder.mkdir()
    rng = np.random.default_rng(0)
    for i in range(FRAMES):
        rng.uniform(-20, 20, (300, 4)).astype("<f4").tofile(folder / f"{i:06d}.bin")
    results = tmp_path / "results"
    monkeypatch.setattr(verification.paths, "RESULTS_DIR", results)
    monkeypatch.setattr(pipeline.session_builder, "RESULTS_DIR", results)
    monkeypatch.setenv("LAL_WORKER_DETECTOR_FACTORY", "tests.fakes:FakeDetector")
    monkeypatch.setattr(cache, "_warned", set())
    use_registry(monkeypatch)                     # fake_a (default), fake_b, fake_missing (no weights)
    worker_detector.reset()
    tests.fakes.LOADS = 0
    yield Namespace(folder=folder, results=results)
    worker_detector.reset()
    get_settings.cache_clear()


def payload(folder, **kw):
    from pipeline.session_builder import make_args

    return detect_track_payload(make_args(folder=str(folder), **kw))


def wait(q, job_id, timeout=10.0):
    deadline = time.time() + timeout
    while q.status(job_id).state not in FINAL:
        assert time.time() < deadline, q.status(job_id)
        time.sleep(0.02)
    return q.status(job_id)


def cache_files(results):
    return sorted(p.name for p in results.glob("*.json")) if results.exists() else []


def test_detect_track_writes_the_cache_with_progress(env):
    q = ThreadTaskQueue(background=False)
    seen = []
    q.tasks = {**q.tasks, "detect_track": (q.tasks["detect_track"][0],
                                           lambda p, ctx: _recording(p, ctx, seen))}
    st = q.status(q.submit("detect_track", payload(env.folder)))
    assert st.state == "done" and st.progress == 1.0 and st.result["frames"] == FRAMES
    assert st.result["cached"] is False and cache_files(env.results) == [st.result["cache_key"]]
    assert seen[0] == 0.0 and seen[-1] == 1.0 and len(seen) > 3 and seen == sorted(seen)
    data = json.loads((env.results / st.result["cache_key"]).read_text())
    assert data["meta"]["split"] is None and len(data["frames"]) == FRAMES


def _recording(p, ctx, seen):
    from infra.tasks import detect_track

    class Ctx:
        def progress(self, f, m=""):
            seen.append(f)
            ctx.progress(f, m)

        def should_stop(self):
            return ctx.should_stop()

    return detect_track(p, Ctx())


def test_a_second_run_uses_the_cache_and_loads_no_model(env):
    q = ThreadTaskQueue(background=False)
    q.status(q.submit("detect_track", payload(env.folder)))
    assert tests.fakes.LOADS == 1
    q2 = ThreadTaskQueue(background=False)                          # e.g. after a restart
    st = q2.status(q2.submit("detect_track", payload(env.folder)))
    assert st.state == "done" and st.result["cached"] is True
    assert tests.fakes.LOADS == 1                                    # no second model
    assert len(cache_files(env.results)) == 1


def test_duplicate_submit_returns_the_same_job(env):
    q = ThreadTaskQueue(background=False)
    a = q.submit("detect_track", payload(env.folder))
    assert q.submit("detect_track", payload(env.folder)) == a
    assert q.submit("detect_track", payload(env.folder, threshold=0.5, start=2)) != a


def test_thread_mode_makes_and_releases_a_detector_per_job(env):
    import gc

    q = ThreadTaskQueue(background=False)
    q.submit("detect_track", payload(env.folder, start=0, stop=5))
    q.submit("detect_track", payload(env.folder, start=5, stop=9))
    gc.collect()
    assert tests.fakes.LOADS == 2 and len(tests.fakes.ALIVE) == 0   # made per job, nothing kept
    assert not worker_detector.loaded()


def test_thread_mode_uses_the_jobs_own_threshold(env):
    q = ThreadTaskQueue(background=False)
    st = q.status(q.submit("detect_track", payload(env.folder, threshold=0.7)))
    assert st.state == "done", st.message                           # as before phase 3


def test_a_gpu_worker_refuses_a_threshold_other_than_the_registrys(env):
    from infra.tasks import TaskFailed, detect_track

    with pytest.raises(TaskFailed, match="score threshold 0.7, but model fake_a has 0.6 in the model registry"):
        detect_track(payload(env.folder, stop=3, threshold=0.7), WorkerCtx())
    assert cache_files(env.results) == []


class WorkerCtx:
    """The context of a GPU worker process (keeps one detector)."""
    keeps_detector = True

    def progress(self, fraction, message=""):
        pass

    def should_stop(self):
        return False


def test_a_worker_loads_one_detector_and_keeps_it(env):
    from infra.tasks import detect_track

    detect_track(payload(env.folder, start=0, stop=5), WorkerCtx())
    detect_track(payload(env.folder, start=5, stop=9), WorkerCtx())
    assert tests.fakes.LOADS == 1 and worker_detector.loaded()


def test_a_worker_switches_models_and_releases_the_old_one(env):
    """ADR 0040: one model at a time; the same model is reused, another one replaces it."""
    import gc

    from infra.tasks import detect_track

    detect_track(payload(env.folder, start=0, stop=4), WorkerCtx())
    detect_track(payload(env.folder, start=4, stop=8), WorkerCtx())                 # same model: no reload
    assert tests.fakes.LOADS == 1 and worker_detector.loaded() == "fake_a"
    detect_track(payload(env.folder, start=0, stop=4, model="fake_b"), WorkerCtx())   # switch
    gc.collect()
    assert tests.fakes.LOADS == 2 and worker_detector.loaded() == "fake_b" and len(tests.fakes.ALIVE) == 1
    detect_track(payload(env.folder, start=8, stop=12, model="fake_a"), WorkerCtx())  # and back (not cached)
    assert tests.fakes.LOADS == 3 and worker_detector.loaded() == "fake_a"
    assert [(w["from"], w["to"]) for w in worker_detector.SWITCHES] == [(None, "fake_a"), ("fake_a", "fake_b"),
                                                                         ("fake_b", "fake_a")]


def test_a_worker_releases_its_model_after_the_idle_time(env):
    import gc

    from infra.tasks import detect_track

    detect_track(payload(env.folder, start=0, stop=4), WorkerCtx())
    assert worker_detector.release_if_idle(3600) is False and worker_detector.loaded() == "fake_a"
    with worker_detector.use_detector("fake_a", "auto"):                             # in use: never released
        assert worker_detector.release_if_idle(0) is False
    assert worker_detector.release_if_idle(0) is True
    gc.collect()
    assert worker_detector.loaded() is None and len(tests.fakes.ALIVE) == 0
    t = worker_detector.start_idle_release(idle_seconds=0.05, every=0.02)
    try:
        detect_track(payload(env.folder, start=4, stop=8), WorkerCtx())
        deadline = time.time() + 5
        while worker_detector.loaded() is not None:
            assert time.time() < deadline
            time.sleep(0.02)
    finally:
        t.stop.set()


def test_a_job_for_an_unavailable_or_unknown_model_fails_readably(env):
    from infra.tasks import TaskFailed, detect_track

    with pytest.raises(TaskFailed, match="model fake_missing is not available on this worker: weights missing"):
        detect_track(payload(env.folder, model="fake_missing"), WorkerCtx())
    with pytest.raises(TaskFailed, match="unknown model 'nope'"):
        detect_track(payload(env.folder, model="nope"), WorkerCtx())
    assert tests.fakes.LOADS == 0 and cache_files(env.results) == []


def test_the_cache_is_per_model(env):
    from infra.tasks import detect_track

    a = detect_track(payload(env.folder), WorkerCtx())
    b = detect_track(payload(env.folder, model="fake_b"), WorkerCtx())
    assert a["cached"] is False and b["cached"] is False and len(cache_files(env.results)) == 2
    assert detect_track(payload(env.folder, model="fake_b"), WorkerCtx())["cached"] is True
    metas = [json.loads((env.results / f).read_text())["meta"] for f in cache_files(env.results)]
    assert sorted(m["model"] for m in metas) == ["fake_a", "fake_b"]
    assert {m["checkpoint_hash"] for m in metas} == {"2b3fe407731d60d2", "3db88d9847a25c4a"}   # the recorded ones


def test_cancel_while_running_discards_the_partial_result(env, monkeypatch):
    monkeypatch.setenv("LAL_FAKE_DETECTOR_DELAY", "0.05")
    q = ThreadTaskQueue(background=True)
    job = q.submit("detect_track", payload(env.folder))
    deadline = time.time() + 10
    while q.status(job).progress < 0.2:
        assert time.time() < deadline
        time.sleep(0.01)
    assert q.cancel(job) is True and q.status(job).state in ("cancelling", "cancelled")
    st = wait(q, job)
    assert st.state == "cancelled" and "stopped after" in st.message
    assert cache_files(env.results) == []                           # nothing half-written
    assert q.cancel(job) is False


def test_cancel_before_start(env):
    class NeverStarts(ThreadTaskQueue):
        def _run(self, job, payload):                               # the job stays queued
            pass

    q = NeverStarts(background=False, tasks={"slow": ("cpu", lambda p, ctx: {})})
    jid = q.submit("slow", {})
    assert q.status(jid).state == "queued"
    assert q.cancel(jid) is True and q.status(jid).state == "cancelled"
    assert q.cancel(jid) is False


def test_export_task_makes_a_zip(env, tmp_path):
    from common.boxes import BoundingBox3D
    from infra.sessions import FileSessionStore
    from verification.session import AnnotationSession

    store = FileSessionStore(env.results / "sessions")
    s = AnnotationSession.from_tracking("drive", [[BoundingBox3D(10, 0, -1, 4, 1.8, 1.5, 0, "Car", 0.9, 0)]
                                                  for _ in range(FRAMES)])
    s.accept_track(0)
    store.create("k", s)
    from pipeline.session_builder import make_args

    q = ThreadTaskQueue(background=False)
    pl = {"session_key": "k", "revision": 1, "sequence": vars(make_args(folder=str(env.folder))),
          "format": "lidar", "include_unreviewed": False, "include_empty": False}
    from unittest import mock

    with mock.patch("infra.settings.make_session_store", return_value=store):
        st = q.status(q.submit("export", pl))
    assert st.state == "done" and st.result["summary"]["frames"] == FRAMES
    assert st.result["blob"].split("/")[0] == str(st.result["expires_at"])       # <expiry>/<job id>/<name>
    data = (env.results / "exports" / st.result["blob"]).read_bytes()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        assert len([n for n in z.namelist() if n.startswith("labels/")]) == FRAMES


def chain(q, job_id):
    """The last job of an opening's chain (open_session on cpu -> open_session_detect on gpu)."""
    st = q.status(job_id)
    while st.state == "done" and (st.result or {}).get("next_job"):
        st = q.status(st.result["next_job"])
    return st


def open_payload(env, owner=3, mode="assisted", model="fake_a"):
    from infra.tasks import open_session_payload

    return open_session_payload({"folder": str(env.folder)}, owner, 1, mode, model=model)


def test_open_session_builds_the_owners_session(env):
    from unittest import mock

    from infra.sessions import FileSessionStore

    store = FileSessionStore(env.results / "sessions")
    q = ThreadTaskQueue(background=False)
    with mock.patch("infra.settings.make_session_store", return_value=store):
        first = q.submit("open_session", open_payload(env))
        st = chain(q, first)
    assert q.status(first).result.get("next_job") and st.kind == "open_session_detect"   # detection on gpu
    assert st.state == "done", st.message
    assert st.result["session_key"].startswith("u3_") and st.result["num_frames"] == FRAMES
    assert store.load(st.result["session_key"]).stats()["total"] == FRAMES      # one fake car per frame
    assert len(cache_files(env.results)) == 1 and tests.fakes.LOADS == 1
    with mock.patch("infra.settings.make_session_store", return_value=store):   # another user: own session
        other = chain(q, q.submit("open_session", open_payload(env, owner=4)))
    assert other.result["session_key"].startswith("u4_") and tests.fakes.LOADS == 1   # detection cached


def test_open_session_manual_needs_no_detector(env):
    from unittest import mock

    from infra.sessions import FileSessionStore
    from infra.tasks import TASKS, open_session_kind

    store = FileSessionStore(env.results / "sessions")
    assert open_session_kind("manual") == open_session_kind("assisted") == "open_session"
    assert TASKS["open_session"][0] == "cpu" and TASKS["open_session_detect"][0] == "gpu"
    q = ThreadTaskQueue(background=False)
    with mock.patch("infra.settings.make_session_store", return_value=store):
        st = q.status(q.submit("open_session", open_payload(env, mode="manual")))
    assert st.state == "done" and store.load(st.result["session_key"]).stats()["total"] == 0
    assert tests.fakes.LOADS == 0 and cache_files(env.results) == []


def test_open_session_of_a_bad_folder_fails_with_a_readable_message(env, tmp_path):
    from unittest import mock

    from infra.sessions import FileSessionStore
    from infra.tasks import open_session_payload

    empty = tmp_path / "empty"
    empty.mkdir()
    q = ThreadTaskQueue(background=False)
    with mock.patch("infra.settings.make_session_store", return_value=FileSessionStore(env.results / "s")):
        st = q.status(q.submit("open_session", open_session_payload({"folder": str(empty)}, 1, 1)))
    assert st.state == "failed" and st.message.startswith("No .bin point cloud files")


def test_open_session_cancel_discards_the_partial_detection(env, monkeypatch):
    from unittest import mock

    from infra.sessions import FileSessionStore

    monkeypatch.setenv("LAL_FAKE_DETECTOR_DELAY", "0.05")
    q = ThreadTaskQueue(background=True)
    with mock.patch("infra.settings.make_session_store", return_value=FileSessionStore(env.results / "sessions")):
        jid = q.submit("open_session", open_payload(env))
        deadline = time.time() + 10
        while not (chain(q, jid).kind == "open_session_detect" and chain(q, jid).progress >= 0.1):
            assert time.time() < deadline
            time.sleep(0.01)
        detect_job = chain(q, jid).id
        assert q.cancel(detect_job) is True
        st = wait(q, detect_job)
    assert st.state == "cancelled" and cache_files(env.results) == []


def test_expired_exports_are_pruned(tmp_path):
    from infra.blob import LocalBlobStore
    from infra.tasks import export_key, prune_exports

    blobs = LocalBlobStore(tmp_path)
    old, new = export_key(1000.9, "j1", "a.zip"), export_key(5000, "j2", "b.zip")
    assert old == "1000/j1/a.zip"
    for k in (old, new):
        blobs.put(k, b"zip")
    assert prune_exports(blobs, now=2000) == [old]
    assert blobs.list() == [new]


def test_the_scheduler_prunes_exports_periodically(tmp_path, monkeypatch):
    """celery beat sends lal.prune_exports every LAL_EXPORT_PRUNE_MINUTES to the cpu queue; the task
    deletes the expired zips (a real beat + worker: tests/test_worker/test_celery_worker.py)."""
    import infra.celery_app as ca
    import infra.tasks
    from infra.blob import LocalBlobStore
    from infra.tasks import export_key

    entry = ca.app.conf.beat_schedule["prune-exports"]
    minutes = ca.settings.export_prune_minutes
    assert entry["task"] == "lal.prune_exports" and entry["schedule"] == minutes * 60
    assert entry["options"] == {"queue": "cpu", "expires": minutes * 60}
    blobs = LocalBlobStore(tmp_path)
    old, new = export_key(time.time() - 1, "j1", "a.zip"), export_key(time.time() + 3600, "j2", "b.zip")
    for k in (old, new):
        blobs.put(k, b"zip")
    monkeypatch.setattr(infra.tasks, "export_blobs", lambda: blobs)
    assert ca.prune_exports_task() == 1 and blobs.list() == [new]


def test_thread_queue_reuses_a_done_job_only_if_reuse_done_accepts_it():
    from infra.jobs import ThreadTaskQueue

    q = ThreadTaskQueue(background=False, tasks={"t": ("cpu", lambda payload, ctx: {"n": 1})})
    a = q.submit("t", {"x": 1})
    assert q.submit("t", {"x": 1}, reuse_done=lambda r: r["n"] == 1) == a
    b = q.submit("t", {"x": 1}, reuse_done=lambda r: False)
    assert b != a and q.status(b).state == "done"


def test_an_opening_needs_the_gpu_queue_only_for_real_detection(env):
    """open_session runs on the cpu queue: an existing session is resumed and a cached result of the
    opening's model is built there (judged with the model's recorded hashes, no GPU worker needed,
    ADR 0040); only a cache miss submits open_session_detect."""
    from unittest import mock

    from infra.sessions import FileSessionStore
    from infra.tasks import opening_reusable

    store = FileSessionStore(env.results / "sessions")
    q = ThreadTaskQueue(background=False)
    with mock.patch("infra.settings.make_session_store", return_value=store):
        first = q.status(q.submit("open_session", open_payload(env, owner=5), reuse_done=opening_reusable))
        assert first.result.get("next_job")                                  # no session, no cache: gpu
        built = q.status(first.result["next_job"])
        resumed = q.status(q.submit("open_session", open_payload(env, owner=5), reuse_done=opening_reusable))
        assert "next_job" not in resumed.result and resumed.result["session_key"] == built.result["session_key"]
        other = q.status(q.submit("open_session", open_payload(env, owner=6), reuse_done=opening_reusable))
        assert "next_job" not in other.result and other.result["session_key"].startswith("u6_")   # cache hit
        third = q.status(q.submit("open_session", open_payload(env, owner=6, model="fake_b"),
                                  reuse_done=opening_reusable))
        assert third.result.get("next_job")                                  # another model: detect
    assert tests.fakes.LOADS == 2                     # the first and the third (fake_b) detected, on the gpu queue


def test_two_models_give_two_sessions_of_the_same_sequence(env):
    from unittest import mock

    from infra.sessions import FileSessionStore

    store = FileSessionStore(env.results / "sessions")
    q = ThreadTaskQueue(background=False)
    with mock.patch("infra.settings.make_session_store", return_value=store):
        a = chain(q, q.submit("open_session", open_payload(env, owner=12)))
        b = chain(q, q.submit("open_session", open_payload(env, owner=12, model="fake_b")))
    assert a.result["session_key"].endswith("_assisted_fake_a") and b.result["session_key"].endswith("_assisted_fake_b")
    assert (a.result["model"], b.result["model"]) == ("fake_a", "fake_b")
    assert store.load(b.result["session_key"]).model == "fake_b"
    assert len(cache_files(env.results)) == 2


def test_fingerprints_are_published_per_available_model_and_expire(env):
    import infra.worker_detector as wd

    assert wd.published_fingerprints() == {}
    assert sorted(wd.publish_fingerprints(ttl=0.3)) == ["fake_a", "fake_b"]   # not fake_missing (no weights)
    assert wd.published_fingerprint("fake_b") == {"detector_config_hash": "591703f9801c531b",
                                                  "checkpoint_hash": "3db88d9847a25c4a", "score_threshold": 0.6}
    time.sleep(0.4)
    assert wd.published_fingerprints() == {} and wd.published_fingerprint("fake_a") is None


def test_the_session_records_which_detector_made_its_boxes(env):
    from unittest import mock

    from detection.registry import get_registry
    from infra.sessions import FileSessionStore
    from verification.session import AnnotationSession

    store = FileSessionStore(env.results / "sessions")
    q = ThreadTaskQueue(background=False)
    with mock.patch("infra.settings.make_session_store", return_value=store):
        assisted = chain(q, q.submit("open_session", open_payload(env, owner=11)))
        manual = chain(q, q.submit("open_session", open_payload(env, owner=11, mode="manual")))
    mine = get_registry().get("fake_a")
    made = store.load(assisted.result["session_key"]).detector
    assert made == {"detector_config_hash": mine.config_hash, "checkpoint_hash": mine.checkpoint_hash,
                    "score_threshold": 0.6}                                  # the model's (registry)
    assert store.load(assisted.result["session_key"]).model == "fake_a"
    assert store.load(manual.result["session_key"]).model is None
    assert store.load(manual.result["session_key"]).detector is None            # no detector in manual mode
    again = AnnotationSession.from_dict(store.load(assisted.result["session_key"]).to_dict())
    assert again.detector == made and AnnotationSession.from_dict({**again.to_dict(), "detector": None}).detector is None
