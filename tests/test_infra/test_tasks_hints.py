"""Hints in the detection and opening jobs (docs/adr/0041), thread mode with the fake detector (a
weaker Car, score 0.5, at (20, 5) on even frames): one network pass for proposals and hints, the hints
cache per model and per lower bound, the hints-only job of a cached session, and a failing hints job
that opens the session without hints."""
import json
from unittest import mock

import pytest

import tests.fakes
from infra.jobs import ThreadTaskQueue
from infra.settings import get_settings
from pipeline import hints_cache
from tests.model_registry import FAKE_REGISTRY, use_registry, write_registry
from tests.test_infra.test_tasks import (
    FRAMES,
    cache_files,
    chain,
    hint_files,
    open_payload,
    payload,
)


def run(q, kind, p):
    st = q.status(q.submit(kind, p))
    assert st.state == "done", st.message
    return st


def read(env, name):
    return json.loads((env.results / name).read_text())


def opened(env, store, owner=3, model="fake_a"):
    q = ThreadTaskQueue(background=False)
    with mock.patch("infra.settings.make_session_store", return_value=store):
        first = q.submit("open_session", open_payload(env, owner=owner, model=model))
        return q, q.status(first), chain(q, first)


@pytest.fixture
def store(env):
    from infra.sessions import FileSessionStore

    return FileSessionStore(env.results / "sessions")


def test_one_network_pass_gives_proposals_and_hints(env):
    q = ThreadTaskQueue(background=False)
    st = run(q, "detect_track", payload(env.folder))
    assert tests.fakes.LOADS == 1                                            # one detector, one pass
    proposals = read(env, cache_files(env.results)[0])
    assert all([b["score"] for b in f] == [0.9] for f in proposals["frames"])    # the 0.5 Car is not a proposal
    assert hint_files(env.results) == [st.result["hints_key"]]
    hints = read(env, st.result["hints_key"])
    assert [[(h["id"], h["box"]["x"], h["score"]) for h in f] for f in hints["frames"]] == \
        [[(f"{i}:0", 20.0, 0.5)] if i % 2 == 0 else [] for i in range(FRAMES)]
    assert hints["meta"]["hints"] == {"min_score": 0.4, "max_bev_iou_with_system": 0.1, "source": "E10 A"}
    assert {k: v for k, v in hints["meta"].items() if k not in ("hints", "git_commit")} == \
        {k: v for k, v in proposals["meta"].items() if k != "git_commit"}


def test_hints_are_cached_per_model_and_per_lower_bound(env, monkeypatch, tmp_path):
    q = ThreadTaskQueue(background=False)
    run(q, "detect_track", payload(env.folder))
    run(q, "detect_track", payload(env.folder, model="fake_b"))
    assert len(hint_files(env.results)) == 2                                  # one per model
    # the same models with another hint_min_score: the existing entries are not reused
    root = FAKE_REGISTRY.parent
    reg = write_registry(tmp_path / "r.yaml", {"fake_a": (root / "fake_a.yaml", root / "fake_a_weights.txt")},
                         hint_min_score=0.45)
    use_registry(monkeypatch, reg)
    from detection.fov import sequence_mode
    from detection.registry import get_registry
    from pipeline.detect_track import current_meta
    from pipeline.session_builder import file_names, make_args, open_sequence

    args = make_args(folder=str(env.folder))
    seq = open_sequence(args)
    meta = current_meta(0.6, sequence_mode(seq, "auto"), None, "fake_a")
    from infra.blob import LocalBlobStore

    blobs = LocalBlobStore(env.results)
    name = file_names(args)[1]
    assert hints_cache.find(blobs, name, range(FRAMES), hints_cache.hints_meta(meta, 0.4)) is not None
    assert hints_cache.find(blobs, name, range(FRAMES), hints_cache.hints_meta(meta, 0.45)) is None
    assert get_registry().get("fake_a").hint_min_score == 0.45


def test_an_opening_with_cached_proposals_gets_a_hints_only_job(env, store, monkeypatch):
    """Proposals cached without hints (made with hints off); with hints on, the opening adds a gpu job
    that computes the hints against the cached tracker output; proposals and session unchanged."""
    monkeypatch.setenv("LAL_HINTS_ENABLED", "false")
    get_settings.cache_clear()
    _, _, last = opened(env, store)
    assert last.result["hints_key"] is None and hint_files(env.results) == []
    key = last.result["session_key"]
    name = cache_files(env.results)[0]
    data = read(env, name)                      # the cached tracker output gets a box over the hint of frame 0
    data["frames"][0].append({**data["frames"][0][0], "x": 20.0, "y": 5.0, "track_id": 99})
    (env.results / name).write_text(json.dumps(data))
    before = (env.results / name).read_bytes()
    session_before = store.load(key).to_dict(include_events=False)

    monkeypatch.setenv("LAL_HINTS_ENABLED", "true")
    get_settings.cache_clear()
    loads = tests.fakes.LOADS
    _q, first, last = opened(env, store)
    assert first.result["next_job"] and last.kind == "open_session_hints" and last.state == "done", last.message
    assert last.result["session_key"] == key and last.result["hints_key"] == hint_files(env.results)[0]
    hints = read(env, last.result["hints_key"])["frames"]
    assert hints[0] == [] and [h["id"] for h in hints[2]] == ["2:0"]        # frame 0: the cached system covers it
    assert (env.results / name).read_bytes() == before and tests.fakes.LOADS == loads + 1
    assert store.load(key).to_dict(include_events=False) == session_before
    # the next opening finds the hints: no gpu job
    _, first, last = opened(env, store)
    assert "next_job" not in first.result and first.result["hints_key"] == last.result["hints_key"]


def test_a_failing_hints_job_opens_the_session_without_hints_and_the_next_opening_tries_again(env, store, monkeypatch):
    monkeypatch.setenv("LAL_HINTS_ENABLED", "false")
    get_settings.cache_clear()
    _, _, last = opened(env, store)
    key = last.result["session_key"]
    monkeypatch.setenv("LAL_HINTS_ENABLED", "true")
    get_settings.cache_clear()

    def boom(*a, **k):
        raise RuntimeError("the GPU fell over")

    with mock.patch("pipeline.detect_track.hints_for_tracked", boom):
        _, _first, last = opened(env, store)
    assert last.kind == "open_session_hints" and last.state == "done"                 # the opening did not fail
    assert last.result["session_key"] == key and last.result["hints_key"] is None
    assert last.result["hints_message"] == "hints unavailable for this session: RuntimeError: the GPU fell over"
    ev = [e for e in store.events(key) if e.action == "hints_unavailable"]
    assert len(ev) == 1 and "the GPU fell over" in ev[0].detail["reason"]
    assert hint_files(env.results) == []                                               # nothing cached
    _, _, last = opened(env, store)                                                    # tries again
    assert last.kind == "open_session_hints" and last.result["hints_key"] == hint_files(env.results)[0]


def test_without_a_gpu_worker_for_the_model_the_session_opens_without_hints(env, store, monkeypatch):
    monkeypatch.setenv("LAL_HINTS_ENABLED", "false")
    get_settings.cache_clear()
    opened(env, store)
    monkeypatch.setenv("LAL_HINTS_ENABLED", "true")
    get_settings.cache_clear()
    with mock.patch("infra.worker_detector.can_detect", return_value=False):
        _, first, last = opened(env, store)
    assert "next_job" not in first.result and last.result["hints_key"] is None
    assert last.result["hints_message"] == "hints unavailable for this session: no running GPU worker has model fake_a"


def test_manual_mode_and_switched_off_hints_compute_nothing(env, store, monkeypatch):
    q = ThreadTaskQueue(background=False)
    with mock.patch("infra.settings.make_session_store", return_value=store):
        st = q.status(q.submit("open_session", open_payload(env, mode="manual", model=None)))
    assert st.result["hints_key"] is None and "hints_message" not in st.result and hint_files(env.results) == []
    monkeypatch.setenv("LAL_HINTS_ENABLED", "false")
    get_settings.cache_clear()
    st = run(ThreadTaskQueue(background=False), "detect_track", payload(env.folder))
    assert "hints_key" not in st.result and hint_files(env.results) == []
