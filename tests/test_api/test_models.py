"""Detector models through the API (docs/adr/0040), with the fake registry (tests/fake_models):
GET /models, the model of an opening (default, 400, 409), two sessions of one sequence with two
models, the model in the tab state and the sessions list, waiting for a GPU worker."""
import pytest

from tests.test_api.test_flow import anna, upload  # noqa: F401  (the fixture and the helper)

pytestmark = pytest.mark.postgres


def items(c):
    r = c.get("/api/v1/models")
    assert r.status_code == 200, r.text
    return {m["id"]: m for m in r.json()["items"]}


def test_models_are_unknown_until_a_gpu_worker_published_them(api, anna):
    from infra import worker_detector as wd

    ms = items(anna)
    assert list(ms) == ["fake_a", "fake_b", "fake_missing"] and ms["fake_a"]["default"]
    assert all(m["available"] is None and m["reason"] == "status unknown, GPU worker unavailable" for m in ms.values())
    assert sorted(wd.publish_fingerprints()) == ["fake_a", "fake_b"]          # what a GPU worker does at start
    ms = items(anna)
    assert (ms["fake_a"]["available"], ms["fake_b"]["available"]) == (True, True)
    assert ms["fake_missing"]["available"] is False and ms["fake_missing"]["reason"] == "no running GPU worker has this model"
    assert ms["fake_b"]["classes"] == ["Car"] and ms["fake_b"]["score_threshold"] == 0.6
    assert ms["fake_b"]["hint_min_score"] == 0.4


def test_the_model_of_an_opening(api, anna):
    from infra import worker_detector as wd

    seq = upload(anna)
    bad = anna.post("/api/v1/tabs", {"sequence_id": seq["id"], "mode": "assisted", "model": "nope"})
    assert bad.status_code == 400 and bad.json()["error"]["code"] == "unknown_model"
    manual = anna.post("/api/v1/tabs", {"sequence_id": seq["id"], "mode": "manual", "model": "fake_a"})
    assert manual.status_code == 400 and manual.json()["error"]["code"] == "model_in_manual_mode"
    wd.publish_fingerprints()
    gone = anna.post("/api/v1/tabs", {"sequence_id": seq["id"], "mode": "assisted", "model": "fake_missing"})
    assert gone.status_code == 409 and gone.json()["error"]["code"] == "model_unavailable"
    assert "no running GPU worker has this model" in gone.json()["error"]["message"]


def test_two_models_two_sessions_and_the_model_everywhere(api, anna):
    seq = upload(anna)
    a = api.open_tab(anna, seq["id"], "assisted")                             # no model: the default
    b = api.open_tab(anna, seq["id"], "assisted", model="fake_b")
    sa, sb = (anna.get(f"/api/v1/tabs/{s}/state?frame=0").json() for s in (a, b))
    assert (sa["model"], sa["model_name"]) == ("fake_a", "Fake model A")
    assert (sb["model"], sb["model_name"]) == ("fake_b", "Fake model B - cars only")
    sessions = {s["key"]: s for s in anna.get("/api/v1/sessions?limit=50").json()["items"]}
    assert sorted(k.rsplit("_assisted_", 1)[1] for k in sessions) == ["fake_a", "fake_b"]
    assert {s["model_name"] for s in sessions.values()} == {"Fake model A", "Fake model B - cars only"}
    # the same model again resumes its session, the other one is untouched
    again = api.open_tab(anna, seq["id"], "assisted", model="fake_b")
    assert anna.get(f"/api/v1/tabs/{again}/state?frame=0").json()["model"] == "fake_b"
    assert len(anna.get("/api/v1/sessions?limit=50").json()["items"]) == 2


def test_an_opening_that_needs_detection_says_it_waits_for_a_gpu_worker(api, anna):
    seq = upload(anna)
    r = anna.post("/api/v1/tabs", {"sequence_id": seq["id"], "mode": "assisted"})
    assert r.status_code == 201                                   # availability unknown: allowed
    assert api.drain(queue="cpu") == ["done"]                     # cpu step: no cache, gpu job queued
    st = anna.get(f"/api/v1/tabs/{r.json()['sid']}").json()
    assert st["status"] == "loading" and st["progress"]["state"] == "queued"
    assert st["progress"]["message"].startswith("waiting for a GPU worker")
    assert api.drain() == ["done"]                                # a GPU worker comes
    assert anna.get(f"/api/v1/tabs/{r.json()['sid']}").json()["status"] == "ready"


def test_a_cached_sequence_opens_without_a_gpu_worker(api, anna):
    """Detection ran once; with no GPU worker publishing (availability unknown) another user's opening
    of the same folder is built on the cpu queue from the cache."""
    seq = upload(anna)
    api.open_tab(anna, seq["id"], "assisted")                     # detection (gpu step)
    api.user("boss", "admin")
    admin = api.login("boss", "tab-cccccccc")
    bob = api.user("bob").id
    for owner in (anna.user["id"], bob):
        admin.post("/api/v1/sequences/register", {"path": "drive_a", "owner_id": owner})
    seqs = admin.get("/api/v1/sequences?limit=50").json()["items"]
    a_reg = next(s for s in seqs if s["owner_id"] == anna.user["id"] and s["source"] == "folder")
    b_reg = next(s for s in seqs if s["owner_id"] == bob)
    anna.post("/api/v1/tabs", {"sequence_id": a_reg["id"], "mode": "assisted"})
    assert api.drain() == ["done", "done"]                        # new folder: detection
    b = api.login("bob", "tab-bbbbbbbb").post("/api/v1/tabs", {"sequence_id": b_reg["id"], "mode": "assisted"}).json()
    assert api.drain(queue="cpu") == ["done"]                     # cache hit on cpu, nothing for a gpu
    assert api.login("bob", "tab-bbbbbbbb").get(f"/api/v1/tabs/{b['sid']}").json()["status"] == "ready"
