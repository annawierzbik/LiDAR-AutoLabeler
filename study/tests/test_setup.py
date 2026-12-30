"""Setup, reset and dump of the user study (docs/adr/0042, sections 5-6) against PostgreSQL, with the
thread queue and the fake detector (no GPU, no KITTI data), and the analysis of that dump."""
import json

import numpy as np
import pytest

import pipeline.session_builder
import tests.fakes
import verification.paths
from infra import worker_detector
from infra.settings import get_settings
from study import analyze_user_study as au
from study import setup_user_study as su
from study.tests.user_study_data import write_kitti, write_study_kitti
from tests.model_registry import use_registry
from verification import cache


# ------------------------------------------------------------------ fragments (no database)
def test_fragments_are_kitti_frames_cropped_to_the_camera_fov(tmp_path):
    from ingestion.calibration import Calibration
    from ingestion.loader import load_point_cloud

    kitti = write_kitti(tmp_path / "kitti", "0007", 8)
    frags = {fid: {"id": fid, "sequence": "0007", "start": start, "frames": n}
             for fid, start, n in (("S", 0, 2), ("F1", 2, 3), ("F2", 5, 3))}
    lines = su.write_fragments(tmp_path / "data", frags, kitti)
    assert lines[1].startswith("F1: ") and "KITTI 0007 frames 2-4" in lines[1]
    calib = Calibration.from_file(kitti / "training" / "calib" / "0007.txt")
    folder = tmp_path / "data" / "user_study" / "F1"
    assert sorted(p.name for p in folder.glob("*.bin")) == ["000000.bin", "000001.bin", "000002.bin"]
    raw = load_point_cloud(kitti / "training" / "velodyne" / "0007" / "000003.bin")
    got = load_point_cloud(folder / "000001.bin")
    want = raw[calib.in_image_fov(raw[:, :3])]
    assert 0 < len(got) < len(raw) and np.array_equal(got, want)
    assert (got[:, 0] > 0).all()                                          # nothing behind the car
    meta = json.loads((folder / "fragment.json").read_text())
    assert (meta["sequence"], meta["start"], meta["frames"], meta["model"]) == ("0007", 2, 3, su.STUDY_MODEL)
    assert su.write_fragments(tmp_path / "data", frags, kitti)[1].endswith("(already there)")   # idempotent
    (folder / "000001.bin").write_bytes(b"\0" * 16)
    with pytest.raises(su.StudyError, match="differs"):
        su.write_fragments(tmp_path / "data", frags, kitti)


# ------------------------------------------------------------------ the stack (PostgreSQL, thread queue)
@pytest.fixture
def stack(tmp_path, monkeypatch, pg_url, pg_engine):
    """Settings of a local stack: PostgreSQL sessions, the thread queue, the fake detector (models
    fake_a / fake_b), a data root with the three fragment folders written from synthetic KITTI."""
    data = write_study_kitti(tmp_path)
    frags = su.load_fragments(data["fragments"])
    su.write_fragments(tmp_path / "data", frags, data["kitti_root"], model="fake_a")
    results = tmp_path / "results"
    monkeypatch.setattr(verification.paths, "RESULTS_DIR", results)
    monkeypatch.setattr(pipeline.session_builder, "RESULTS_DIR", results)
    for k, v in {"LAL_DATABASE_URL": pg_url, "LAL_SESSION_STORE": "postgres", "LAL_DATA_ROOT": str(tmp_path / "data"),
                 "LAL_RESULTS_DIR": str(results), "LAL_WORKER_DETECTOR_FACTORY": "tests.fakes:FakeDetector"}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("LAL_JOB_QUEUE", raising=False)
    monkeypatch.setattr(cache, "_warned", set())
    use_registry(monkeypatch)
    worker_detector.reset()
    tests.fakes.LOADS = 0
    data.update(engine=pg_engine, results=results, data_root=tmp_path / "data", fragment_info=frags)
    yield data
    worker_detector.reset()
    get_settings.cache_clear()


def _passwords(out: str) -> dict:
    return {line.split()[0]: line.split()[2] for line in out.splitlines()
            if line.strip()[:2] in su.PARTICIPANTS and "password:" in line and "unchanged" not in line}


@pytest.mark.postgres
def test_setup_creates_accounts_registers_every_folder_per_participant_and_fills_the_cache(stack, capsys):
    from sqlalchemy import text

    from infra.auth import UserStore

    assert su.setup("fake_a") == 0
    out = capsys.readouterr().out
    passwords = _passwords(out)
    assert sorted(passwords) == list(su.PARTICIPANTS)
    users = UserStore(stack["engine"])
    for p, pw in passwords.items():
        assert users.authenticate(p, pw).role == "annotator"
    with stack["engine"].connect() as c:
        rows = c.execute(text("SELECT owner_id, name, location FROM sequences ORDER BY owner_id, id")).all()
    assert len(rows) == 15
    assert {(r.name, r.location.rsplit("user_study", 1)[1][1:]) for r in rows} == {("S (szkolenie)", "S"),
                                                                                  ("F1", "F1"), ("F2", "F2")}
    assert tests.fakes.LOADS == 1 or tests.fakes.LOADS == 3            # one detector per job in thread mode
    for fid, folder in su.study_folders(stack["data_root"]).items():
        proposals, hints = su.cache_status(su.opening_args(folder, "fake_a"))
        assert proposals and hints, fid
    caches = sorted(p.name for p in stack["results"].glob("*.json"))
    assert len(caches) == 6                                            # proposals + hints of 3 folders, shared

    loads = tests.fakes.LOADS
    assert su.setup("fake_a") == 0                                     # again: nothing new
    out = capsys.readouterr().out
    assert _passwords(out) == {} and out.count("(password unchanged)") == 5
    with stack["engine"].connect() as c:
        assert c.execute(text("SELECT count(*) FROM sequences")).scalar() == 15
        assert c.execute(text("SELECT count(*) FROM users")).scalar() == 5
    assert tests.fakes.LOADS == loads and sorted(p.name for p in stack["results"].glob("*.json")) == caches

    assert su.setup("fake_a", new_passwords=True) == 0
    fresh = _passwords(capsys.readouterr().out)
    assert sorted(fresh) == list(su.PARTICIPANTS) and fresh != passwords
    assert users.authenticate("U2", fresh["U2"]).username == "U2"


@pytest.mark.postgres
def test_setup_refuses_missing_fragments_and_an_admin_named_like_a_participant(stack, tmp_path, monkeypatch):
    from infra.auth import UserStore

    UserStore(stack["engine"]).create("U3", "some password", "admin")
    with pytest.raises(su.StudyError, match="role admin"):
        su.setup("fake_a")
    monkeypatch.setenv("LAL_DATA_ROOT", str(tmp_path / "empty"))
    get_settings.cache_clear()
    with pytest.raises(su.StudyError, match="fragment S"):
        su.setup("fake_a")


def _open(stack, participant: str, fid: str, mode: str, model: str | None = "fake_a"):
    """Open a participant's session as an opening job does (thread queue); returns (key, session)."""
    from sqlalchemy import text

    from infra.jobs import ThreadTaskQueue
    from infra.settings import make_session_store
    from infra.tasks import open_session_payload

    with stack["engine"].connect() as c:
        seq = c.execute(text("SELECT s.id, s.spec, s.owner_id FROM sequences s JOIN users u ON u.id = s.owner_id "
                             "WHERE u.username = :p AND s.location LIKE :loc"),
                        {"p": participant, "loc": f"%{fid}"}).one()
    q = ThreadTaskQueue(background=False)
    st = q.status(q.submit("open_session", open_session_payload(seq.spec, seq.owner_id, seq.id, mode,
                                                                model=model if mode == "assisted" else None)))
    while st.state == "done" and st.result.get("next_job"):            # detection / hints on the gpu queue
        st = q.status(st.result["next_job"])
    assert st.state == "done", st.message
    store = make_session_store()
    return st.result["session_key"], store


@pytest.mark.postgres
def test_reset_deletes_only_that_participants_sessions_and_tabs(stack):
    from sqlalchemy import text

    from infra.tabs import TabStore

    su.setup("fake_a")
    k1, _ = _open(stack, "U1", "F1", "manual")
    k2, _ = _open(stack, "U1", "F2", "assisted")
    k3, _ = _open(stack, "U2", "F1", "assisted")
    with stack["engine"].connect() as c:
        uid = c.execute(text("SELECT id FROM users WHERE username = 'U1'")).scalar()
        seq = c.execute(text("SELECT id FROM sequences WHERE owner_id = :u ORDER BY id"), {"u": uid}).scalar()
        job = c.execute(text("INSERT INTO jobs (id, kind, title, state, progress, message, queue, owner_id) "
                             "VALUES ('j1', 'open_session', '', 'done', 1, '', 'cpu', :u) RETURNING id"),
                        {"u": uid}).scalar()
        c.commit()
    TabStore(stack["engine"]).create("tab1", uid, "c1", seq, job, "t")
    caches = sorted(p.name for p in stack["results"].glob("*.json"))
    assert sorted(su.reset("U1")) == sorted([k1, k2])
    with stack["engine"].connect() as c:
        assert c.execute(text("SELECT key FROM sessions")).scalars().all() == [k3]
        assert c.execute(text("SELECT count(*) FROM session_events WHERE session_key IN (:a, :b)"),
                         {"a": k1, "b": k2}).scalar() == 0
        assert c.execute(text("SELECT count(*) FROM tabs")).scalar() == 0
        assert c.execute(text("SELECT count(*) FROM sequences WHERE owner_id = :u"), {"u": uid}).scalar() == 3
        assert c.execute(text("SELECT count(*) FROM users")).scalar() == 5
    assert sorted(p.name for p in stack["results"].glob("*.json")) == caches
    assert su.reset("U1") == []                                        # idempotent
    with pytest.raises(su.StudyError, match="unknown participant"):
        su.reset("U9")
    with stack["engine"].begin() as c:
        c.execute(text("UPDATE jobs SET state = 'running' WHERE id = 'j1'"))
    with pytest.raises(su.StudyError, match="still running"):
        su.reset("U1")


@pytest.mark.postgres
def test_dump_and_analysis_of_one_participant(stack, tmp_path):
    """U1: F1 manual (key boxes in frames 0 and 4, the interpolated ones accepted), F2 assisted (its track accepted, the
    hint of frame 2 accepted, the one of frame 4 dismissed), an extra assisted F2 session with another
    model; an export job for F2; SUS for both modes."""
    from sqlalchemy import text

    from common.boxes import BoundingBox3D
    from study.tests.user_study_data import CAR

    su.setup("fake_a")
    k_man, store = _open(stack, "U1", "F1", "manual")
    s = store.load(k_man)
    rev = s.revision
    s.add_manual(0, CAR)
    tid = s.annotations(0)[0].box.track_id
    s.add_manual(4, BoundingBox3D(14.0, 0.0, -1.0, 4.0, 1.8, 1.5, 0.0, "Car", 1.0), track_id=tid)
    for f in range(1, 4):                                              # the interpolated boxes (MAX_GAP 3)
        s.accept(f, 0)
    store.save(k_man, s, rev)

    k_ass, store = _open(stack, "U1", "F2", "assisted")
    s = store.load(k_ass)
    rev = s.revision
    s.accept_track(0)                                                  # the fake detector's one track
    f2 = su.study_folders(stack["data_root"])["F2"]
    _, key = su.cache_status(su.opening_args(f2, "fake_a"))
    hints = json.loads((stack["results"] / key).read_text())
    assert hints["frames"][2] and hints["frames"][4]
    h2 = BoundingBox3D(**hints["frames"][2][0]["box"])
    s.accept_hint(2, "2:0", h2, h2.score)
    s.dismiss_hint(4, "4:0")
    store.save(k_ass, s, rev)
    _open(stack, "U1", "F2", "assisted", model="fake_b")              # a deviation
    with stack["engine"].connect() as c:
        uid = c.execute(text("SELECT id FROM users WHERE username = 'U1'")).scalar()
    from pipeline.session_builder import make_args

    payload = {"session_key": k_ass, "revision": store.stored_revision(k_ass), "owner_id": uid,
               "sequence": vars(make_args(folder=str(f2))), "format": "lidar", "include_unreviewed": False,
               "include_empty": True}
    with stack["engine"].begin() as c:                                 # the export job as the API stores it
        c.execute(text("INSERT INTO jobs (id, kind, title, state, progress, message, queue, owner_id, payload) "
                       "VALUES ('e1', 'export', '', 'done', 1, '', 'cpu', :u, CAST(:p AS JSONB))"),
                  {"u": uid, "p": json.dumps(payload)})

    data = au.dump("fake_a")
    assert sorted(data["participants"]) == list(su.PARTICIPANTS)
    assert sorted(data["fragments"]) == ["F1", "F2", "S"] and data["fragments"]["F2"]["hints"]["frames"][2]
    assert len(data["sessions"]) == 3 and [e["id"] for e in data["exports"]] == ["e1"]
    dump_path = tmp_path / "dump.json"
    dump_path.write_text(json.dumps(data))
    sus = tmp_path / "sus.csv"
    sus.write_text("participant,mode,q1,q2,q3,q4,q5,q6,q7,q8,q9,q10\n"
                   "U1,manual,3,3,3,3,3,3,3,3,3,3\nU1,assisted,4,2,4,2,4,2,4,2,4,2\n")
    assign = tmp_path / "assignments.csv"
    su.write_assignments(assign, "fake_a")
    out = au.analyze(dump_path, sus, stack["kitti_root"], stack["fragments"], assign, tmp_path / "tables",
                     tmp_path / "figures")
    rows = {(r["participant"], r["mode"]): r for r in out["rows"]}
    man, ass = rows[("U1", "manual")], rows[("U1", "assisted")]
    assert (man["fragment"], ass["fragment"]) == ("F1", "F2")
    assert man["deviation"] == "not exported"
    assert ass["deviation"] == "assisted session with model fake_b"
    assert man["frames_reached"] == 5 and man["n_add"] == 2 and man["n_accept"] == 3
    assert not man["exported"] and man["exported_frames"] == 5          # never exported: the default options
    assert 0 < man["recall_3d"] < 1 and man["recall_3d_reached"] > man["recall_3d"]
    assert ass["exported"] and ass["export_include_empty"] is True
    assert (ass["hints_total"], ass["hints_accepted"], ass["hints_dismissed"]) == (3, 1, 1)
    assert ass["n_hint_accept"] == 1 and ass["n_hint_dismiss"] == 1 and ass["n_accept_track"] == 1
    # FakeDetector: its Car drifts away from the GT Car after frame 1; the accepted hint has no GT
    assert 0 < ass["recall_3d"] < 1 and 0 < ass["precision_3d"] < 1 and ass["ids"] == 0
    assert ass["mota"] is not None and ass["recall_bev"] >= ass["recall_3d"]
    assert (man["sus"], ass["sus"]) == (50.0, 75.0)
    assert (man["predicted_v21_ratio"], ass["predicted_v21_ratio"]) == (0.8, 0.75)
    assert rows[("U2", "manual")]["deviation"] == "no task session"
    assert out["ratios"][0]["participant"] == "U1" and out["ratios"][-1]["participant"] == "median"
    assert out["ratios"][0]["measured_ratio"] == pytest.approx(ass["active_s"] / man["active_s"])
    for k in ("tasks_csv", "tasks_tex", "ratio_csv", "ratio_tex", "figure"):
        assert out[k].exists() and out[k].stat().st_size > 0, k
    assert "U1$^{*}$" in out["tasks_tex"].read_text(encoding="utf-8")   # deviations are marked
