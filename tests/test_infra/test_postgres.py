"""PostgreSQL: migrations, JSON session import, PgSessionStore (marker `postgres`; the web API on
PostgreSQL is tested in tests/test_api)."""
import json

import pytest

from common.boxes import BoundingBox3D
from infra.pg_sessions import PgSessionStore
from infra.sessions import RevisionConflict
from verification.session import AnnotationSession

pytestmark = pytest.mark.postgres


def box(x, tid=0):
    return BoundingBox3D(x, 0.0, -1.0, 4.0, 1.8, 1.5, 0.0, "Car", 0.9, tid)


def test_migrations_match_the_models_and_downgrade_cleanly(pg_url):
    from alembic.autogenerate import compare_metadata
    from alembic.migration import MigrationContext
    from sqlalchemy import create_engine, inspect

    from infra.db import Base
    from infra.migrate import downgrade, upgrade

    engine = create_engine(pg_url)
    with engine.connect() as c:
        diff = compare_metadata(MigrationContext.configure(c), Base.metadata)
    assert diff == [], diff
    downgrade(pg_url, "base")
    assert set(inspect(create_engine(pg_url)).get_table_names()) <= {"alembic_version"}
    upgrade(pg_url)
    assert {"users", "sequences", "jobs", "sessions", "session_events"} <= set(inspect(engine).get_table_names())


def test_import_json_sessions(pg_engine, tmp_path):
    from scripts.legacy.import_sessions import import_folder

    s = AnnotationSession.from_tracking("0000", [[box(10)], [box(11)]])
    s.accept(0, 0)
    s.save(tmp_path / "a_assisted.json")
    v1 = json.loads((tmp_path / "a_assisted.json").read_text())
    for k in ("revision", "undo", "redo"):
        del v1[k]
    v1["version"] = 1
    (tmp_path / "old_assisted.json").write_text(json.dumps(v1))
    (tmp_path / "broken.json").write_text("{not json")

    store = PgSessionStore(pg_engine)
    out = import_folder(tmp_path, store)
    assert out["imported"] == ["a_assisted_unknown", "old_assisted_unknown"] and list(out["failed"]) == ["broken"]
    a = store.load("a_assisted_unknown")
    assert a.revision == 1 and a.undo() == "accept"                 # v2: history imported
    assert [e.action for e in store.events("a_assisted_unknown")] == [e.action for e in s.events]
    assert store.load("old_assisted_unknown").revision == 0                  # v1: revision 0
    again = import_folder(tmp_path, store)
    assert again["imported"] == [] and again["skipped"] == ["a_assisted_unknown", "old_assisted_unknown"]
    assert import_folder(tmp_path, store, replace=True)["imported"] == ["a_assisted_unknown", "old_assisted_unknown"]
    assert len(store.events("a_assisted_unknown")) == len(s.events)          # replaced, not doubled


def test_concurrent_saves_one_wins(pg_engine):
    store = PgSessionStore(pg_engine)
    store.create("k", AnnotationSession.from_tracking("0000", [[box(10)], [box(11)]]))
    a, b = store.load("k"), store.load("k")
    a.accept(0, 0)
    b.reject(0, 0)
    store.save("k", a, expected_revision=0)
    with pytest.raises(RevisionConflict):
        store.save("k", b, expected_revision=0)
    assert store.load("k").annotations(0)[0].status.value == "accepted"


@pytest.fixture
def fresh_db_url():
    """An empty throw-away database (for migration tests that start below head)."""
    import os
    import uuid

    from sqlalchemy import create_engine, text

    from tests.conftest import DEFAULT_ADMIN_URL

    admin_url = os.environ.get("LAL_TEST_DATABASE_URL", DEFAULT_ADMIN_URL)
    name = f"lal_mig_{uuid.uuid4().hex[:8]}"
    admin = create_engine(admin_url, isolation_level="AUTOCOMMIT")
    with admin.connect() as c:
        c.execute(text(f'CREATE DATABASE "{name}"'))
    yield admin_url.rsplit("/", 1)[0] + "/" + name
    with admin.connect() as c:
        c.execute(text(f'DROP DATABASE "{name}" WITH (FORCE)'))
    admin.dispose()


def test_migration_0002_moves_documents_into_rows_and_back(fresh_db_url):
    from sqlalchemy import create_engine, text

    from infra.migrate import downgrade, upgrade

    upgrade(fresh_db_url, "0001")
    s = AnnotationSession.from_tracking("0000", [[box(10), box(20, 1)], [box(11)], [], [box(13)], []])
    s.accept(0, 0)
    s.accept_track(1)
    s.edit(3, 0, x=99.0)
    s.undo()                                                         # one step on the redo stack
    phase2_doc = s.to_dict(include_events=False)                     # the whole document of phase 2
    engine = create_engine(fresh_db_url)
    with engine.begin() as c:
        c.execute(text("INSERT INTO sessions (key, document, revision, status) "
                       "VALUES ('k', CAST(:d AS jsonb), :r, 'open')"), {"d": json.dumps(phase2_doc), "r": s.revision})

    upgrade(fresh_db_url, "0002")
    with engine.connect() as c:
        meta = c.execute(text("SELECT document FROM sessions WHERE key = 'k'")).scalar_one()
        frames = c.execute(text("SELECT frame FROM session_frames WHERE session_key = 'k' ORDER BY frame")).scalars().all()
        stacks = c.execute(text("SELECT stack, label FROM session_history WHERE session_key = 'k' ORDER BY id")).all()
    assert set(meta) == {"version", "sequence", "mode", "frame_offset", "num_frames", "next_track_id"}
    assert frames == [0, 1, 2, 3]       # frame 2: the interpolated box of track 0; empty frame 4 has no row
    assert [tuple(r) for r in stacks] == [("undo", "accept"), ("undo", "accept_track"), ("redo", "edit")]
    loaded = PgSessionStore(engine).load("k")
    assert loaded.to_dict(include_events=False)["frames"] == phase2_doc["frames"]
    assert loaded.revision == s.revision and loaded.redo() == "edit"

    downgrade(fresh_db_url, "0001")
    with engine.connect() as c:
        back = c.execute(text("SELECT document FROM sessions WHERE key = 'k'")).scalar_one()
        tables = set(c.execute(text("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")).scalars())
    assert back == phase2_doc                                         # the whole document again
    assert "session_frames" not in tables and "session_history" not in tables
    engine.dispose()


def test_an_action_writes_only_the_frames_it_changed(pg_engine):
    from sqlalchemy import event

    store = PgSessionStore(pg_engine)
    store.create("k", AnnotationSession.from_tracking("0000", [[box(10 + i)] for i in range(50)]))
    s = store.load("k")
    s.accept(7, 0)
    frame_rows = []

    def count(conn, cursor, statement, params, context, executemany):
        if "session_frames" in statement and statement.lstrip().upper().startswith("INSERT"):
            frame_rows.append(len(params) if executemany else 1)

    event.listen(pg_engine, "before_cursor_execute", count)
    try:
        store.save("k", s, expected_revision=0)
    finally:
        event.remove(pg_engine, "before_cursor_execute", count)
    assert sum(frame_rows) == 1                                       # frame 7 only
    assert store.load("k").annotations(7)[0].status.value == "accepted"


def test_import_writes_frames_and_history_rows(pg_engine, tmp_path):
    from sqlalchemy import text

    from scripts.legacy.import_sessions import import_folder

    s = AnnotationSession.from_tracking("0000", [[box(10)], [box(11)], []])
    s.accept_track(0)
    s.save(tmp_path / "x_assisted.json")
    import_folder(tmp_path, PgSessionStore(pg_engine))
    with pg_engine.connect() as c:
        frames = c.execute(text("SELECT frame FROM session_frames WHERE session_key = 'x_assisted_unknown' "
                                "ORDER BY frame")).scalars().all()
        history = c.execute(text("SELECT stack, label FROM session_history WHERE session_key = 'x_assisted_unknown'")).all()
    assert frames == [0, 1] and [tuple(h) for h in history] == [("undo", "accept_track")]


def _old_session():
    s = AnnotationSession.from_tracking("0000", [[box(10)], [box(11)]])
    s.accept(0, 0)
    s.reject(1, 0)
    s.undo()
    return s


def test_assign_owner_moves_a_session_with_its_frames_history_and_events(pg_engine):
    from infra.auth import UserStore
    from infra.sessions import SessionExists, SessionNotFound

    uid = UserStore(pg_engine).create("anna", "a long password 1").id
    store = PgSessionStore(pg_engine)
    s = _old_session()
    store.create("0000_assisted", s)
    assert store.unowned() == [("0000_assisted", "0000")]
    store.assign_owner("0000_assisted", uid, f"u{uid}_training_0000_assisted")
    assert not store.exists("0000_assisted") and store.owner(f"u{uid}_training_0000_assisted") == uid
    moved = store.load(f"u{uid}_training_0000_assisted")
    assert moved.annotations(0)[0].status.value == "accepted" and moved.redo() == "reject"   # frames + history
    assert [e.action for e in store.events(f"u{uid}_training_0000_assisted")] == [e.action for e in s.events]
    assert store.unowned() == []
    with pytest.raises(ValueError, match="already belongs"):
        store.assign_owner(f"u{uid}_training_0000_assisted", uid, "x")
    with pytest.raises(SessionNotFound):
        store.assign_owner("missing", uid, "y")
    store.create("training_0000_assisted", _old_session())             # its new key is taken
    with pytest.raises(SessionExists):
        store.assign_owner("training_0000_assisted", uid, f"u{uid}_training_0000_assisted")
    assert store.owner("training_0000_assisted") is None              # left as it was
    store.lock("training_0000_assisted", "someone")
    with pytest.raises(ValueError, match="locked"):
        store.assign_owner("training_0000_assisted", uid, f"u{uid}_other")


def test_import_with_an_owner_uses_the_key_a_tab_opens(pg_engine, tmp_path):
    from argparse import Namespace

    from detection.registry import get_registry
    from infra.auth import UserStore
    from pipeline.session_builder import make_args, session_keys
    from scripts.legacy.import_sessions import import_folder

    uid = UserStore(pg_engine).create("anna", "a long password 1").id
    old = _old_session()
    pp = get_registry().get("pointpillars")                 # the model that made it (docs/adr/0040)
    old.detector = {"detector_config_hash": pp.config_hash, "checkpoint_hash": pp.checkpoint_hash,
                    "score_threshold": 0.6}
    old.save(tmp_path / "0000_assisted.json")
    other = _old_session()                                  # no detector record: its model is unknown
    other.sequence = "0001"
    other.save(tmp_path / "0001_assisted.json")
    store = PgSessionStore(pg_engine)
    out = import_folder(tmp_path, store, owner_id=uid)
    tab_key = session_keys(Namespace(**vars(make_args(sequence="0000", split="training", mode="assisted",
                                                      model="pointpillars")), owner=uid))[0]
    assert out["imported"] == [tab_key, f"u{uid}_training_0001_assisted_unknown"] and store.owner(tab_key) == uid
    assert store.load(tab_key).model == "pointpillars"
    assert store.load(f"u{uid}_training_0001_assisted_unknown").model == "unknown"


def test_assign_session_owner_script(pg_url, pg_engine, monkeypatch, capsys):
    from infra.auth import UserStore
    from infra.settings import Settings
    from scripts.legacy.assign_session_owner import main

    monkeypatch.setenv("LAL_DATABASE_URL", pg_url)
    monkeypatch.setattr("infra.settings.get_settings", lambda: Settings())   # not the cached settings
    uid = UserStore(pg_engine).create("anna", "a long password 1").id
    store = PgSessionStore(pg_engine)
    for key in ("0000_assisted", "testing_0001_manual"):
        store.create(key, _old_session())
    assert main(["--list"]) == 0 and "2 session(s) without an owner" in capsys.readouterr().out
    assert main(["anna", "--all", "--dry-run"]) == 0
    assert f"0000_assisted -> u{uid}_training_0000_assisted" in capsys.readouterr().out
    assert store.unowned() != []                                       # dry run changed nothing
    assert main(["nobody", "--all"]) == 2
    assert main(["anna", "0000_assisted", "missing"]) == 1             # one assigned, one reported
    assert store.owner(f"u{uid}_training_0000_assisted") == uid
    assert main(["anna", "--all"]) == 0 and store.unowned() == []
    assert store.owner(f"u{uid}_testing_0001_manual") == uid



def test_the_detector_of_a_session_is_stored_with_its_metadata(pg_engine):
    store = PgSessionStore(pg_engine)
    s = AnnotationSession.from_tracking("0000", [[box(10)], [box(11)]])
    s.detector = {"detector_config_hash": "abc", "checkpoint_hash": "def", "score_threshold": 0.5}
    store.create("with_detector", s)
    store.create("without", AnnotationSession.from_tracking("0000", [[box(10)]]))
    assert store.load("with_detector").detector == s.detector and store.load("without").detector is None


ZOO = {"detector_config_hash": "e39199f912022cf9", "checkpoint_hash": "15ffe9d9c348af93", "score_threshold": 0.6}
SECOND = {"detector_config_hash": "d846e512b2a7db8d", "checkpoint_hash": "e779f35c764e0b5e", "score_threshold": 0.6}


def _insert_0005_session(c, key, doc, frames=True):
    from sqlalchemy import text

    c.execute(text("INSERT INTO sessions (key, document, revision, status) VALUES (:k, CAST(:d AS jsonb), 1, 'open')"),
              {"k": key, "d": json.dumps(doc)})
    if frames:
        c.execute(text("INSERT INTO session_frames (session_key, frame, annotations) VALUES (:k, 0, '[]'::jsonb)"),
                  {"k": key})
        c.execute(text("INSERT INTO session_history (session_key, stack, label, frames) "
                       "VALUES (:k, 'undo', 'accept', '{}'::jsonb)"), {"k": key})
        c.execute(text("INSERT INTO session_events (session_key, t, action, frame, detail) "
                       "VALUES (:k, 1.0, 'accept', 0, '{}'::jsonb)"), {"k": key})


def _rows(c, sql):
    from sqlalchemy import text

    return [tuple(r) for r in c.execute(text(sql)).all()]


def test_migration_0006_puts_the_model_into_assisted_sessions_and_back(fresh_db_url):
    """ADR 0040: assisted sessions get the model that generated them (detector record -> registry
    hashes frozen in the migration) or "unknown", and their key the model suffix; children, job
    session keys and the session key in job results follow; the downgrade restores everything."""
    from sqlalchemy import create_engine, text

    from infra.migrate import downgrade, upgrade

    upgrade(fresh_db_url, "0005")
    base = {"version": 2, "sequence": "0000", "frame_offset": 0, "num_frames": 1, "next_track_id": 0}
    engine = create_engine(fresh_db_url)
    with engine.begin() as c:
        _insert_0005_session(c, "u1_training_0000_assisted", {**base, "mode": "assisted", "detector": ZOO})
        _insert_0005_session(c, "u1_training_0001_assisted", {**base, "mode": "assisted", "detector": SECOND})
        _insert_0005_session(c, "u1_training_0002_assisted", {**base, "mode": "assisted"})           # no record
        _insert_0005_session(c, "u1_training_0003_assisted", {**base, "mode": "assisted",
                                                              "detector": {**ZOO, "checkpoint_hash": "other"}})
        _insert_0005_session(c, "u1_training_0000_manual", {**base, "mode": "manual"})
        c.execute(text("INSERT INTO jobs (id, kind, title, state, progress, message, result, session_key, payload) "
                       "VALUES ('j1', 'open_session', '', 'done', 1.0, '', "
                       "CAST(:r AS jsonb), 'u1_training_0000_assisted', '{}'::jsonb)"),
                  {"r": json.dumps({"session_key": "u1_training_0000_assisted", "num_frames": 1})})
        c.execute(text("INSERT INTO jobs (id, kind, title, state, progress, message, result, payload) "
                       "VALUES ('j2', 'open_session', '', 'done', 1.0, '', CAST(:r AS jsonb), '{}'::jsonb)"),
                  {"r": json.dumps({"session_key": "u1_training_0000_manual"})})
    before = {t: _rows(engine.connect(), f"SELECT count(*) FROM {t}") for t in
              ("session_frames", "session_history", "session_events")}

    upgrade(fresh_db_url, "0006")
    with engine.connect() as c:
        sessions = dict(_rows(c, "SELECT key, model FROM sessions"))
        docs = dict(_rows(c, "SELECT key, document ->> 'model' FROM sessions"))
        children = {t: _rows(c, f"SELECT DISTINCT session_key FROM {t} ORDER BY 1") for t in
                    ("session_frames", "session_history", "session_events")}
        jobs = _rows(c, "SELECT id, session_key, result ->> 'session_key', model FROM jobs ORDER BY id")
    assert sessions == {"u1_training_0000_assisted_pointpillars": "pointpillars",
                        "u1_training_0001_assisted_second": "second",
                        "u1_training_0002_assisted_unknown": "unknown",
                        "u1_training_0003_assisted_unknown": "unknown",
                        "u1_training_0000_manual": None}
    assert docs == sessions
    assert children["session_frames"] == [(k,) for k in sorted(sessions)]          # renamed by ON UPDATE CASCADE
    assert children["session_events"] == children["session_history"] == children["session_frames"]
    assert jobs == [("j1", "u1_training_0000_assisted_pointpillars", "u1_training_0000_assisted_pointpillars",
                     "pointpillars"), ("j2", None, "u1_training_0000_manual", None)]
    loaded = PgSessionStore(engine).load("u1_training_0001_assisted_second")
    assert loaded.model == "second" and loaded.detector == SECOND

    downgrade(fresh_db_url, "0005")
    with engine.connect() as c:
        keys = sorted(r[0] for r in _rows(c, "SELECT key FROM sessions"))
        cols = {r[0] for r in _rows(c, "SELECT column_name FROM information_schema.columns WHERE table_name = 'sessions'")}
        jobs = _rows(c, "SELECT id, session_key, result ->> 'session_key' FROM jobs ORDER BY id")
        docs = _rows(c, "SELECT count(*) FROM sessions WHERE document ? 'model'")
        after = {t: _rows(c, f"SELECT count(*) FROM {t}") for t in ("session_frames", "session_history", "session_events")}
    assert keys == ["u1_training_0000_assisted", "u1_training_0000_manual", "u1_training_0001_assisted",
                    "u1_training_0002_assisted", "u1_training_0003_assisted"]
    assert "model" not in cols and docs == [(0,)] and after == before
    assert jobs == [("j1", "u1_training_0000_assisted", "u1_training_0000_assisted"),
                    ("j2", None, "u1_training_0000_manual")]
    engine.dispose()


def test_migration_0006_downgrade_refuses_when_two_models_share_a_sequence(fresh_db_url):
    from sqlalchemy import create_engine

    from infra.migrate import downgrade, upgrade

    upgrade(fresh_db_url, "0005")
    engine = create_engine(fresh_db_url)
    base = {"version": 2, "sequence": "0000", "frame_offset": 0, "num_frames": 1, "next_track_id": 0, "mode": "assisted"}
    with engine.begin() as c:
        _insert_0005_session(c, "u1_training_0000_assisted", {**base, "detector": ZOO})
    upgrade(fresh_db_url, "0006")
    store = PgSessionStore(engine)
    s = AnnotationSession.from_tracking("0000", [[box(10)]])
    s.model = "second"
    store.create("u1_training_0000_assisted_second", s)
    with pytest.raises(Exception, match="downgrade 0006 refused.*u1_training_0000_assisted: "
                                        "u1_training_0000_assisted_pointpillars, u1_training_0000_assisted_second"):
        downgrade(fresh_db_url, "0005")
    with engine.connect() as c:
        assert sorted(r[0] for r in _rows(c, "SELECT key FROM sessions")) == [
            "u1_training_0000_assisted_pointpillars", "u1_training_0000_assisted_second"]   # nothing changed
        assert _rows(c, "SELECT version_num FROM alembic_version") == [("0006",)]
    engine.dispose()


def test_the_model_column_follows_the_session(pg_engine):
    from sqlalchemy import text

    store = PgSessionStore(pg_engine)
    s = AnnotationSession.from_tracking("0000", [[box(10)]])
    s.model = "pv_rcnn"
    store.create("model_col", s)
    with pg_engine.connect() as c:
        assert c.execute(text("SELECT model FROM sessions WHERE key = 'model_col'")).scalar() == "pv_rcnn"
    assert store.load("model_col").model == "pv_rcnn"
    assert [r["model"] for r in store.page(None, 100, 0)[0] if r["key"] == "model_col"] == ["pv_rcnn"]
