"""Model registry, removed settings and session keys with the model (docs/adr/0040); no GPU."""
import json
from argparse import Namespace

import pytest

from detection.registry import UNKNOWN, UnknownModel, load_registry
from tests.model_registry import FAKE_REGISTRY, use_registry, write_registry


def test_the_application_registry():
    reg = load_registry()
    assert reg.default == "pointpillars"
    assert [e.id for e in reg] == ["pointpillars", "pointpillars_clean", "second", "pv_rcnn", "voxel_rcnn_car",
                                   "pointpillars_nuscenes"]
    assert reg.get("voxel_rcnn_car").classes == ("Car",) and "cars only" in reg.get("voxel_rcnn_car").name
    assert reg.get("pointpillars_nuscenes").name == "PointPillars fine-tuned on nuScenes"
    assert {(e.score_threshold, e.hint_min_score) for e in reg} == {(0.6, 0.4)}
    assert reg.get(None).id == "pointpillars"
    with pytest.raises(UnknownModel, match="unknown model 'nope'"):
        reg.get("nope")


def test_the_registry_hashes_equal_the_frozen_ones_of_migration_0006():
    import importlib.util

    from detection.paths import PROJECT_ROOT

    spec = importlib.util.spec_from_file_location(
        "m0006", PROJECT_ROOT / "migrations" / "versions" / "0006_detector_model_in_sessions.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.MODELS == {e.id: (e.config_hash, e.checkpoint_hash) for e in load_registry()}


def test_availability_missing_and_changed_files(tmp_path):
    tools = tmp_path / "tools" / "cfgs" / "m"
    tools.mkdir(parents=True)
    cfg, ckpt = tools / "m.yaml", tmp_path / "m.pth"
    cfg.write_text("MODEL: x\n")
    ckpt.write_bytes(b"w" * 100)
    reg = load_registry(write_registry(tmp_path / "r.yaml", {"m": (cfg, ckpt)}))
    e = reg.get("m")
    assert e.available() and e.reason() == ""
    ckpt.write_bytes(b"v" * 101)
    assert not e.available() and e.reason() == "weights differ from the registry"
    ckpt.unlink()
    assert e.reason() == "weights missing"
    ckpt.write_bytes(b"w" * 100)
    cfg.write_text("MODEL: y\n")
    assert e.reason() == "config differs from the registry"
    cfg.unlink()
    assert e.reason() == "config missing"


def test_a_config_with_other_line_endings_is_the_same_config(tmp_path):
    tools = tmp_path / "tools" / "cfgs" / "m"
    tools.mkdir(parents=True)
    cfg, ckpt = tools / "m.yaml", tmp_path / "m.pth"
    cfg.write_bytes(b"MODEL: x\r\nA: 1\r\n")                 # a Windows checkout
    ckpt.write_bytes(b"w")
    e = load_registry(write_registry(tmp_path / "r.yaml", {"m": (cfg, ckpt)})).get("m")
    cfg.write_bytes(b"MODEL: x\nA: 1\n")                     # the Linux image
    assert e.available()


def test_the_fake_registry_of_the_tests():
    reg = load_registry(FAKE_REGISTRY)
    assert [(e.id, e.available()) for e in reg] == [("fake_a", True), ("fake_b", True), ("fake_missing", False)]
    assert reg.by_hashes("591703f9801c531b", "3db88d9847a25c4a").id == "fake_b"
    assert reg.name_of(UNKNOWN) == "unknown model" and reg.name_of(None) is None


def test_removed_settings_stop_start_up_with_instructions():
    from infra.settings import RemovedSetting, check_removed

    check_removed({"LAL_WORKER_DETECTOR_FACTORY": "tests.fakes:FakeDetector"})       # still a setting
    with pytest.raises(RemovedSetting) as e:
        check_removed({"LAL_WORKER_DETECTOR_CONFIG": "x.yaml", "LAL_WORKER_SCORE_THRESHOLD": "0.5"})
    text = str(e.value)
    assert "LAL_WORKER_DETECTOR_CONFIG is no longer read" in text and "LAL_WORKER_SCORE_THRESHOLD" in text
    assert "registry" in text and "Remove them" in text and "LAL_DEFAULT_DETECTOR" in text


def test_a_celery_worker_with_a_removed_setting_exits_with_the_message():
    import os
    import subprocess
    import sys

    from detection.paths import PROJECT_ROOT

    env = {**os.environ, "LAL_WORKER_DETECTOR_CHECKPOINT": "old.pth"}
    out = subprocess.run([sys.executable, "-c", "import infra.celery_app"], check=False, cwd=PROJECT_ROOT, env=env,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 2
    assert "ERROR: Removed settings are still set" in out.stderr and "Traceback" not in out.stderr


def args(**kw):
    from pipeline.session_builder import make_args

    return make_args(**{"data_root": "data/raw", "split": "training", "sequence": "0000", **kw})


def test_session_keys_carry_the_model_in_assisted_mode(monkeypatch):
    from pipeline.session_builder import mode_tag, modelless_keys, session_keys

    use_registry(monkeypatch)
    assert session_keys(args(mode="manual"))[0] == "training_0000_manual"
    assert session_keys(args(mode="assisted"))[0] == "training_0000_assisted_fake_a"         # the default
    assert session_keys(args(mode="assisted", model="fake_b", stop=4))[0] == "training_0000_f0-4_assisted_fake_b"
    assert session_keys(Namespace(**vars(args(mode="assisted", model="fake_b")), owner=3))[0] == \
        "u3_training_0000_assisted_fake_b"
    assert mode_tag(args(mode="manual", model="fake_b")) == "manual"
    assert modelless_keys(args(mode="assisted")) == ["training_0000_assisted", "0000_assisted"]
    assert modelless_keys(Namespace(**vars(args(mode="assisted")), owner=3)) == ["u3_training_0000_assisted"]
    with pytest.raises(UnknownModel):
        session_keys(args(mode="assisted", model="nope"))


def test_dedupe_keys_differ_by_model():
    from infra.tasks import dedupe_key, open_session_payload

    a = open_session_payload({"folder": "/x"}, 1, 1, "assisted", model="fake_a")
    b = open_session_payload({"folder": "/x"}, 1, 1, "assisted", model="fake_b")
    m = open_session_payload({"folder": "/x"}, 1, 1, "manual", model="fake_b")
    assert dedupe_key("open_session", a) != dedupe_key("open_session", b)
    assert m["args"]["model"] is None


def test_an_old_session_without_the_model_in_its_key_is_resumed_only_by_its_model(monkeypatch, tmp_path):
    """A session stored as <...>_assisted before ADR 0040 is taken over under <...>_assisted_<model>
    when its detector record is the requested model; another model gets its own new session."""
    import pipeline.session_builder as sb
    from common.boxes import BoundingBox3D
    from detection.registry import get_registry
    from infra.sessions import FileSessionStore
    from verification.session import AnnotationSession

    use_registry(monkeypatch)
    store = FileSessionStore(tmp_path / "sessions")
    old = AnnotationSession.from_tracking("0000", [[BoundingBox3D(10, 0, -1, 4, 1.8, 1.5, 0, "Car", 0.9, 0)]])
    a = get_registry().get("fake_a")
    old.detector = {"detector_config_hash": a.config_hash, "checkpoint_hash": a.checkpoint_hash, "score_threshold": 0.6}
    old.accept(0, 0)
    store.create("u3_training_0000_assisted", old)
    made = []
    monkeypatch.setattr(sb, "open_sequence", lambda a: [None])
    monkeypatch.setattr(sb, "new_session", lambda *a, **k: made.append(a[0].model) or AnnotationSession("0000", 1))
    owner = {"owner": 3}
    _, key = sb.prepare(Namespace(**vars(args(mode="assisted", model="fake_b")), **owner), store)
    assert key == "u3_training_0000_assisted_fake_b" and made == ["fake_b"]                 # not its model
    _, key = sb.prepare(Namespace(**vars(args(mode="assisted", model="fake_a")), **owner), store)
    assert key == "u3_training_0000_assisted_fake_a" and made == ["fake_b"]                 # taken over
    s = store.load(key)
    assert s.model == "fake_a" and s.annotations(0)[0].status.value == "accepted"
    assert [e.action for e in store.events(key)][-1] == "session_resume"


def test_the_session_document_keeps_the_model():
    from verification.session import AnnotationSession

    s = AnnotationSession("0000", 2)
    assert "model" not in s.to_dict() and AnnotationSession.from_dict(s.to_dict()).model is None   # old documents
    s.model = "second"
    assert json.loads(json.dumps(s.metadata()))["model"] == "second"
    assert AnnotationSession.from_dict(s.to_dict()).model == "second"
