"""Detection cache of the experiments (experiments/lib/tracking_eval.py): reused only with the same
checkpoint, detector config, score threshold and FOV crop; never without metadata."""
import json

import pytest

from common.boxes import BoundingBox3D
from experiments.lib import tracking_eval as te


def box(score=0.9) -> BoundingBox3D:
    return BoundingBox3D(x=1.0, y=2.0, z=-1.0, dx=4.0, dy=1.8, dz=1.5, heading=0.1, label="Car", score=score)


@pytest.fixture
def model(tmp_path):
    cfg = tmp_path / "tools" / "cfgs" / "m" / "pp.yaml"
    cfg.parent.mkdir(parents=True)
    cfg.write_text("MODEL: {NAME: PointPillar}\n", encoding="utf-8")
    ckpt = tmp_path / "pp.pth"
    ckpt.write_bytes(b"weights-1" * 100)
    return cfg, ckpt


def meta(model, **kw):
    cfg, ckpt = model
    return te.cache_meta(cfg, ckpt, kw.get("fov", "camera"), kw.get("score_threshold", te.RAW_THRESHOLD))


def test_same_settings_reuse_the_file(tmp_path, model):
    path = tmp_path / "cache" / "0001.json"
    m = meta(model)
    te.save_detections(path, m, [[box()], []])
    dets, used, _ = te.load_cached_detections(path, m, 2)
    assert used == path and dets[0][0].score == pytest.approx(0.9) and dets[1] == []


@pytest.mark.parametrize("change", ["checkpoint", "threshold", "fov", "config"])
def test_changed_settings_are_not_reused(tmp_path, model, change):
    path = tmp_path / "cache" / "0001.json"
    te.save_detections(path, meta(model), [[box()]])
    cfg, ckpt = model
    if change == "checkpoint":
        ckpt.write_bytes(b"weights-2" * 100)            # same size, other weights
        current = meta(model)
    elif change == "threshold":
        current = meta(model, score_threshold=0.3)
    elif change == "fov":
        current = meta(model, fov="none")
    else:
        cfg.write_text("MODEL: {NAME: PointPillar, X: 1}\n", encoding="utf-8")
        current = meta(model)
    dets, used, reasons = te.load_cached_detections(path, current, 1)
    assert dets is None and used is None
    key = {"checkpoint": "checkpoint_hash", "threshold": "score_threshold", "fov": "fov",
           "config": "detector_config_hash"}[change]
    assert any(key in r for r in reasons)
    # recomputed results go next to the old file, which is kept
    out = te.save_detections(path, current, [[box(0.5)]])
    assert out != path and path.is_file()
    assert te.load_cached_detections(path, current, 1)[1] == out


def test_files_without_metadata_are_not_reused(tmp_path, model):
    path = tmp_path / "cache" / "0001.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"start": 0, "stop": 1, "frames": [[]]}))      # format before the check
    for fov in ("none", "camera"):
        dets, _, reasons = te.load_cached_detections(path, meta(model, fov=fov), 1)
        assert dets is None and "no settings metadata" in reasons[0]


def test_other_frame_range_is_not_reused(tmp_path, model):
    path = tmp_path / "cache" / "0001.json"
    te.save_detections(path, meta(model), [[box()]])
    assert te.load_cached_detections(path, meta(model), 2)[0] is None


def test_missing_checkpoint_is_an_error(tmp_path, model):
    m = meta(model)
    model[1].unlink()
    with pytest.raises(FileNotFoundError):
        te.load_cached_detections(tmp_path / "0001.json", meta(model), 1)
    assert m["checkpoint_hash"] is not None


def test_detector_is_built_only_when_detections_are_missing(tmp_path, model, monkeypatch):
    class FakeLoader(list):
        def __init__(self, *a):
            super().__init__([object(), object()])

    class FakeDetector:
        def predict(self, frame):
            return [box()]

    built = []
    monkeypatch.setattr(te, "SequenceLoader", FakeLoader)
    path, m = tmp_path / "0001.json", meta(model)
    dets, seconds = te.detect_sequence(lambda: built.append(1) or FakeDetector(), "0001", path, m)
    assert len(dets) == 2 and seconds is not None and built == [1]
    dets, seconds = te.detect_sequence(lambda: built.append(1) or FakeDetector(), "0001", path, m)
    assert seconds is None and built == [1]
