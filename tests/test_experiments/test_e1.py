"""E1 helpers: distance bins of the detection AP, the start record of a run, time statistics."""
import json

import numpy as np
import pytest

from common.boxes import BoundingBox3D
from experiments.lib import distance_bins as db
from experiments.lib import repo_eval as re_
from experiments.lib.results_io import load_results, log_start, start_run


def car(x, y=0.0, score=1.0):
    return BoundingBox3D(x=x, y=y, z=-1.0, dx=4.0, dy=1.8, dz=1.5, heading=0.0, label="Car", score=score)


def frame(gts, preds):
    gt = [re_.GTObject(b, "Car", np.array([0.0, 0.0, 10.0, 50.0]), 0.0, 0) for b in gts]
    return re_.EvalFrame("f", gt, [re_.Prediction(b) for b in preds], calib=None)


def test_distance_is_horizontal_from_the_lidar():
    assert db.distance(car(3.0, 4.0)) == pytest.approx(5.0)
    assert db.in_bin(20.0, 20, 40) and not db.in_bin(40.0, 20, 40) and db.in_bin(99.0, 40, None)
    assert [db.bin_label(0, 20), db.bin_label(40, None)] == ["0-20", "40+"]


def test_out_of_bin_gt_becomes_ignore_and_out_of_bin_predictions_are_dropped():
    fr = frame([car(10.0), car(30.0)], [car(10.2), car(30.1), car(55.0)])
    near = db.bin_frames([fr], 0, 20)[0]
    assert [o.label for o in near.gt] == ["Car", db.OUT_OF_BIN]
    assert [p.box.x for p in near.predictions] == [10.2]
    far = db.bin_frames([fr], 20, 40)[0]
    assert [o.label for o in far.gt] == [db.OUT_OF_BIN, "Car"]
    assert [p.box.x for p in far.predictions] == [30.1]
    other = re_.Prediction(BoundingBox3D(x=70.0, y=0.0, z=-1.0, dx=0.8, dy=0.6, dz=1.7, heading=0.0,
                                         label="Pedestrian", score=0.9))
    fr.predictions.append(other)
    assert other in db.bin_frames([fr], 0, 20)[0].predictions        # other classes untouched


def test_bins_count_only_their_own_objects(monkeypatch):
    # no camera-FOV filter here (calib is None in the synthetic frames)
    fr = frame([car(10.0), car(30.0)], [car(10.0, score=0.9), car(30.0, score=0.8)])
    res = db.evaluate_bins([fr], [0, 20, 40, None], variant={"fov_filter": False})
    assert res["0-20"]["num_gt"] == 1 and res["20-40"]["num_gt"] == 1 and res["40+"]["num_gt"] == 0
    assert res["0-20"]["AP40"] == pytest.approx(1.0) and res["20-40"]["AP40"] == pytest.approx(1.0)


def test_a_prediction_on_an_out_of_bin_gt_is_not_a_false_positive():
    # a prediction at 19.5 m in the 0-20 bin whose GT is at 20.5 m: the GT is ignored there, so the
    # prediction is neither TP nor FP; in 20-40 the GT is missed (the prediction is outside that bin)
    fr = frame([car(5.0), car(20.5)], [car(5.0, score=0.9), car(19.5, score=0.8)])
    res = db.evaluate_bins([fr], [0, 20, 40], variant={"fov_filter": False})
    assert res["0-20"]["precision"] == pytest.approx(1.0)
    assert res["20-40"]["recall"] == pytest.approx(0.0)


def test_log_start_writes_a_record_that_load_results_skips(tmp_path, monkeypatch):
    run = start_run("EX", {"a": 1}, tag="t")
    path = log_start(run, root=tmp_path)
    rec = json.loads(path.read_text(encoding="utf-8"))
    assert path.name.endswith(".start.json") and rec["run_id"] == run["run_id"]
    assert {"git", "nvidia_smi", "shared_resources", "config"} <= set(rec)
    assert load_results("EX", root=tmp_path) == []


def test_time_stats():
    from experiments.run_e1_tracking import time_stats

    s = time_stats([0.010, 0.020, 0.030, 0.040])
    assert s["n"] == 4 and s["median_ms"] == pytest.approx(25.0) and s["max_ms"] == pytest.approx(40.0)
    assert time_stats([]) == {"n": 0}


def test_only_classes_keeps_the_given_classes():
    from common.boxes import BoundingBox3D
    from experiments.lib.tracking_eval import only_classes

    boxes = [BoundingBox3D(0, 0, 0, 4, 2, 1.5, 0, "Car"), BoundingBox3D(1, 0, 0, 1, 1, 1.7, 0, "Pedestrian")]
    assert only_classes(boxes, None) == boxes
    assert [b.label for b in only_classes(boxes, ("Car",))] == ["Car"]
