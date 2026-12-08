"""E7 scoring on keyframes: view filter, class subsets and distance bins (synthetic boxes)."""
from __future__ import annotations

from common.boxes import BoundingBox3D
from experiments.run_e7_nuscenes_tracking import score_scene, subsets


def car(x, y, tid):
    return BoundingBox3D(x, y, -0.8, 4.0, 1.8, 1.6, 0.0, "Car", 1.0, tid)


def ped(x, y, tid):
    return BoundingBox3D(x, y, -0.8, 0.6, 0.6, 1.7, 0.0, "Pedestrian", 1.0, tid)


def frames(n, make):
    return [make(k) for k in range(n)]


def test_subsets():
    s = subsets([0, 20, 40, None])
    assert list(s) == ["all", "Car", "Car 0-20", "Car 20-40", "Car 40+"]
    assert s["Car 40+"] == (("Car",), (40, None))


def test_perfect_tracks():
    gts = frames(4, lambda k: [car(10.0, 0.0, 1), ped(15.0, 1.0, 2)])
    trk = frames(4, lambda k: [car(10.0, 0.0, 7), ped(15.0, 1.0, 8)])
    r = score_scene(gts, [[]] * 4, trk, None, None, 0.3, {}, "front")
    assert r["tracking"]["MOTA"] == 1.0 and r["tracking"]["gt_objects"] == 8
    assert r["effort_v21"]["effort_cost"] == 0


def test_view_drops_tracks_outside_wedge():
    gts = frames(3, lambda k: [car(10.0, 0.0, 1)])
    trk = frames(3, lambda k: [car(10.0, 0.0, 7), car(-10.0, 0.0, 9)])   # second one behind the car
    front = score_scene(gts, [[]] * 3, trk, None, None, 0.3, {}, "front")
    full = score_scene(gts, [[]] * 3, trk, None, None, 0.3, {}, "full360")
    assert front["tracking"]["false_positives"] == 0
    assert full["tracking"]["false_positives"] == 3


def test_class_and_distance_subsets():
    gts = frames(3, lambda k: [car(10.0, 0.0, 1), car(30.0, 0.0, 2), ped(15.0, 1.0, 3)])
    trk = frames(3, lambda k: [car(10.0, 0.0, 7), car(30.0, 0.0, 8)])   # pedestrian missed
    cars = score_scene(gts, [[]] * 3, trk, ("Car",), None, 0.3, {}, "front")
    assert cars["tracking"]["gt_objects"] == 6 and cars["tracking"]["MOTA"] == 1.0
    near = score_scene(gts, [[]] * 3, trk, ("Car",), (0, 20), 0.3, {}, "front")
    assert near["tracking"]["gt_objects"] == 3 and near["tracking"]["false_positives"] == 0
    assert near["effort_v21"]["n_gt_tracks"] == 1 and near["effort_v21"]["n_pred_tracks"] == 1
    far = score_scene(gts, [[]] * 3, trk, ("Car",), (40, None), 0.3, {}, "front")
    assert far["tracking"]["gt_objects"] == 0 and far["tracking"]["false_positives"] == 0
