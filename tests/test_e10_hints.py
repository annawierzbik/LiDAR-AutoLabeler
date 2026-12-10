"""E10 hint helpers (experiments/lib/hints.py) and the missed-object reading of CLEAR MOT, synthetic data."""
import math

import numpy as np

from common.boxes import BoundingBox3D
from experiments.lib import hints as H
from experiments.run_e10_hints import (
    config_order,
    grid_configs,
    select,
    system_and_missed,
)


def box(x, y, label="Car", tid=None, dx=4.0, dy=1.8, dz=1.5, heading=0.0, z=-0.9):
    return BoundingBox3D(x=x, y=y, z=z, dx=dx, dy=dy, dz=dz, heading=heading, label=label, track_id=tid)


def hint(x, y, label="Car", source="A"):
    return H.Hint(x=x, y=y, z=0.0, label=label, source=source)


def test_points_in_box_rotated():
    b = box(0, 0, heading=math.pi / 2)                 # long side along y
    pts = np.array([[0, 1.9, -0.9], [1.9, 0, -0.9], [0, 0, 0.0]])
    assert H.points_in_box(pts, b).tolist() == [True, False, False]
    assert H.points_in_box_bev(pts, b).tolist() == [True, False, True]


def test_min_area_rect_recovers_rotated_rectangle():
    rng = np.random.default_rng(0)
    local = np.c_[rng.uniform(-2, 2, 500), rng.uniform(-0.8, 0.8, 500)]
    a = 0.6
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    xy = local @ rot.T + [10, 5]
    cx, cy, length, width, heading = H.min_area_rect(xy)
    assert abs(cx - 10) < 0.1 and abs(cy - 5) < 0.1
    assert abs(length - 4) < 0.1 and abs(width - 1.6) < 0.1
    assert abs(math.sin(heading - a)) < 0.05


def test_class_from_size():
    r = H.SizeRules()
    assert H.class_from_size(0.6, 0.5, 1.7, r) == "Pedestrian"
    assert H.class_from_size(1.8, 0.6, 1.7, r) == "Cyclist"
    assert H.class_from_size(4.2, 1.8, 1.5, r) == "Car"
    assert H.class_from_size(4.2, 1.8, 3.0, r) is None          # too high
    assert H.class_from_size(0.6, 0.5, 0.7, r) is None          # low small object
    assert H.class_from_size(9.0, 2.0, 1.5, r) is None          # too long


def test_fit_ground_flat_plane():
    rng = np.random.default_rng(1)
    g = np.c_[rng.uniform(0, 30, 2000), rng.uniform(-10, 10, 2000), np.full(2000, -1.7)]
    plane, ok = H.fit_ground(g, H.GroundParams())
    assert ok
    assert abs(H.height_above(np.array([[5.0, 0.0, -1.7]]), plane)[0]) < 0.02


def test_dbscan_range_two_blobs_and_noise():
    rng = np.random.default_rng(2)
    a = rng.normal([10, 0, -1], 0.1, (50, 3))
    b = rng.normal([10, 5, -1], 0.1, (50, 3))
    noise = np.array([[30.0, 20.0, -1.0]])
    labels = H.dbscan_range(np.vstack([a, b, noise]), H.ClusterParams(0.3, 0.01, 5))
    assert len(set(labels[:50])) == 1 and len(set(labels[50:100])) == 1
    assert labels[0] != labels[50] and labels[-1] == -1


def test_dbscan_radius_grows_with_distance():
    pts = np.array([[60.0, 0, 0], [60.0, 0.9, 0], [60.0, 1.8, 0]])
    assert (H.dbscan_range(pts, H.ClusterParams(0.3, 0.01, 2)) == -1).all()      # eps 0.6 at 60 m
    assert len(set(H.dbscan_range(pts, H.ClusterParams(0.3, 0.02, 2)))) == 1     # eps 1.2 at 60 m


def test_match_hints_tolerance_one_to_one():
    missed = [box(10, 0, "Car"), box(20, 0, "Pedestrian")]
    hints = [hint(11.5, 0), hint(10.2, 0), hint(21.2, 0, "Pedestrian")]
    m = H.match_hints(hints, missed)
    assert m == {1: 0}                       # nearest takes the car; 1.2 m > pedestrian tolerance 1.0
    assert H.match_hints([hint(21.2, 0)], [box(20, 0, "Car")]) == {0: 0}   # class of the missed object decides


def test_dedup_union():
    a = [hint(10, 0, "Pedestrian")]
    b = [hint(11.5, 0, "Car", "B"), hint(14, 0, "Car", "B")]
    out = H.dedup_union(a, b)
    assert [h.x for h in out] == [10, 14]    # 1.5 m <= max(1.0, 2.0)


def test_temporal_consistency():
    c = lambda x: H.Cluster(box=box(x, 0), label="Car", n_points=10, members=np.zeros(0, int))
    frames = [[c(10)], [c(11), c(30)], []]
    assert H.temporally_consistent(frames, 2.0) == [[True], [True, False], []]


def test_missed_objects_equal_clear_mot_false_negatives():
    gts = [[box(10, 0, tid=1), box(20, 0, tid=2)], [box(10.5, 0, tid=1), box(20, 0, tid=2)]]
    tracks = [[box(10, 0, tid=7)], [box(30, 0, tid=7)]]
    per_frame, summary = system_and_missed(gts, [[], []], tracks, 0.3)
    assert [len(m) for m, _ in per_frame] == [1, 2]
    assert sum(len(m) for m, _ in per_frame) == summary["false_negatives"]
    assert [g.track_id for g in per_frame[0][1]] == [1]


def test_grid_and_selection_rule():
    grid = {"A": {"s_min": [0.1, 0.5]},
            "B": {"eps_min": [0.3], "eps_per_m": [0.01], "min_samples": [5, 10], "temporal": [False, True]}}
    cs = grid_configs(grid)
    assert len(cs["A"]) == 2 and len(cs["B"]) == 4 and len(cs["AB"]) == 8
    rows = [{"configuration": cs["A"][0], "coverage": 0.5, "false_per_frame_mean": 1.5},
            {"configuration": cs["A"][1], "coverage": 0.3, "false_per_frame_mean": 0.4},
            {"configuration": {"source": "A", "s_min": 0.4}, "coverage": 0.3, "false_per_frame_mean": 0.4}]
    assert select(rows, 1.0)["configuration"]["s_min"] == 0.5      # tie -> more conservative (higher s_min)
    assert select(rows, 2.0)["configuration"]["s_min"] == 0.1
    assert select(rows, 0.1) is None
    assert config_order({"source": "A", "s_min": 0.5}) < config_order({"source": "A", "s_min": 0.4})
