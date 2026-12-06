"""Effort model v2 (ADR 0032): key-box cost of uncovered runs, the tool's initial fill, the baseline."""
import pytest

from common.boxes import BoundingBox3D
from experiments.lib import effort
from experiments.lib.effort_v2 import (
    effort_v2,
    manual_keys,
    pool_effort_v2,
    run_key_plan,
    run_keys,
    tool_initial_fill,
)
from verification.interpolation import MAX_GAP

CAR = (4.0, 1.8, 1.5)
TAU_CAR = 0.7


def car(x, tid=1, y=0.0):
    return BoundingBox3D(x, y, 0.0, *CAR, 0.0, "Car", track_id=tid)


def static(n, tid=1):
    return [[car(10.0, tid)] for _ in range(n)]


def test_static_object_costs_keys_every_max_gap_plus_one_frames():
    for length in (1, 2, 4, 5, 9, 100):
        expected = 1 if length == 1 else -(-(length - 1) // (MAX_GAP + 1)) + 1
        assert run_keys([car(10.0)] * length, TAU_CAR) == expected, length


def test_plan_spacing_is_at_most_max_gap():
    plan = run_key_plan([car(10.0)] * 9, TAU_CAR)
    assert plan == [0, 4, 8]


def test_linear_motion_is_interpolated_exactly():
    run = [car(10.0 + 1.5 * k) for k in range(9)]
    assert run_keys(run, TAU_CAR) == 3


def test_non_linear_motion_needs_more_keys():
    # a jump in the middle: linear interpolation over it misses the GT box
    run = [car(10.0 + (3.0 if k >= 4 else 0.0)) for k in range(9)]
    assert run_keys(run, TAU_CAR) > 3


def test_anchored_short_run_is_free_and_open_side_needs_a_key():
    run = [car(10.0)] * MAX_GAP
    assert run_keys(run, TAU_CAR, left=car(10.0), right=car(10.0)) == 0
    assert run_keys(run, TAU_CAR, left=car(10.0)) == 1
    assert run_keys(run, TAU_CAR, right=car(10.0)) == 1
    assert run_keys([car(10.0)] * (MAX_GAP + 1), TAU_CAR, left=car(10.0), right=car(10.0)) == 1


def test_bad_anchor_box_needs_keys():
    # an anchor far from the GT spoils interpolation next to it
    run = [car(10.0)] * 2
    assert run_keys(run, TAU_CAR, left=car(13.0), right=car(10.0)) >= 1


def test_initial_fill_interpolates_holes_up_to_max_gap():
    frames = [[car(0.0, 5)], [], [], [car(3.0, 5)], [], [], [], [], [car(9.0, 5)]]
    filled = tool_initial_fill(frames)
    assert [len(f) for f in filled] == [1, 1, 1, 1, 0, 0, 0, 0, 1]
    assert filled[1][0].x == pytest.approx(1.0) and filled[1][0].track_id == 5


def test_wholly_missed_static_track_costs_keys_not_one_operation():
    gt = static(40)
    c = effort_v2(gt, [[] for _ in gt])
    assert c["n_key_boxes"] == 11 and c["n_add_tracks"] == 1
    assert c["n_manual_keys"] == 11
    assert c["effort_ratio"] == pytest.approx(1.0)
    v1 = effort.effort_v1(gt, [[] for _ in gt])
    assert v1["effort_cost"] == 1          # the v1 artefact the ADR fixes


def test_perfect_prediction_costs_nothing():
    gt = static(10)
    pred = [[car(10.0, 7)] for _ in range(10)]
    c = effort_v2(gt, pred)
    assert c["effort_cost"] == 0 and c["n_key_boxes"] == 0


def test_gap_in_found_track_is_anchored():
    gt = static(12)
    pred = [[car(10.0, 7)] if k not in range(4, 9) else [] for k in range(12)]   # 5-frame gap
    c = effort_v2(gt, pred)
    assert c["n_key_boxes"] == 1 and c["n_missing_boxes"] == 5
    assert effort.effort_v1(gt, pred)["n_missing_boxes"] == 5


def test_copyable_keys_of_static_object():
    gt = static(9)
    c = effort_v2(gt, [[] for _ in gt])
    assert c["n_keys_copyable"] == 2      # keys at 0, 4, 8; frame 0 has no previous frame


def test_manual_baseline_and_pooling():
    gt = static(5)
    assert manual_keys(gt) == 2
    c = effort_v2(gt, [[] for _ in gt])
    p = pool_effort_v2([c, c])
    assert p["n_key_boxes"] == 2 * c["n_key_boxes"] and p["effort_ratio"] == pytest.approx(c["effort_ratio"])


def test_unknown_weight_is_rejected():
    with pytest.raises(ValueError):
        effort_v2(static(2), [[], []], weights={"n_add_tracks": 1.0})


def test_v1_name_kept():
    assert effort.effort_counts is effort.effort_v1
