"""Effort model v2.1 (ADR 0034): reject_track + redraw as the track-level alternative."""
import pytest

from common.boxes import BoundingBox3D
from experiments.lib.effort_v2 import effort_v2
from experiments.lib.effort_v21 import MAX_EXACT, effort_v21, pool_effort_v21
from experiments.run_e3_joint_grid import select, shifted_thresholds

CAR = (4.0, 1.8, 1.5)


def car(x, tid=1, y=0.0):
    return BoundingBox3D(x, y, 0.0, *CAR, 0.0, "Car", track_id=tid)


def shift_for_iou(iou, length=CAR[0]):
    return length * (1 - iou) / (1 + iou)


def test_good_track_is_kept_and_equals_v2():
    gt = [[car(10.0)] for _ in range(12)]
    pred = [[car(10.0, 7)] if k not in range(4, 9) else [] for k in range(12)]
    a, b = effort_v2(gt, pred), effort_v21(gt, pred)
    assert b["n_reject_tracks"] == 0 and b["effort_cost"] == a["effort_cost"] == b["v2_cost"]


def test_track_that_needs_a_fix_in_every_frame_is_rejected_and_redrawn():
    gt = [[car(10.0)] for _ in range(20)]
    pred = [[car(10.0 + shift_for_iou(0.6), 7)] for _ in range(20)]     # matched (>= 0.5), below tau_fix 0.7
    a, b = effort_v2(gt, pred), effort_v21(gt, pred)
    assert a["n_fix_boxes"] == 20 and a["effort_cost"] == 20
    assert b["n_reject_tracks"] == 1 and b["n_fix_boxes"] == 0
    assert b["n_key_boxes"] == 6                    # static object, 20 frames: keys at 0, 4, 8, 12, 16, 19
    assert b["effort_cost"] == 7 and b["v2_cost"] == 20


def test_only_the_bad_one_of_two_tracks_is_rejected():
    gt = [[car(10.0)] for _ in range(24)]
    pred = [[car(10.0, 7)] if k < 12 else [car(10.0 + shift_for_iou(0.6), 8)] for k in range(24)]
    b = effort_v21(gt, pred)
    assert b["n_reject_tracks"] == 1 and b["n_fix_boxes"] == 0 and b["n_id_switches"] == 0
    assert b["n_key_boxes"] == 3                    # anchored at frame 11: keys at 15, 19, 23


def test_v2_cost_matches_v2_on_mixed_input():
    gt = [[car(10.0 + 0.3 * k), car(30.0, 2)] for k in range(30)]
    pred = [[car(10.0 + 0.3 * k + (0.9 if k % 7 == 0 else 0.0), 5)] + ([car(30.4, 9)] if 5 < k < 22 else [])
            for k in range(30)]
    assert effort_v21(gt, pred)["v2_cost"] == effort_v2(gt, pred)["effort_cost"]
    assert effort_v21(gt, pred)["effort_cost"] <= effort_v2(gt, pred)["effort_cost"]


def test_pool_and_weights():
    gt = [[car(10.0)] for _ in range(5)]
    c = effort_v21(gt, [[] for _ in gt])
    assert pool_effort_v21([c, c])["n_key_boxes"] == 2 * c["n_key_boxes"]
    with pytest.raises(ValueError):
        effort_v21(gt, [[] for _ in gt], weights={"n_add_tracks": 1.0})
    assert MAX_EXACT >= 1


def test_selection_rule_within_tolerance_takes_highest_mota():
    rows = [{"score_threshold": 0.5, "min_hits": 3, "max_age": 3, "MOTA": 0.51, "r": 0.800},
            {"score_threshold": 0.6, "min_hits": 3, "max_age": 3, "MOTA": 0.50, "r": 0.790},
            {"score_threshold": 0.7, "min_hits": 3, "max_age": 3, "MOTA": 0.46, "r": 0.780},
            {"score_threshold": 0.8, "min_hits": 3, "max_age": 3, "MOTA": 0.36, "r": 0.781}]
    assert select(rows, "r", 0.02)["score_threshold"] == 0.6          # 0.790 <= 1.02 * 0.780; 0.800 is not
    assert select(rows, "r", 0.0)["score_threshold"] == 0.7
    assert select(rows, "r", 0.03)["score_threshold"] == 0.5


def test_shifted_thresholds():
    th = shifted_thresholds(-0.1)
    assert th["Car"] == {"tau_match": 0.5, "tau_fix": 0.6} and th["Pedestrian"]["tau_fix"] == 0.4


def test_oracle_marks_best_point():
    from experiments.run_e4_threshold_sweep import oracle

    pts = [{"threshold": 0.3, "MOTA": 0.4, "e": 0.9}, {"threshold": 0.5, "MOTA": 0.5, "e": 0.8},
           {"threshold": 0.7, "MOTA": 0.5, "e": 0.8}]
    assert oracle(pts, "MOTA") == {"threshold": 0.5, "MOTA": 0.5, "oracle": True}
    assert oracle(pts, "e", min) == {"threshold": 0.5, "e": 0.8, "oracle": True}


def test_e4_sweep_config_is_clean_only():
    from experiments.lib.config import load_config
    from experiments.lib.paths import PROJECT_ROOT
    from experiments.lib.splits import check_model_sequences

    cfg = load_config(PROJECT_ROOT / "experiments" / "configs" / "E4_threshold_sweep.yaml")
    for m in cfg["run_models"]:
        check_model_sequences(m, cfg["sequences"], cfg["full_train_models"], cfg["clean_sequences"])
