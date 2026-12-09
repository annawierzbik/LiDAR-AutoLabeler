"""E2 grid expansion and the E3 sensitivity grid."""
from experiments.run_e2_tracker_ablation import TRACKER_KEYS, combinations
from experiments.run_e3_threshold_effort import sensitivity_grid
from tracking.tracker import Tracker


def test_one_factor_at_a_time_without_repeating_the_default():
    default = {k: getattr(Tracker(), k) for k in TRACKER_KEYS}
    grid = {"min_hits": [1, 2, 3, 5], "association": ["iou_3d", "bev_iou"], "size_ema": [True, False],
            "max_center_distance": []}
    combos = combinations(grid, default)
    names = [n for n, _ in combos]
    assert names == ["default", "min_hits=1", "min_hits=2", "min_hits=5", "association=bev_iou", "size_ema=False"]
    assert all(len(change) <= 1 for _, change in combos)
    assert dict(combos)["min_hits=5"] == {"min_hits": 5}


def test_every_e2_combination_builds_a_tracker():
    from experiments.lib.config import load_config
    from experiments.lib.paths import PROJECT_ROOT

    cfg = load_config(PROJECT_ROOT / "experiments" / "configs" / "E2_tracker_ablation.yaml")
    default = {k: getattr(Tracker(**cfg["base_tracker"]), k) for k in TRACKER_KEYS}   # max_age pinned to 3 (ADR 0037)
    assert default["max_age"] == 3
    combos = combinations(cfg["grid"], default)
    assert len(combos) == 1 + 3 + 3 + 2 + 2 + 1 + 1
    for _, change in combos:
        Tracker(**change)


def test_sensitivity_grid_skips_invalid_pairs():
    grid = sensitivity_grid([0.25, 0.5], [-0.1, 0.0, 0.1])
    assert len(grid) == 6
    valid = {name: th for name, th, _ in grid if th is not None}
    skipped = {name: reason for name, th, reason in grid if th is None}
    # tau_match 0.5: Pedestrian tau_fix 0.5 - 0.1 = 0.4 <= 0.5 and 0.5 + 0 = 0.5 <= 0.5 are invalid
    assert "tau_match=0.5,tau_fix_shift=-0.1" in skipped and "tau_match=0.5,tau_fix_shift=+0" in skipped
    assert valid["tau_match=0.25,tau_fix_shift=+0"]["Car"] == {"tau_match": 0.25, "tau_fix": 0.7}
    assert valid["tau_match=0.5,tau_fix_shift=+0.1"]["Pedestrian"] == {"tau_match": 0.5, "tau_fix": 0.6}
