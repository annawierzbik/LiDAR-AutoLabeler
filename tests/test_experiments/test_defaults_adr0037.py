"""ADR 0037: application defaults (score threshold 0.6, max_age 5) and the experiment configs that
pin the old tracker default (max_age 3) so that their results do not change."""
from __future__ import annotations

import inspect

import pytest

from detection.paths import DEFAULT_SCORE_THRESHOLD
from experiments.lib.config import load_config
from experiments.lib.paths import CONFIGS_DIR
from tracking.tracker import DIM_ALPHA, Tracker

OLD = {"max_age": 3, "min_hits": 3, "iou_threshold": 0.1}


def test_application_defaults():
    from detection.registry import load_registry
    from pipeline.session_builder import make_args, threshold_of

    assert DEFAULT_SCORE_THRESHOLD == 0.6
    reg = load_registry()                                   # ADR 0040: per model, 0.6 for all
    assert {e.score_threshold for e in reg} == {DEFAULT_SCORE_THRESHOLD}
    assert make_args().threshold is None and threshold_of(make_args()) == DEFAULT_SCORE_THRESHOLD
    t = Tracker()
    assert (t.max_age, t.min_hits, t.iou_threshold, DIM_ALPHA) == (5, 3, 0.1, 0.3)


def test_detector_default_threshold():
    pytest.importorskip("pcdet")
    from detection.detector import Detector

    assert inspect.signature(Detector.__init__).parameters["score_threshold"].default == DEFAULT_SCORE_THRESHOLD


def _tracker_of(cfg: dict, keys: tuple[str, ...]) -> dict:
    node = cfg
    for k in keys:
        node = node[k]
    return node


# every experiment config whose tracker came from the Tracker() defaults (before ADR 0037)
PINNED = {
    "E0_leakage_tracking.yaml": ("tracking", "tracker"),
    "E1_matching_check.yaml": ("tracking", "tracker"),
    "E1_tracking.yaml": ("tracking", "tracker"),
    "E2_tracker_ablation.yaml": ("base_tracker",),
    "E3_joint_grid.yaml": ("tau_fix_curve", "tracker"),
    "E3_threshold_effort.yaml": ("tracker",),
    "E4_nondeterminism.yaml": ("tracking", "tracker"),
    "E4_threshold_sweep.yaml": ("tracking", "tracker"),
    "E4_tracking.yaml": ("tracking", "tracker"),
    "E5_timing.yaml": ("tracker",),
}


@pytest.mark.parametrize("name", sorted(PINNED))
def test_experiment_configs_keep_the_old_tracker(name):
    cfg = load_config(CONFIGS_DIR / name)
    t = Tracker(**_tracker_of(cfg, PINNED[name]))
    assert {k: getattr(t, k) for k in OLD} == OLD


def test_no_other_config_uses_an_empty_tracker():
    """A new config with `tracker: {}` would silently follow the application default."""
    for p in sorted(CONFIGS_DIR.glob("*.yaml")):
        text = p.read_text(encoding="utf-8")
        assert "tracker: {}" not in text, p.name
