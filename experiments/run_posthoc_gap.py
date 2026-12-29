"""Post-hoc, descriptive: effort v2.1 of the test run's configurations a and c with a longer maximum
interpolation gap. NOT pre-registered, NOT used for any choice; the decision stays that of the test run.

    python -m experiments.run_posthoc_gap --config experiments/configs/frozen_test_config.yaml \\
           --final-run 20261206-145141_final_test_d6bcdd

The tool interpolates a hole of at most MAX_GAP (3) frames between two boxes of a track. Here the same
gap g in {3, 10, 20} is used everywhere effort v2.1 depends on it, equally for both sides of the ratio:
the tool's initial filling of the tracker output (tool_initial_fill) and the key boxes of the manual
and the assisted annotation (effort_v21). CPU only, from the cached detections the test run used;
g = 3 must reproduce the pooled effort v2.1 of the test run exactly (checked). Writes a separate file
(tag `posthoc_gap`).
"""
from __future__ import annotations

import json

from evaluation.ground_truth import filter_to_camera_fov
from experiments.lib.config import base_parser, load_config
from experiments.lib.effort import DEFAULT_THRESHOLDS
from experiments.lib.effort_v2 import tool_initial_fill
from experiments.lib.effort_v21 import effort_v21, pool_effort_v21
from experiments.lib.paths import RESULTS_ROOT
from experiments.lib.results_io import finish_run, log_start, start_run
from experiments.lib.splits import check_split_access
from experiments.lib.variants import gt_frames, load_cached, tracks_per_frame
from verification.interpolation import MAX_GAP

GAPS = (MAX_GAP, 10, 20)
RUNS = ("a_chosen", "c_default")
NOTE = ("post hoc, descriptive: not pre-registered, not used for any choice; maximum interpolation gap "
        "changed equally for the manual and the assisted annotation")


def effort_with_gap(seq: str, dets: list, threshold: float, tracker_kwargs: dict, gap: int, eff: dict) -> dict:
    """variants.effort_for (model v2.1) with the tool's maximum gap `gap` instead of MAX_GAP."""
    gts, calib = gt_frames(seq, len(dets))
    tracks = tracks_per_frame(dets, threshold, tracker_kwargs)
    filled = tool_initial_fill(tracks, gap)
    n_fill = sum(len(f) for f in filled) - sum(len(t) for t in tracks)
    preds = [filter_to_camera_fov(t, calib) for t in filled]
    return effort_v21(gts, preds, eff.get("thresholds") or DEFAULT_THRESHOLDS, eff.get("weights_v21"),
                      max_gap=gap, n_initial_fill_boxes=n_fill)


def main() -> None:
    parser = base_parser(__doc__)
    parser.add_argument("--final-run", required=True, help="run id of the test run (results/<experiment_id>/)")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    access = check_split_access("test", final=True, frozen_from=cfg["frozen_from"])
    exp = cfg["experiment_id"]
    final = json.loads((RESULTS_ROOT / exp / f"{args.final_run}.json").read_text(encoding="utf-8"))
    fm = final["metrics"]
    test = fm["test_sequences"]
    eff = cfg.get("effort", {})
    run = start_run(exp, {**cfg, "final_run": args.final_run, "gaps": list(GAPS)}, seed=cfg["seed"], tag="posthoc_gap",
                    dataset="kitti_tracking", split="test", model="clean_666", detector_fov=cfg["detector_fov"])
    log_start(run)

    out = {}
    for name in RUNS:
        r = fm["runs"][name]["configuration"]
        detections, _ = load_cached({**cfg, "model": r["model"]}, test)
        out[name] = {"configuration": r}
        for gap in GAPS:
            per_seq = {s: effort_with_gap(s, detections[s], r["score_threshold"], r["tracker"], gap, eff) for s in test}
            pooled = pool_effort_v21(list(per_seq.values()))
            out[name][str(gap)] = {"pooled": pooled,
                                   "per_sequence": {s: {k: v[k] for k in ("effort_ratio", "effort_cost", "n_manual_keys")}
                                                    for s, v in per_seq.items()}}
            print(f"  {name:10s} gap {gap:2d}: v2.1 {pooled['effort_ratio']:.4f}  cost {pooled['effort_cost']:.0f}  "
                  f"manual keys {pooled['n_manual_keys']}  initial fill boxes {pooled['n_initial_fill_boxes']}")
        recorded = fm["runs"][name]["test"]["pooled_effort_v21"]["effort_ratio"]
        got = out[name][str(MAX_GAP)]["pooled"]["effort_ratio"]
        if abs(got - recorded) > 1e-12:
            raise SystemExit(f"{name}: gap {MAX_GAP} gives v2.1 {got} but the test run recorded {recorded}")
        out[name]["reproduces_test_run_at_gap_3"] = True

    path = finish_run(run, metrics={"split_access": {**access, "purpose": "post-hoc descriptive variant of the test run",
                                                     "tuned": False},
                                    "label": NOTE, "final_run": args.final_run, "gaps": list(GAPS), "runs": out},
                      notes=NOTE)
    print(f"result: {path}")


if __name__ == "__main__":
    main()
