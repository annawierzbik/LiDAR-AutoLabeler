"""Post-hoc analyses of the single test run. NOT pre-registered, NOT used for any choice.

    python -m experiments.run_posthoc_test --config experiments/configs/frozen_test_config.yaml \\
           --final-run 20261206-145141_final_test_d6bcdd

The final numbers stay those of the test run; this script only looks at them more closely and
writes a separate file (tag `posthoc_analysis`):
* per-sequence comparison of run a (chosen) and run c (default): effort v2.1, MOTA, IDS, with an
  exact two-sided sign test (ties dropped);
* runs a, b, c pooled without sequence 0019, and the unweighted mean over sequences;
* false positives / false negatives of a and c per class (CLEAR MOT on one class at a time, the
  tracker still sees every detection; the per-class counts sum to the all-class counts).
Reads the result file of the test run and, for the per-class breakdown, the cached detections the
test run used. Same split-access check as the test run (--final semantics, frozen_from of the plan).
"""
from __future__ import annotations

import json
import math
import statistics

from evaluation.tracking_metrics import pool_tracking_summaries
from experiments.lib.config import base_parser, load_config
from experiments.lib.effort import pool_effort
from experiments.lib.effort_v2 import pool_effort_v2
from experiments.lib.effort_v21 import pool_effort_v21
from experiments.lib.paths import RESULTS_ROOT
from experiments.lib.results_io import finish_run, log_start, start_run
from experiments.lib.splits import check_split_access
from experiments.lib.tracking_eval import evaluate_sequences
from experiments.lib.variants import load_cached

CLASSES = ("Car", "Pedestrian", "Cyclist")
NOTE = "post hoc: not pre-registered, not used for any choice; the final numbers are those of the test run"


def sign_test(diffs: list[float]) -> dict:
    """Exact two-sided sign test of the differences (zeros dropped)."""
    pos, neg = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
    n = pos + neg
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(pos, neg) + 1)) / 2 ** n)
    return {"n_positive": pos, "n_negative": neg, "n_ties": len(diffs) - n, "p_two_sided": p}


def pooled(per_seq: dict, seqs: list[str]) -> dict:
    t = pool_tracking_summaries([per_seq[s]["tracking"] for s in seqs])
    return {"sequences": seqs, "MOTA": t["MOTA"], "IDS": t["id_switches"], "FRAG": t["fragmentations"],
            "FP": t["false_positives"], "FN": t["false_negatives"],
            "effort_v1": pool_effort([per_seq[s]["effort"] for s in seqs])["effort_ratio"],
            "effort_v2": pool_effort_v2([per_seq[s]["effort_v2"] for s in seqs])["effort_ratio"],
            "effort_v21": pool_effort_v21([per_seq[s]["effort_v21"] for s in seqs])["effort_ratio"]}


def seq_mean(per_seq: dict, seqs: list[str]) -> dict:
    m = lambda f: statistics.fmean(f(per_seq[s]) for s in seqs)
    return {"MOTA": m(lambda v: v["tracking"]["MOTA"]), "IDS": m(lambda v: v["tracking"]["id_switches"]),
            "effort_v1": m(lambda v: v["effort"]["effort_ratio"]), "effort_v2": m(lambda v: v["effort_v2"]["effort_ratio"]),
            "effort_v21": m(lambda v: v["effort_v21"]["effort_ratio"])}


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
    run = start_run(exp, {**cfg, "final_run": args.final_run}, seed=cfg["seed"], tag="posthoc_analysis",
                    dataset="kitti_tracking", split="test", model="clean_666+clean_1", detector_fov=cfg["detector_fov"])
    log_start(run)
    R = fm["runs"]
    a, c = R["a_chosen"]["test"]["per_sequence"], R["c_default"]["test"]["per_sequence"]

    rows = [{"sequence": s, "gt_objects": a[s]["tracking"]["gt_objects"],
             **{f"{k}_{n}": v for n, ps in (("a", a), ("c", c)) for k, v in (
                 ("effort_v21", ps[s]["effort_v21"]["effort_ratio"]), ("MOTA", ps[s]["tracking"]["MOTA"]),
                 ("IDS", ps[s]["tracking"]["id_switches"]))}} for s in test]
    # sign convention: positive = a better than c
    tests = {"effort_v21": sign_test([r["effort_v21_c"] - r["effort_v21_a"] for r in rows]),
             "MOTA": sign_test([r["MOTA_a"] - r["MOTA_c"] for r in rows]),
             "IDS": sign_test([r["IDS_c"] - r["IDS_a"] for r in rows])}
    for k, v in tests.items():
        print(f"  sign test a vs c, {k:10s}: a better in {v['n_positive']}, c better in {v['n_negative']}, "
              f"ties {v['n_ties']}, p = {v['p_two_sided']:.3f}")

    without = [s for s in test if s != "0019"]
    agg = {}
    for name in R:
        ps = R[name]["test"]["per_sequence"]
        agg[name] = {"pooled_all": pooled(ps, test), "pooled_without_0019": pooled(ps, without),
                     "mean_over_sequences_all": seq_mean(ps, test), "mean_over_sequences_without_0019": seq_mean(ps, without)}
        x = agg[name]
        print(f"  {name:15s} pooled MOTA {x['pooled_all']['MOTA'] * 100:6.2f} v2.1 {x['pooled_all']['effort_v21']:.4f} | "
              f"without 0019 MOTA {x['pooled_without_0019']['MOTA'] * 100:6.2f} v2.1 {x['pooled_without_0019']['effort_v21']:.4f} | "
              f"mean over seq MOTA {x['mean_over_sequences_all']['MOTA'] * 100:6.2f} v2.1 {x['mean_over_sequences_all']['effort_v21']:.4f}")

    detections, _ = load_cached({**cfg, "model": "clean_666"}, test)
    per_class = {}
    for name in ("a_chosen", "c_default"):
        r = R[name]["configuration"]
        per_class[name] = {}
        for cl in CLASSES:
            p = evaluate_sequences(test, detections, r["score_threshold"], r["tracker"], cfg["match_iou"],
                                   classes=(cl,))["pooled_tracking"]
            per_class[name][cl] = {"FP": p["false_positives"], "FN": p["false_negatives"], "IDS": p["id_switches"],
                                   "matches": p["num_matches"], "gt_objects": p["gt_objects"], "MOTA": p["MOTA"]}
            print(f"  {name:10s} {cl:10s} FP {p['false_positives']:5d}  FN {p['false_negatives']:5d}  IDS {p['id_switches']:3d}  "
                  f"MOTA {p['MOTA'] * 100:6.2f}")
        allc = R[name]["test"]["pooled_tracking"]
        for k, key in (("FP", "false_positives"), ("FN", "false_negatives"), ("IDS", "id_switches")):
            per_class[name][f"sum_equals_all_classes_{k}"] = sum(per_class[name][cl][k] for cl in CLASSES) == allc[key]

    path = finish_run(run, metrics={"split_access": {**access, "purpose": "post-hoc analysis of the test run", "tuned": False},
                                    "label": NOTE, "final_run": args.final_run, "per_sequence_a_vs_c": rows,
                                    "sign_tests_a_vs_c": tests, "sign_convention": "positive = run a better than run c",
                                    "aggregates": agg,
                                    "per_class_fp_fn": per_class}, notes=NOTE)
    print(f"result: {path}")


if __name__ == "__main__":
    main()
