"""The single run on the test split of the v2 tracking split, from the frozen test plan.

    python -m experiments.run_final_test --config experiments/configs/frozen_test_config.yaml \\
           --final --frozen-from <frozen_from of the config>

Runs exactly the runs of the plan (`runs`, `tau_fix_curve`) and nothing else:
* refuses unless the plan has `status: frozen`, --final is given and --frozen-from equals the plan's
  `frozen_from` (a dev run, checked by experiments/lib/splits.check_split_access);
* refuses if a finished result of this script already exists (the test split is evaluated once);
* detections: the cache of `cache_experiment` (ADR 0028); test sequences not yet detected with the
  same model, weights and crop are detected here (GPU) and cached;
* per run, on test and, for the report, on dev (cached detections): CLEAR MOT, detection AP40 per
  class and effort v1 / v2 / v2.1 (experiments/lib/variants.score_variant), per sequence and pooled;
  for runs with a `dev_run`, the dev numbers are compared with that run;
* tau_fix curve of one run on test and dev: assisted cost and manual baseline, v2 and v2.1.
One JSON (results/<experiment_id>/<run_id>.json) and one per-sequence CSV.
"""
from __future__ import annotations

import csv
import json

from experiments.lib.config import base_parser, load_config
from experiments.lib.effort_v2 import pool_effort_v2
from experiments.lib.effort_v21 import pool_effort_v21
from experiments.lib.paths import KITTI_TRACKING_ROOT, PROJECT_ROOT, RESULTS_ROOT
from experiments.lib.results_io import finish_run, log_start, start_run
from experiments.lib.splits import check_model_sequences, check_split_access
from experiments.lib.tracking_eval import (
    RAW_THRESHOLD,
    cache_meta,
    detect_sequence,
    detection_cache,
)
from experiments.lib.variants import effort_for, headline, score_variant
from experiments.run_e3_joint_grid import shifted_thresholds
from experiments.run_model_tracking_eval import resolve_sequences
from ingestion.sequence import SequenceLoader

CLASSES = ("Car", "Pedestrian", "Cyclist")
TAG = "final_test"


def already_run(exp: str) -> list[str]:
    folder = RESULTS_ROOT / exp
    return sorted(p.name for p in folder.glob(f"*_{TAG}_*.json") if not p.name.endswith(".start.json")) \
        if folder.is_dir() else []


def main() -> None:
    parser = base_parser(__doc__)
    parser.add_argument("--final", action="store_true", help="evaluate the test split (needs --frozen-from)")
    parser.add_argument("--frozen-from", default=None, help="the plan's frozen_from (dev run id)")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    if args.overrides:
        raise SystemExit("the frozen plan is run as written: no --set overrides")
    if cfg.get("status") != "frozen":
        raise SystemExit(f"plan status is {cfg.get('status')!r}, not 'frozen'")
    if args.frozen_from != cfg["frozen_from"]:
        raise SystemExit(f"--frozen-from must be the plan's frozen_from {cfg['frozen_from']}")
    if not cfg["test_sequences"].endswith(":test") or not cfg["dev_sequences"].endswith(":dev"):
        raise SystemExit("test_sequences / dev_sequences must name the test and dev parts of the split")
    access = check_split_access("test", final=args.final, frozen_from=args.frozen_from)
    exp = cfg["experiment_id"]
    done = already_run(exp)
    if done:
        raise SystemExit(f"the test split was already evaluated with this plan: {done}")

    test, dev = resolve_sequences(cfg["test_sequences"]), resolve_sequences(cfg["dev_sequences"])
    runs = cfg["runs"]
    models = sorted({r["model"] for r in runs.values()})
    for m in models:
        check_model_sequences(m, test + dev, cfg.get("full_train_models"), cfg.get("clean_sequences"))
    run = start_run(exp, cfg, seed=cfg["seed"], tag=TAG, dataset="kitti_tracking", split="test",
                    model="+".join(models), weights=None, detector_fov=cfg["detector_fov"])
    print(f"start: {log_start(run)}")

    from detection.fov import sequence_mode
    detections, sources, fovs = {}, {}, {}
    for m in models:
        mc = cfg["models"][m]
        cfg_file, weights = PROJECT_ROOT / mc["cfg"], PROJECT_ROOT / mc["weights"]
        holder = {}

        def make_detector(cfg_file=cfg_file, weights=weights, holder=holder):
            if "d" not in holder:
                from detection.detector import Detector
                holder["d"] = Detector(cfg_file=cfg_file, checkpoint=weights, score_threshold=RAW_THRESHOLD,
                                       fov=cfg["detector_fov"])
            return holder["d"]

        detections[m], sources[m], fovs[m] = {}, {}, {}
        for s in test + dev:
            fov = sequence_mode(SequenceLoader(KITTI_TRACKING_ROOT, "training", s), cfg["detector_fov"])
            fovs[m][s] = fov
            dets, secs = detect_sequence(make_detector, s, detection_cache(cfg["cache_experiment"], m, fov, s),
                                         cache_meta(cfg_file, weights, fov))
            if s in dev and secs is not None:
                raise SystemExit(f"{m} {s}: dev detections were not cached; the dev numbers must come from the cache")
            detections[m][s] = dets
            sources[m][s] = "cache" if secs is None else f"detected ({secs:.1f} s)"
            print(f"  {m} {s}: {len(dets)} frames, {sources[m][s]}")
        if "d" in holder:
            del holder["d"]
            import torch
            torch.cuda.empty_cache()

    eff = cfg.get("effort", {})
    out, csv_rows = {}, []
    for name, r in runs.items():
        out[name] = {"configuration": r}
        for part, seqs in (("test", test), ("dev", dev)):
            res = score_variant(seqs, detections[r["model"]], r["score_threshold"], r["tracker"], cfg["match_iou"],
                                eff.get("thresholds"), eff.get("weights"), eff.get("weights_v2"), eff.get("weights_v21"))
            h = headline(res)
            out[name][part] = {"sequences": seqs, "headline": h, **res}
            print(f"  {name:15s} {part:4s} MOTA {h['MOTA'] * 100:6.2f}  IDS {h['IDS']:4d}  FRAG {h['FRAG']:4d}  "
                  f"effort v1 {h['effort_ratio']:.4f}  v2 {h['v2_effort_ratio']:.4f}  v2.1 {h['v21_effort_ratio']:.4f}  "
                  "AP40 " + " ".join(f"{c} {res['pooled_detection'][c]['AP40'] * 100:.2f}" for c in CLASSES))
            for s in [*seqs, "pooled"]:
                v = res["per_sequence"][s] if s != "pooled" else {
                    "tracking": res["pooled_tracking"], "detection": res["pooled_detection"],
                    "effort": res["pooled_effort"], "effort_v2": res["pooled_effort_v2"], "effort_v21": res["pooled_effort_v21"]}
                t, d = v["tracking"], v["detection"]
                csv_rows.append([name, r["model"], part, s, t["frames"], t["gt_objects"], f"{t['MOTA']:.6f}", t["id_switches"],
                                 t["fragmentations"], t["mostly_tracked"], t["mostly_lost"], t["false_positives"],
                                 t["false_negatives"], *(f"{d[c]['AP40']:.6f}" for c in CLASSES),
                                 f"{v['effort']['effort_ratio']:.6f}", f"{v['effort_v2']['effort_ratio']:.6f}",
                                 f"{v['effort_v21']['effort_ratio']:.6f}"])
        if r.get("dev_run"):
            src = json.loads((RESULTS_ROOT / "E3" / f"{r['dev_run']}.json").read_text(encoding="utf-8"))["metrics"]
            same = (src["pooled_tracking"] == out[name]["dev"]["pooled_tracking"]
                    and src["pooled_effort_v21"]["effort_cost"] == out[name]["dev"]["pooled_effort_v21"]["effort_cost"])
            out[name]["dev_matches_dev_run"] = same
            print(f"  {name}: dev numbers identical to {r['dev_run']}: {same}")

    curve_cfg = cfg["tau_fix_curve"]
    cr = runs[curve_cfg["run"]]
    curve = {}
    for part, seqs in (("test", test), ("dev", dev)):
        curve[part] = []
        for shift in curve_cfg["tau_fix_shift"]:
            th = shifted_thresholds(shift)
            per = [effort_for(s, detections[cr["model"]][s], cr["score_threshold"], cr["tracker"], th, models=("v2", "v2.1"),
                              weights_v2=eff.get("weights_v2"), weights_v21=eff.get("weights_v21")) for s in seqs]
            p2, p21 = pool_effort_v2([e["v2"] for e in per]), pool_effort_v21([e["v2.1"] for e in per])
            curve[part].append({"tau_fix_shift": shift, "tau_fix": {c: th[c]["tau_fix"] for c in CLASSES},
                                "manual_keys": p21["n_manual_keys"], "assisted_cost_v2": p2["effort_cost"],
                                "assisted_cost_v21": p21["effort_cost"], "ratio_v2": p2["effort_ratio"],
                                "ratio_v21": p21["effort_ratio"]})
            print(f"  curve {part:4s} shift {shift:+.2f}: manual keys {p21['n_manual_keys']}  v2 {p2['effort_ratio']:.4f}  "
                  f"v2.1 {p21['effort_ratio']:.4f}")

    path = finish_run(run, metrics={"split_access": {**access, "purpose": "final test, frozen plan", "tuned": False},
                                    "plan_status": cfg["status"],
                                    "weights": {m: str(PROJECT_ROOT / cfg["models"][m]["weights"]) for m in models},
                                    "test_sequences": test, "dev_sequences": dev,
                                    "detections_from": sources, "detector_fov_resolved": fovs,
                                    "runs": out, "tau_fix_curve": curve},
                      notes="the single evaluation of the test split; dev numbers of the same configurations for comparison")
    csv_path = path.with_name(f"{run['run_id']}_per_sequence.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["run", "model", "split", "sequence", "frames", "gt_objects", "MOTA", "IDS", "FRAG", "MT", "ML", "FP", "FN",
                    *(f"{c}_AP40" for c in CLASSES), "effort_v1", "effort_v2", "effort_v21"])
        w.writerows(csv_rows)
    print(f"result: {path}\ncsv: {csv_path}")


if __name__ == "__main__":
    main()
