"""E4: score-threshold sweep per detector on the 7 clean tracking sequences, descriptive only.

    python -m experiments.run_e4_threshold_sweep --config experiments/configs/E4_threshold_sweep.yaml

CPU only, from the detection cache of the E4 tracking runs (ADR 0028). For every model and threshold:
CLEAR MOT (all classes and Car only) of the default tracker and the effort v2.1 ratio (all classes
and Car only; ADR 0034). The best point of each curve is marked as an ORACLE upper bound: it is
chosen on the evaluation sequences themselves (0019 is in the v2 test split), so it is never used to
choose anything. One JSON per model and one summary JSON.
"""
from __future__ import annotations

from experiments.lib.config import base_parser, load_config
from experiments.lib.effort_v21 import pool_effort_v21
from experiments.lib.paths import PROJECT_ROOT
from experiments.lib.results_io import finish_run, log_start, start_run
from experiments.lib.splits import check_model_sequences
from experiments.lib.tracking_eval import evaluate_sequences
from experiments.lib.variants import effort_for, load_cached

CLASSES = ("Car", "Pedestrian", "Cyclist")


def oracle(points: list[dict], key: str, best=max) -> dict:
    """The point with the best `key` (ties: lower threshold); marked as an oracle, descriptive only."""
    p = best(points, key=lambda r: (r[key], -r["threshold"]) if best is max else (r[key], r["threshold"]))
    return {"threshold": p["threshold"], key: p[key], "oracle": True}


def main() -> None:
    args = base_parser(__doc__).parse_args()
    cfg = load_config(args.config, args.overrides)
    seqs = list(cfg["sequences"])
    summary = {}
    for name in cfg["run_models"]:
        check_model_sequences(name, seqs, cfg.get("full_train_models"), cfg.get("clean_sequences"))
        mcfg = {**cfg, "model": name}
        detections, resolved = load_cached(mcfg, seqs)
        fov = next(iter(set(resolved.values())))
        run = start_run("E4", mcfg, seed=cfg["seed"], tag=f"threshold_sweep_{name}", dataset="kitti_tracking",
                        split="custom", model=name, weights=PROJECT_ROOT / cfg["models"][name]["weights"], detector_fov=fov)
        log_start(run)
        points = []
        for thr in cfg["thresholds"]:
            trk = cfg["tracking"].get("tracker", {})
            allc = evaluate_sequences(seqs, detections, thr, trk, cfg["tracking"]["match_iou"])
            car = evaluate_sequences(seqs, detections, thr, trk, cfg["tracking"]["match_iou"], classes=("Car",))
            e_all = pool_effort_v21([effort_for(s, detections[s], thr, trk, models=("v2.1",))["v2.1"] for s in seqs])
            e_car = pool_effort_v21([effort_for(s, detections[s], thr, trk, models=("v2.1",), classes=("Car",))["v2.1"]
                                     for s in seqs])
            p, c = allc["pooled_tracking"], car["pooled_tracking"]
            points.append({"threshold": thr, "MOTA": p["MOTA"], "IDS": p["id_switches"], "FP": p["false_positives"],
                           "FN": p["false_negatives"], "MOTA_car": c["MOTA"], "IDS_car": c["id_switches"],
                           "effort_v21": e_all["effort_ratio"], "effort_v21_car": e_car["effort_ratio"],
                           "effort_v21_counts": {k: e_all[k] for k in ("n_delete", "n_reject_tracks", "n_fix_boxes",
                                                                       "n_id_switches", "n_key_boxes", "n_manual_keys")},
                           "effort_v21_car_counts": {k: e_car[k] for k in ("n_delete", "n_reject_tracks", "n_fix_boxes",
                                                                           "n_id_switches", "n_key_boxes", "n_manual_keys")}})
            q = points[-1]
            print(f"  {name:15s} thr {thr:.1f}  MOTA {q['MOTA'] * 100:6.2f}  Car MOTA {q['MOTA_car'] * 100:6.2f}  "
                  f"effort v2.1 {q['effort_v21']:.4f}  Car {q['effort_v21_car']:.4f}")
        marks = {"MOTA": oracle(points, "MOTA"), "MOTA_car": oracle(points, "MOTA_car"),
                 "effort_v21": oracle(points, "effort_v21", min), "effort_v21_car": oracle(points, "effort_v21_car", min)}
        finish_run(run, metrics={"split_access": {"split": "custom", "purpose": "descriptive sweep", "tuned": False,
                                                  "note": "0019 is in the v2 test split; nothing is chosen here"},
                                 "sequences": seqs, "points": points, "oracle_points": marks},
                   notes="descriptive; oracle points are upper bounds chosen on the evaluation data")
        summary[name] = {"run_id": run["run_id"], "oracle_points": marks}
        print(f"  {name}: oracle {marks}")
    print("SWEEP_DONE")


if __name__ == "__main__":
    main()
