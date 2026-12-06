"""E3: detector score threshold sweep and the annotator-effort model, on the E1 dev detections.

    python -m experiments.run_e3_threshold_effort --config experiments/configs/E3_threshold_effort.yaml

For every score threshold of the config (default 0.1 ... 0.9): detection precision/recall per class
at that threshold (AP40 does not depend on it), CLEAR MOT of the default tracker fed with the
detections >= threshold, and the effort counts of both effort models (v1: experiments/lib/effort.py,
v2: experiments/lib/effort_v2.py, ADR 0032; v2.1: effort_v21.py, ADR 0034; proxies with equal unit weights, not time). One JSON per
threshold (results/E3/<run_id>.json) and one CSV for the sweep. Operating point, per effort model:
the threshold with the lowest pooled effort ratio on dev (rule in the config; ties: the higher MOTA,
then the lower threshold). At each model's operating point that model's effort is recomputed for the
tau_match x tau_fix sensitivity grid of experiments/README.md (invalid pairs listed as skipped).
"""
from __future__ import annotations

import csv

from experiments.lib.config import base_parser, load_config
from experiments.lib.effort import DEFAULT_THRESHOLDS, pool_effort, validate_thresholds
from experiments.lib.effort_v2 import pool_effort_v2
from experiments.lib.effort_v21 import pool_effort_v21
from experiments.lib.paths import PROJECT_ROOT, RESULTS_ROOT
from experiments.lib.results_io import finish_run, log_start, new_run_id, start_run
from experiments.lib.splits import check_split_access
from experiments.lib.variants import effort_for, headline, load_cached, score_variant
from experiments.run_model_tracking_eval import resolve_sequences

CLASSES = ("Car", "Pedestrian", "Cyclist")


def sensitivity_grid(tau_match_values, tau_fix_shifts) -> list[tuple[str, dict | None, str]]:
    """[(name, thresholds or None, reason)]: tau_match applies to all classes, tau_fix is the class
    default shifted; pairs with tau_fix <= tau_match (or > 1) are returned with None and a reason."""
    out = []
    for m in tau_match_values:
        for s in tau_fix_shifts:
            th = {c: {"tau_match": float(m), "tau_fix": round(DEFAULT_THRESHOLDS[c]["tau_fix"] + s, 6)} for c in CLASSES}
            name = f"tau_match={m:g},tau_fix_shift={s:+g}"
            try:
                out.append((name, validate_thresholds(th), ""))
            except ValueError as e:
                out.append((name, None, str(e)))
    return out


def main() -> None:
    args = base_parser(__doc__).parse_args()
    cfg = load_config(args.config, args.overrides)
    part = cfg["sequences"].partition(":")[2]
    access = check_split_access(part)
    if part != "dev":
        raise SystemExit("E3 chooses an operating point: dev only")
    seqs = resolve_sequences(cfg["sequences"])
    detections, resolved = load_cached(cfg, seqs)
    fov = next(iter(set(resolved.values()))) if len(set(resolved.values())) == 1 else resolved
    model_cfg = cfg["models"][cfg["model"]]
    tracker = cfg.get("tracker", {})
    eff = cfg.get("effort", {})
    sweep_id = new_run_id("e3_sweep")
    rows = []
    for thr in cfg["thresholds"]:
        run = start_run("E3", {**cfg, "threshold": thr}, seed=cfg["seed"], tag=f"e3_thr{thr:g}", dataset="kitti_tracking",
                        split=access["split"], model=cfg["model"], weights=PROJECT_ROOT / model_cfg["weights"], detector_fov=fov)
        log_start(run)
        res = score_variant(seqs, detections, thr, tracker, cfg["match_iou"], eff.get("thresholds"), eff.get("weights"),
                            eff.get("weights_v2"), eff.get("weights_v21"))
        d = res["pooled_detection"]
        metrics = {"split_access": {**access, "purpose": "threshold sweep", "tuned": True}, "score_threshold": thr,
                   "match_iou": cfg["match_iou"], "tracker": tracker, "sweep_id": sweep_id, "sequences": seqs,
                   "detection_at_threshold": {c: {k: d[c][k] for k in ("precision", "recall", "num_gt")} for c in CLASSES},
                   **res}
        path = finish_run(run, metrics=metrics, notes="E3 sweep: tracker defaults, effort weights as in the config")
        h = headline(res)
        rows.append({"threshold": thr, "run_id": run["run_id"], **h,
                     **{f"{c}_precision": d[c]["precision"] for c in CLASSES}, **{f"{c}_recall": d[c]["recall"] for c in CLASSES}})
        print(f"  thr {thr:.1f}  MOTA {h['MOTA'] * 100:6.2f}  Car P {d['Car']['precision']:.3f} R {d['Car']['recall']:.3f}  "
              f"effort {h['effort_ratio']:.4f} (del {h['n_delete']}, add {h['n_add_tracks']}, miss {h['n_missing_boxes']}, "
              f"fix {h['n_fix_boxes']}, ids {h['n_id_switches']})  v2 {h['v2_effort_ratio']:.4f} (keys {h['v2_n_key_boxes']}, "
              f"fix {h['v2_n_fix_boxes']}, del {h['v2_n_delete']}, ids {h['v2_n_id_switches']})  v2.1 {h['v21_effort_ratio']:.4f} "
              f"(rej {h['v21_n_reject_tracks']}, keys {h['v21_n_key_boxes']}, fix {h['v21_n_fix_boxes']})  -> {path.name}")

    ops = {}
    for model, key, pool in (("v1", "effort_ratio", pool_effort), ("v2", "v2_effort_ratio", pool_effort_v2),
                             ("v2.1", "v21_effort_ratio", pool_effort_v21)):
        best = min(rows, key=lambda r, k=key: (r[k], -r["MOTA"], r["threshold"]))
        op = best["threshold"]
        ops[model] = {"threshold": op, "effort_ratio": best[key], "MOTA": best["MOTA"], "IDS": best["IDS"]}
        sens_run = start_run("E3", {**cfg, "operating_point": op, "effort_model": model}, seed=cfg["seed"],
                             tag=f"e3_effort_sensitivity_{model}", dataset="kitti_tracking", split=access["split"],
                             model=cfg["model"], weights=PROJECT_ROOT / model_cfg["weights"], detector_fov=fov)
        log_start(sens_run)
        sens = {}
        for name, th, reason in sensitivity_grid(cfg["sensitivity"]["tau_match"], cfg["sensitivity"]["tau_fix_shift"]):
            if th is None:
                sens[name] = {"skipped": reason}
                continue
            per = [effort_for(s, detections[s], op, tracker, th, eff.get("weights"), eff.get("weights_v2"),
                              models=(model,), weights_v21=eff.get("weights_v21"))[model] for s in seqs]
            sens[name] = {"thresholds": th, "pooled_effort": pool(per)}
        finish_run(sens_run, metrics={"split_access": {**access, "purpose": "effort sensitivity", "tuned": False},
                                      "effort_model": model, "operating_point": op, "rule": cfg["operating_point_rule"],
                                      "sweep_id": sweep_id, "sensitivity": sens, "sequences": seqs},
                   notes=f"effort ({model}) at its operating point for other tau_match / tau_fix")
        ops[model]["sensitivity"] = {n: (v["pooled_effort"]["effort_ratio"] if "pooled_effort" in v else None)
                                     for n, v in sens.items()}
    csv_path = RESULTS_ROOT / "E3" / f"{sweep_id}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for model, o in ops.items():
        print(f"operating point {model} (min effort ratio on dev): {o['threshold']}  effort {o['effort_ratio']:.4f}  "
              f"MOTA {o['MOTA'] * 100:.2f}  IDS {o['IDS']}")
        for name, v in o["sensitivity"].items():
            print(f"  {model} {name:36s} " + (f"effort {v:.4f}" if v is not None else "skipped"))
    print(f"csv: {csv_path}")


if __name__ == "__main__":
    main()
