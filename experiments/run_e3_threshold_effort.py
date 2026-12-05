"""E3: detector score threshold sweep and the annotator-effort model, on the E1 dev detections.

    python -m experiments.run_e3_threshold_effort --config experiments/configs/E3_threshold_effort.yaml

For every score threshold of the config (default 0.1 ... 0.9): detection precision/recall per class
at that threshold (AP40 does not depend on it), CLEAR MOT of the default tracker fed with the
detections >= threshold, and the effort counts (experiments/lib/effort.py; a proxy with equal unit
weights, not time). One JSON per threshold (results/E3/<run_id>.json) and one CSV for the sweep.
Operating point: the threshold with the lowest pooled effort ratio on dev (rule in the config; ties:
the higher MOTA, then the lower threshold). At that threshold the effort is recomputed for the
tau_match x tau_fix sensitivity grid of experiments/README.md (invalid pairs listed as skipped).
"""
from __future__ import annotations

import csv

from experiments.lib.config import base_parser, load_config
from experiments.lib.effort import DEFAULT_THRESHOLDS, pool_effort, validate_thresholds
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
    model = cfg["models"][cfg["model"]]
    tracker = cfg.get("tracker", {})
    eff = cfg.get("effort", {})
    sweep_id = new_run_id("e3_sweep")
    rows = []
    for thr in cfg["thresholds"]:
        run = start_run("E3", {**cfg, "threshold": thr}, seed=cfg["seed"], tag=f"e3_thr{thr:g}", dataset="kitti_tracking",
                        split=access["split"], model=cfg["model"], weights=PROJECT_ROOT / model["weights"], detector_fov=fov)
        log_start(run)
        res = score_variant(seqs, detections, thr, tracker, cfg["match_iou"], eff.get("thresholds"), eff.get("weights"))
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
              f"fix {h['n_fix_boxes']}, ids {h['n_id_switches']})  -> {path.name}")

    best = min(rows, key=lambda r: (r["effort_ratio"], -r["MOTA"], r["threshold"]))
    op = best["threshold"]
    sens_run = start_run("E3", {**cfg, "operating_point": op}, seed=cfg["seed"], tag="e3_effort_sensitivity",
                         dataset="kitti_tracking", split=access["split"], model=cfg["model"],
                         weights=PROJECT_ROOT / model["weights"], detector_fov=fov)
    log_start(sens_run)
    sens = {}
    for name, th, reason in sensitivity_grid(cfg["sensitivity"]["tau_match"], cfg["sensitivity"]["tau_fix_shift"]):
        if th is None:
            sens[name] = {"skipped": reason}
            continue
        per = [effort_for(s, detections[s], op, tracker, th, eff.get("weights")) for s in seqs]
        sens[name] = {"thresholds": th, "pooled_effort": pool_effort(per)}
    finish_run(sens_run, metrics={"split_access": {**access, "purpose": "effort sensitivity", "tuned": False},
                                  "operating_point": op, "rule": cfg["operating_point_rule"], "sweep_id": sweep_id,
                                  "sensitivity": sens, "sequences": seqs},
               notes="effort at the operating point for other tau_match / tau_fix")
    csv_path = RESULTS_ROOT / "E3" / f"{sweep_id}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"operating point (min effort ratio on dev): {op}  effort {best['effort_ratio']:.4f}  MOTA {best['MOTA'] * 100:.2f}")
    for name, v in sens.items():
        print(f"  {name:36s} " + (f"effort {v['pooled_effort']['effort_ratio']:.4f}" if "pooled_effort" in v else f"skipped: {v['skipped']}"))
    print(f"csv: {csv_path}")


if __name__ == "__main__":
    main()
