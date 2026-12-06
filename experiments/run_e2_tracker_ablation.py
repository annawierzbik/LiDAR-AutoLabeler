"""E2 tracker ablations: one factor at a time against the default tracker, on the E1 dev detections.

    python -m experiments.run_e2_tracker_ablation --config experiments/configs/E2_tracker_ablation.yaml
    python -m experiments.run_e2_tracker_ablation --config ... --set "only=['default','min_hits=1']"

The grid file lists the factors and their values; every value that differs from the default gives
one combination (default + that one change), plus the default itself. One result JSON per
combination (results/E2/<run_id>.json, tag e2_<factor>=<value>), plus one CSV with a row per
combination for the whole grid. Metrics as in E1 (CLEAR MOT, 3D IoU matching) and the E3 effort (models v1, v2 and v2.1, ADR 0032 / 0034)
counts. Dev only; the test split is evaluated later, once, with the setting chosen here
(--final --frozen-from in run_e1_tracking with the chosen tracker parameters).
"""
from __future__ import annotations

import csv
import json

from experiments.lib.config import base_parser, load_config
from experiments.lib.paths import PROJECT_ROOT, RESULTS_ROOT
from experiments.lib.results_io import finish_run, log_start, new_run_id, start_run
from experiments.lib.splits import check_split_access
from experiments.lib.variants import headline, load_cached, score_variant
from experiments.run_model_tracking_eval import resolve_sequences
from tracking.tracker import Tracker

TRACKER_KEYS = ("iou_threshold", "max_age", "min_hits", "association", "max_center_distance", "size_ema", "motion_model")


def combinations(grid: dict, default: dict) -> list[tuple[str, dict]]:
    """[("default", {}), ("min_hits=1", {"min_hits": 1}), ...]; values equal to the default are skipped."""
    out = [("default", {})]
    for factor, values in grid.items():
        for v in values:
            if v == default.get(factor):
                continue
            out.append((f"{factor}={json.dumps(v) if isinstance(v, (dict, list)) else v}", {factor: v}))
    return out


def main() -> None:
    args = base_parser(__doc__).parse_args()
    cfg = load_config(args.config, args.overrides)
    part = cfg["sequences"].partition(":")[2]
    access = check_split_access(part)
    if part != "dev":
        raise SystemExit("E2 tunes the tracker: dev only")
    seqs = resolve_sequences(cfg["sequences"])
    detections, resolved = load_cached(cfg, seqs)
    fov = next(iter(set(resolved.values()))) if len(set(resolved.values())) == 1 else resolved
    base = dict(cfg.get("base_tracker", {}))
    default = {k: getattr(Tracker(**base), k) for k in TRACKER_KEYS}
    combos = combinations(cfg["grid"], default)
    if cfg.get("only"):
        combos = [c for c in combos if c[0] in cfg["only"]]
    model = cfg["models"][cfg["model"]]
    grid_id = new_run_id("e2_grid")
    rows = []
    for name, change in combos:
        params = {**base, **change}
        run = start_run("E2", {**cfg, "combination": name, "tracker": params}, seed=cfg["seed"], tag=f"e2_{name}",
                        dataset="kitti_tracking", split=access["split"], model=cfg["model"],
                        weights=PROJECT_ROOT / model["weights"], detector_fov=fov)
        log_start(run)
        res = score_variant(seqs, detections, cfg["threshold"], params, cfg["match_iou"],
                            cfg.get("effort", {}).get("thresholds"), cfg.get("effort", {}).get("weights"),
                            cfg.get("effort", {}).get("weights_v2"), cfg.get("effort", {}).get("weights_v21"))
        tracker = Tracker(**params)
        metrics = {"split_access": {**access, "purpose": "tracker ablation", "tuned": True},
                   "combination": name, "factor": next(iter(change), None), "value": next(iter(change.values()), None),
                   "tracker_params": {k: getattr(tracker, k) for k in TRACKER_KEYS},
                   "score_threshold": cfg["threshold"], "match_iou": cfg["match_iou"], "grid_id": grid_id,
                   "sequences": seqs, **res}
        path = finish_run(run, metrics=metrics, notes="E2: one factor changed against the default tracker")
        h = headline(res)
        rows.append({"combination": name, "run_id": run["run_id"], **h})
        print(f"  {name:32s} MOTA {h['MOTA'] * 100:6.2f}  IDS {h['IDS']:4d}  FRAG {h['FRAG']:4d}  "
              f"MT {h['MT']:3d}  ML {h['ML']:3d}  effort v1 {h['effort_ratio']:.4f}  v2 {h['v2_effort_ratio']:.4f} "
              f"(keys {h['v2_n_key_boxes']}, fix {h['v2_n_fix_boxes']}, del {h['v2_n_delete']}, ids {h['v2_n_id_switches']})  "
              f"v2.1 {h['v21_effort_ratio']:.4f} (rej {h['v21_n_reject_tracks']})"
              f"  -> {path.name}")
    csv_path = RESULTS_ROOT / "E2" / f"{grid_id}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"csv: {csv_path}")


if __name__ == "__main__":
    main()
