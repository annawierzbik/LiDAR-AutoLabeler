"""E3 joint grid: score threshold x min_hits x max_age on the E1 dev detections, effort v1 / v2 / v2.1.

    python -m experiments.run_e3_joint_grid --config experiments/configs/E3_joint_grid.yaml

Dev only, CPU only (cached detections, ADR 0028). Per configuration: CLEAR MOT, detection at the
threshold and the three effort models (one JSON each, results/E3/<run_id>.json). Then, in one summary
JSON and CSV:
* the configuration chosen by the selection rule of the config (written before the run, ADR 0034);
* stability of that choice: other tolerances, leave one dev sequence out, effort v2.1 with tau_fix
  shifted (recomputed for every configuration, manual baseline included);
* effort vs tau_fix of the default configuration: assisted cost and manual baseline, v2 and v2.1.
"""
from __future__ import annotations

import csv
import itertools

from evaluation.tracking_metrics import pool_tracking_summaries
from experiments.lib.config import base_parser, load_config
from experiments.lib.effort import DEFAULT_THRESHOLDS
from experiments.lib.effort_v2 import pool_effort_v2
from experiments.lib.effort_v21 import pool_effort_v21
from experiments.lib.paths import PROJECT_ROOT, RESULTS_ROOT
from experiments.lib.results_io import finish_run, log_start, new_run_id, start_run
from experiments.lib.splits import check_split_access
from experiments.lib.variants import effort_for, headline, load_cached, score_variant
from experiments.run_model_tracking_eval import resolve_sequences

CLASSES = ("Car", "Pedestrian", "Cyclist")
ORDER = ("score_threshold", "min_hits", "max_age")


def shifted_thresholds(shift: float) -> dict:
    """Default tau_match, tau_fix of every class shifted by `shift`."""
    return {c: {"tau_match": t["tau_match"], "tau_fix": round(t["tau_fix"] + shift, 6)} for c, t in DEFAULT_THRESHOLDS.items()}


def select(rows: list[dict], metric: str, tolerance: float) -> dict:
    """Rule of the config: rows with rows[metric] <= (1 + tolerance) * minimum; among them the highest
    MOTA; ties: lower metric, then lower score threshold, min_hits, max_age."""
    best = min(r[metric] for r in rows)
    near = [r for r in rows if r[metric] <= (1.0 + tolerance) * best]
    return min(near, key=lambda r: (-r["MOTA"], r[metric], *(r[k] for k in ORDER)))


def name_of(r: dict) -> str:
    return f"thr{r['score_threshold']:g}_mh{r['min_hits']}_ma{r['max_age']}"


def main() -> None:
    args = base_parser(__doc__).parse_args()
    cfg = load_config(args.config, args.overrides)
    part = cfg["sequences"].partition(":")[2]
    access = check_split_access(part)
    if part != "dev":
        raise SystemExit("the joint grid chooses a configuration: dev only")
    seqs = resolve_sequences(cfg["sequences"])
    detections, resolved = load_cached(cfg, seqs)
    fov = next(iter(set(resolved.values()))) if len(set(resolved.values())) == 1 else resolved
    weights = PROJECT_ROOT / cfg["models"][cfg["model"]]["weights"]
    eff = cfg.get("effort", {})
    rule = cfg["selection_rule"]
    grid_id = new_run_id("e3_joint_grid")
    common = {"seed": cfg["seed"], "dataset": "kitti_tracking", "split": access["split"], "model": cfg["model"],
              "weights": weights, "detector_fov": fov}

    rows, per_seq = [], {}
    for thr, mh, ma in itertools.product(*(cfg["grid"][k] for k in ORDER)):
        tracker = {**cfg.get("base_tracker", {}), "min_hits": mh, "max_age": ma}
        r = {"score_threshold": thr, "min_hits": mh, "max_age": ma}
        run = start_run("E3", {**cfg, "configuration": r}, tag=f"e3_grid_{name_of(r)}", **common)
        log_start(run)
        res = score_variant(seqs, detections, thr, tracker, cfg["match_iou"], eff.get("thresholds"), eff.get("weights"),
                            eff.get("weights_v2"), eff.get("weights_v21"))
        path = finish_run(run, metrics={"split_access": {**access, "purpose": "joint grid", "tuned": True},
                                        "configuration": r, "tracker": tracker, "match_iou": cfg["match_iou"],
                                        "grid_id": grid_id, "sequences": seqs, **res},
                          notes="E3 joint grid (score threshold x min_hits x max_age), default association")
        h = headline(res)
        row = {**r, "run_id": run["run_id"], **h}
        rows.append(row)
        per_seq[name_of(r)] = {s: {"tracking": res["per_sequence"][s]["tracking"], "v21": res["per_sequence"][s]["effort_v21"]}
                               for s in seqs}
        print(f"  {name_of(r):18s} MOTA {h['MOTA'] * 100:6.2f}  IDS {h['IDS']:4d}  effort v1 {h['effort_ratio']:.4f}  "
              f"v2 {h['v2_effort_ratio']:.4f}  v2.1 {h['v21_effort_ratio']:.4f} (rej {h['v21_n_reject_tracks']}, "
              f"keys {h['v21_n_key_boxes']}, fix {h['v21_n_fix_boxes']}, del {h['v21_n_delete']})  -> {path.name}")

    chosen = select(rows, rule["metric"], rule["tolerance_relative"])
    st = cfg["stability"]
    by_tol = {f"{t:g}": name_of(select(rows, rule["metric"], t)) for t in st["tolerances_relative"]}
    loso = {}
    if st.get("leave_one_sequence_out"):
        for out in seqs:
            keep = [s for s in seqs if s != out]
            sub = []
            for r in rows:
                ps = per_seq[name_of(r)]
                mota = pool_tracking_summaries([ps[s]["tracking"] for s in keep])["MOTA"]
                ratio = pool_effort_v21([ps[s]["v21"] for s in keep])["effort_ratio"]
                sub.append({**{k: r[k] for k in ORDER}, "MOTA": mota, rule["metric"]: ratio})
            loso[out] = name_of(select(sub, rule["metric"], rule["tolerance_relative"]))
    tau_sel, tau_rows = {}, {}
    for shift in st.get("tau_fix_shift", []):
        th = shifted_thresholds(shift)
        sub = []
        for r in rows:
            tracker = {**cfg.get("base_tracker", {}), "min_hits": r["min_hits"], "max_age": r["max_age"]}
            p = pool_effort_v21([effort_for(s, detections[s], r["score_threshold"], tracker, th, models=("v2.1",),
                                            weights_v21=eff.get("weights_v21"))["v2.1"] for s in seqs])
            sub.append({**{k: r[k] for k in ORDER}, "MOTA": r["MOTA"], rule["metric"]: p["effort_ratio"],
                        "n_manual_keys": p["n_manual_keys"]})
        tau_rows[f"{shift:+g}"] = sub
        tau_sel[f"{shift:+g}"] = name_of(select(sub, rule["metric"], rule["tolerance_relative"]))
        print(f"  tau_fix shift {shift:+g}: chosen {tau_sel[f'{shift:+g}']}")

    curve_cfg = cfg["tau_fix_curve"]
    curve = []
    for shift in curve_cfg["tau_fix_shift"]:
        th = shifted_thresholds(shift)
        per = [effort_for(s, detections[s], curve_cfg["score_threshold"], curve_cfg["tracker"], th, models=("v2", "v2.1"),
                          weights_v21=eff.get("weights_v21")) for s in seqs]
        p2, p21 = pool_effort_v2([e["v2"] for e in per]), pool_effort_v21([e["v2.1"] for e in per])
        curve.append({"tau_fix_shift": shift, "tau_fix": {c: th[c]["tau_fix"] for c in CLASSES},
                      "n_manual_boxes": p21["n_manual_boxes"], "manual_keys": p21["n_manual_keys"],
                      "manual_keys_v2": p2["n_manual_keys"], "assisted_cost_v2": p2["effort_cost"],
                      "assisted_cost_v21": p21["effort_cost"], "ratio_v2": p2["effort_ratio"], "ratio_v21": p21["effort_ratio"]})
        print(f"  curve shift {shift:+.2f}: manual keys {p21['n_manual_keys']}  assisted v2 {p2['effort_cost']:.0f} "
              f"v2.1 {p21['effort_cost']:.0f}  ratio v2 {p2['effort_ratio']:.4f} v2.1 {p21['effort_ratio']:.4f}")

    summary_run = start_run("E3", cfg, tag="e3_joint_grid_selection", **common)
    log_start(summary_run)
    out = finish_run(summary_run, metrics={
        "split_access": {**access, "purpose": "joint grid selection", "tuned": True}, "grid_id": grid_id,
        "sequences": seqs, "selection_rule": rule, "chosen": {k: chosen[k] for k in (*ORDER, "run_id")},
        "chosen_headline": {k: chosen[k] for k in chosen if k not in ORDER},
        "minimum_v21": min(r["v21_effort_ratio"] for r in rows),
        "rows": [{k: r[k] for k in (*ORDER, "run_id", "MOTA", "IDS", "effort_ratio", "v2_effort_ratio", "v21_effort_ratio",
                                    "v21_n_reject_tracks", "v21_n_key_boxes", "v21_n_fix_boxes", "v21_n_delete",
                                    "v21_n_id_switches")} for r in rows],
        "stability": {"by_tolerance": by_tol, "leave_one_sequence_out": loso, "tau_fix_shift": tau_sel,
                      "tau_fix_shift_rows": tau_rows},
        "tau_fix_curve": curve}, notes="selection by the rule of the config; stability is reported, not used")
    csv_path = RESULTS_ROOT / "E3" / f"{grid_id}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"chosen: {name_of(chosen)}  v2.1 {chosen['v21_effort_ratio']:.4f} (min {min(r['v21_effort_ratio'] for r in rows):.4f})  "
          f"MOTA {chosen['MOTA'] * 100:.2f}  IDS {chosen['IDS']}  run {chosen['run_id']}")
    print(f"by tolerance: {by_tol}")
    print(f"leave one sequence out: {loso}")
    print(f"tau_fix shift: {tau_sel}")
    print(f"result: {out}\ncsv: {csv_path}")


if __name__ == "__main__":
    main()
