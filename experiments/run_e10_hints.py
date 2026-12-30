"""E10: hints for objects the system missed (ADR 0039). Analysis only, CPU only, no UI, no change to the
application: a hint is a point with a suggested class; it is never a box and never exported.

    python -m experiments.run_e10_hints --config experiments/configs/E10_hints.yaml                # dev grid + selection
    python -m experiments.run_e10_hints --config experiments/configs/E10_frozen_test.yaml \\
           --final --frozen-from <dev selection run id>                                          # test, once
    python -m experiments.run_e10_hints --config experiments/configs/E10_frozen_test.yaml \\
           --set mode=nuscenes --set nuscenes.models=[clean_666,second]                          # descriptive

System output: clean_666, configuration (a) (score 0.6, min_hits 3, max_age 5), detections of the E1
cache (score >= 0.1; the E6 / E9 cache on nuScenes). A missed object is a GT object that CLEAR MOT
(evaluation.tracking_metrics.TrackingEvaluator, match IoU 0.3, unchanged) leaves unmatched in a
frame; read from the evaluator after each update (a GT id is matched in a frame iff its last matched
frame is that frame). Everything in the camera FOV (KITTI) or the front wedge (nuScenes).

Sources: A detections with score in [s_min, 0.6) and BEV IoU <= 0.1 with every box of the system
output; B clusters of the non-ground points (RANSAC plane, DBSCAN with a radius growing with distance,
class from size, clusters with >= half their points in a system box dropped), with or without temporal
consistency; A+B the union without duplicates. Hits: BEV center distance <= tolerance of the missed
object's class, one-to-one, greedy by distance. False hint: no hit; a false hint whose point projects
into a DontCare box of the frame is not counted (KITTI has no GT there).
"""
from __future__ import annotations

import itertools
import json
import statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from common.geometry import bev_iou, iou_3d
from evaluation.ground_truth import filter_to_camera_fov, load_frame_gt
from evaluation.tracking_metrics import TrackingEvaluator
from experiments.lib import hints as H
from experiments.lib.config import base_parser, load_config
from experiments.lib.distance_bins import bin_label, distance, in_bin
from experiments.lib.effort import DEFAULT_THRESHOLDS
from experiments.lib.paths import (
    KITTI_TRACKING_ROOT,
    NUSCENES_MINI_CONVERTED,
    PROJECT_ROOT,
    RESULTS_ROOT,
)
from experiments.lib.results_io import finish_run, log_start, start_run
from experiments.lib.splits import check_split_access
from experiments.lib.tracking_eval import (
    cache_meta,
    detection_cache,
    load_cached_detections,
)
from experiments.lib.variants import load_cached, tracks_per_frame
from experiments.run_model_tracking_eval import resolve_sequences
from ingestion.calibration import Calibration
from ingestion.loader import load_point_cloud, parse_tracking_labels
from ingestion.sequence import SequenceLoader

SOURCES = ("A", "B", "AB")
POINT_BINS = ((0, 0, "0"), (1, 10, "1-10"), (11, 50, "11-50"), (51, None, ">50"))


# --------------------------------------------------------------------------- configurations

def cluster_key(c: dict) -> str:
    return f"e{c['eps_min']:g}_k{c['eps_per_m']:g}_m{c['min_samples']}"


def grid_configs(grid: dict) -> dict[str, list[dict]]:
    """{source: [configuration, ...]} in the order of the grid."""
    a = [{"source": "A", "s_min": s} for s in grid["A"]["s_min"]]
    cl = [dict(zip(("eps_min", "eps_per_m", "min_samples"), v, strict=True))
          for v in itertools.product(grid["B"]["eps_min"], grid["B"]["eps_per_m"], grid["B"]["min_samples"])]
    b = [{"source": "B", "cluster": c, "temporal": t} for c in cl for t in grid["B"]["temporal"]]
    ab = [{"source": "AB", "s_min": x["s_min"], "cluster": y["cluster"], "temporal": y["temporal"]} for x in a for y in b]
    return {"A": a, "B": b, "AB": ab}


def config_name(c: dict) -> str:
    parts = []
    if "s_min" in c:
        parts.append(f"s{c['s_min']:g}")
    if "cluster" in c:
        parts.append(cluster_key(c["cluster"]) + ("_t" if c["temporal"] else "_n"))
    return f"{c['source']}_" + "_".join(parts)


def config_order(c: dict) -> tuple:
    """Tie order of the selection rule: the more conservative configuration first (higher s_min,
    temporal on, more min_samples, smaller radii)."""
    cl = c.get("cluster") or {}
    return (-c.get("s_min", 0.0), not c.get("temporal", False), -cl.get("min_samples", 0),
            cl.get("eps_min", 0.0), cl.get("eps_per_m", 0.0))


# --------------------------------------------------------------------------- collection

def system_and_missed(gts, ignores, tracks_in_view, match_iou):
    """Per frame: (missed GT boxes, matched GT boxes); CLEAR MOT matching of the system unchanged."""
    ev = TrackingEvaluator(match_iou=match_iou)
    out = []
    for gt, ign, trk in zip(gts, ignores, tracks_in_view, strict=True):
        ev.update(gt, ign, trk)
        matched = [g for g in gt if ev.last_frame_tracked.get(g.track_id) == ev.frame]
        missed = [g for g in gt if ev.last_frame_tracked.get(g.track_id) != ev.frame]
        out.append((missed, matched))
    return out, ev.summary()


def candidate_a(dets, system, threshold, view_mask_fn, iou_max):
    """Detections with score in [0.1, threshold) in the view and BEV IoU <= iou_max with every system box."""
    out = []
    for d in dets:
        if d.score >= threshold:
            continue
        if any(bev_iou(d, s) > iou_max for s in system):
            continue
        out.append(H.Hint(x=d.x, y=d.y, z=d.z, label=d.label, source="A", box=d, score=float(d.score)))
    if not out:
        return out
    keep = view_mask_fn(np.array([[h.x, h.y, h.z] for h in out]))
    return [h for h, k in zip(out, keep, strict=True) if k]


def frame_clusters(points, view_mask_fn, gp, rules, cluster_cfgs, max_range, seed):
    pts = points[view_mask_fn(points[:, :3]) & (np.hypot(points[:, 0], points[:, 1]) <= max_range)]
    plane, fitted = H.fit_ground(pts, gp, seed=seed)
    h = H.height_above(pts, plane)
    obj = pts[(h >= gp.min_height) & (h <= gp.max_height)]
    res = {}
    for c in cluster_cfgs:
        labels = H.dbscan_range(obj, H.ClusterParams(**c))
        res[cluster_key(c)] = (H.make_clusters(obj, plane, labels, rules), obj)
    return res, fitted


def b_hints(clusters, obj, system, frac_max, view_mask_fn):
    """Clusters -> hints; a cluster with >= frac_max of its points inside a system box (BEV) is dropped.
    Returns [(hint, kept by the system-box rule)] in cluster order."""
    out = []
    for c in clusters:
        pts = obj[c.members]
        inside = np.zeros(len(pts), dtype=bool)
        for s in system:
            inside |= H.points_in_box_bev(pts, s)
        keep = (inside.mean() < frac_max if len(pts) else True) and bool(view_mask_fn(np.array([c.box.center]))[0])
        out.append((H.Hint(x=c.box.x, y=c.box.y, z=c.box.z, label=c.label, source="B", box=c.box), keep))
    return out


def collect_sequence(job: dict) -> dict:
    """One sequence (KITTI) or scene (nuScenes): per evaluated frame the missed and matched GT, the
    candidates of A and of B (every cluster configuration, temporal flag), DontCare flags."""
    cfg, seq, dataset = job["cfg"], job["seq"], job["dataset"]
    dets = job["detections"]
    sysc = cfg["system"]
    tracks = tracks_per_frame(dets, sysc["score_threshold"], sysc["tracker"])
    gp = H.GroundParams(**cfg["B_fixed"]["ground"])
    rules = H.SizeRules(**cfg["B_fixed"]["size_rules"])
    cluster_cfgs = [dict(zip(("eps_min", "eps_per_m", "min_samples"), v, strict=True)) for v in itertools.product(
        cfg["grid"]["B"]["eps_min"], cfg["grid"]["B"]["eps_per_m"], cfg["grid"]["B"]["min_samples"])]
    if job.get("only_clusters") is not None:
        cluster_cfgs = [c for c in cluster_cfgs if cluster_key(c) in job["only_clusters"]]

    if dataset == "kitti":
        root = KITTI_TRACKING_ROOT / "training"
        calib = Calibration.from_file(root / "calib" / f"{seq}.txt")
        labels = parse_tracking_labels(root / "label_02" / f"{seq}.txt")
        loader = SequenceLoader(KITTI_TRACKING_ROOT, "training", seq)
        n = len(loader)
        eval_frames = list(range(n))
        ids = loader.frame_ids                        # labels by frame number, not position (ADR 0043)
        gts, ignores = zip(*[load_frame_gt(labels.get(ids[i], []), calib) for i in range(n)], strict=True)
        view_tracks = [filter_to_camera_fov(t, calib) for t in tracks]
        view_mask = calib.in_image_fov
        dontcare = [[lab["bbox"] for lab in labels.get(ids[i], []) if lab["type"] == "DontCare"] for i in range(n)]
        load_points = lambda i: loader[i].points
    else:
        from detection.fov import AZIMUTH_THETA_DEG, azimuth_mask
        from experiments.run_e7_nuscenes_tracking import in_view, keyframe_gt
        variant = cfg["nuscenes"]["variant"]
        info = job["info"]
        eval_frames, gts, ignores = keyframe_gt(variant, seq, info, "front")
        view_tracks = [in_view(tracks[k], "front") for k in eval_frames]
        view_mask = lambda p: azimuth_mask(np.asarray(p)[:, :3], AZIMUTH_THETA_DEG)
        dontcare = [[] for _ in eval_frames]
        calib = None
        vel = NUSCENES_MINI_CONVERTED / variant / "training" / "velodyne" / seq
        load_points = lambda i: load_point_cloud(vel / f"{i:06d}.bin")
        n = info["n_frames"]

    per_frame_match, clear = system_and_missed(gts, ignores, view_tracks, cfg["match_iou"])

    # clusters on the evaluated frames and their neighbours (temporal consistency)
    need = sorted({u for t in eval_frames for u in (t - 1, t, t + 1) if 0 <= u < n})
    clusters, unfitted = {}, 0
    for i in need:
        clusters[i], fitted = frame_clusters(load_points(i), view_mask, gp, rules, cluster_cfgs,
                                             cfg["B_fixed"]["max_range_m"], seed=i)
        unfitted += 0 if fitted else 1
    radius = cfg["B_fixed"]["temporal_radius_m"]

    frames = []
    for k, t in enumerate(eval_frames):
        missed, matched = per_frame_match[k]
        system = view_tracks[k]
        missed_info = []
        if missed:
            pts_full = load_points(t)
            for g in missed:
                in_fov = bool(view_mask(np.array([g.center]))[0])
                missed_info.append({"box": g, "in_view": in_fov, "distance": distance(g),
                                    "n_points": int(H.points_in_box(pts_full, g).sum())})
        rec = {"seq": seq, "frame": t, "missed": missed_info, "matched": matched, "ignore": list(ignores[k]),
               "A": candidate_a(dets[t], system, sysc["score_threshold"], view_mask, cfg["A_fixed"]["max_bev_iou_with_system"]),
               "B": {}}
        for ck in clusters[t]:
            cl_t, obj = clusters[t][ck]
            window = [clusters[u][ck][0] if u in clusters else [] for u in (t - 1, t, t + 1) if 0 <= u < n]
            mid = 1 if t - 1 >= 0 else 0
            temporal = H.temporally_consistent(window, radius)[mid]
            hb = b_hints(cl_t, obj, system, cfg["B_fixed"]["max_fraction_in_system_box"], view_mask)
            rec["B"][ck] = [(h, keep, tf) for (h, keep), tf in zip(hb, temporal, strict=True) if keep]
        rec["dontcare"] = dontcare[k]
        rec["calib"] = calib
        frames.append(rec)
    return {"seq": seq, "frames": frames, "clear_mot": clear, "ground_unfitted": unfitted, "n_frames": n,
            "n_eval_frames": len(eval_frames)}


# --------------------------------------------------------------------------- evaluation

def in_dontcare(h: H.Hint, rec: dict) -> bool:
    if not rec["dontcare"] or rec["calib"] is None:
        return False
    uv, depth = rec["calib"].velo_to_image(np.array([[h.x, h.y, h.z]]))
    if depth[0] <= 0:
        return False
    u, v = uv[0]
    return any(b[0] <= u <= b[2] and b[1] <= v <= b[3] for b in rec["dontcare"])


def hints_for(rec: dict, c: dict) -> list[H.Hint]:
    a = [h for h in rec["A"] if h.score >= c["s_min"]] if "s_min" in c else []
    b = []
    if "cluster" in c:
        b = [h for h, _keep, tf in rec["B"][cluster_key(c["cluster"])] if tf or not c["temporal"]]
    if c["source"] == "A":
        return a
    if c["source"] == "B":
        return b
    return H.dedup_union(a, b)


def point_bin(n: int) -> str:
    for lo, hi, name in POINT_BINS:
        if n >= lo and (hi is None or n <= hi):
            return name
    raise ValueError(n)


def evaluate(frames: list[dict], c: dict, dist_bins: list) -> dict:
    tally = {"all": [0, 0]}
    for key in ("class", "distance", "points"):
        tally[key] = {}
    false_per_frame, n_hints, n_dontcare, class_agree, fit_ok, fit_n = [], 0, 0, 0, 0, 0
    near_matched = near_ignore = 0
    for rec in frames:
        missed = [m for m in rec["missed"] if m["in_view"]]
        hints = hints_for(rec, c)
        n_hints += len(hints)
        hits = H.match_hints(hints, [m["box"] for m in missed])
        hit_objs = {j: i for i, j in hits.items()}
        for j, m in enumerate(missed):
            g = m["box"]
            hit = j in hit_objs
            d = distance(g)
            dbin = next(bin_label(lo, hi) for lo, hi in itertools.pairwise(dist_bins) if in_bin(d, lo, hi))
            for key, val in (("class", g.label), ("distance", dbin), ("points", point_bin(m["n_points"]))):
                t = tally[key].setdefault(val, [0, 0])
                t[0] += 1
                t[1] += hit
            tally["all"][0] += 1
            tally["all"][1] += hit
            if hit:
                h = hints[hit_objs[j]]
                class_agree += h.label == g.label
                if h.source == "B" and h.box is not None:
                    fit_n += 1
                    fit_ok += iou_3d(h.box, g) >= DEFAULT_THRESHOLDS[g.label]["tau_fix"]
        n_false = 0
        for i, h in enumerate(hints):
            if i in hits:
                continue
            if in_dontcare(h, rec):
                n_dontcare += 1
                continue
            n_false += 1
            if any(H.bev_distance(h.x, h.y, g.x, g.y) <= H.TOLERANCE[g.label] for g in rec["matched"]):
                near_matched += 1
            elif any(H.bev_distance(h.x, h.y, g.x, g.y) <= H.TOLERANCE["Car"] for g in rec["ignore"]):
                near_ignore += 1
        false_per_frame.append(n_false)

    def cov(t):
        return {"missed": t[0], "hit": t[1], "coverage": t[1] / t[0] if t[0] else None}

    n_hit = tally["all"][1]
    return {"configuration": c, "name": config_name(c),
            "coverage": tally["all"][1] / tally["all"][0] if tally["all"][0] else None,
            "missed": tally["all"][0], "hit": n_hit,
            "by_class": {k: cov(v) for k, v in sorted(tally["class"].items())},
            "by_distance": {k: cov(v) for k, v in sorted(tally["distance"].items())},
            "by_points": {name: cov(tally["points"].get(name, [0, 0])) for _, _, name in POINT_BINS},
            "false_per_frame_mean": statistics.fmean(false_per_frame) if false_per_frame else None,
            "false_per_frame_median": statistics.median(false_per_frame) if false_per_frame else None,
            "false_total": sum(false_per_frame), "frames": len(false_per_frame), "hints_total": n_hints,
            "not_counted_in_dontcare": n_dontcare,
            "false_near_matched_gt": near_matched, "false_near_ignore_class": near_ignore,
            "hit_class_agrees": class_agree / n_hit if n_hit else None,
            "B_fit_iou_ge_tau_fix": ({"n_hit_by_B": fit_n, "ok": fit_ok, "fraction": fit_ok / fit_n if fit_n else None}
                                     if c["source"] in ("B", "AB") else None)}


def select(rows: list[dict], budget: float) -> dict | None:
    """Largest coverage with mean false hints per frame <= budget; ties: fewer false hints, then the
    more conservative configuration (config_order)."""
    ok = [r for r in rows if r["false_per_frame_mean"] is not None and r["false_per_frame_mean"] <= budget]
    if not ok:
        return None
    return min(ok, key=lambda r: (-(r["coverage"] or 0.0), r["false_per_frame_mean"], config_order(r["configuration"])))


def pareto(rows: list[dict]) -> list[str]:
    front, best = [], -1.0
    for r in sorted(rows, key=lambda r: (r["false_per_frame_mean"], -(r["coverage"] or 0.0))):
        if (r["coverage"] or 0.0) > best:
            front.append(r["name"])
            best = r["coverage"] or 0.0
    return front


# --------------------------------------------------------------------------- runs

def kitti_jobs(cfg: dict, seqs: list[str], only_clusters=None) -> list[dict]:
    """Detections (score >= 0.1) from the cache of cfg["cache_experiment"], as E3 (variants.load_cached)."""
    detections, _resolved = load_cached(cfg, seqs)
    return [{"cfg": cfg, "seq": s, "dataset": "kitti", "detections": detections[s], "only_clusters": only_clusters}
            for s in seqs]


def run_jobs(jobs: list[dict], workers: int) -> list[dict]:
    with ProcessPoolExecutor(max_workers=workers) as ex:
        out = list(ex.map(collect_sequence, jobs))
    for o in out:
        print(f"  {o['seq']}: {o['n_eval_frames']} frames, missed {sum(len(f['missed']) for f in o['frames'])}, "
              f"ground not fitted {o['ground_unfitted']}", flush=True)
    return out


def check_missed_against(collected: list[dict], reference_run: str | None) -> dict:
    total = sum(o["clear_mot"]["false_negatives"] for o in collected)
    rec = {"missed_total_clear_mot": total,
           "missed_in_view": sum(1 for o in collected for f in o["frames"] for m in f["missed"] if m["in_view"])}
    if reference_run:
        p = next(RESULTS_ROOT.rglob(f"{reference_run}.json"), None)
        ref = json.loads(p.read_text())["metrics"]["pooled_tracking"]["false_negatives"] if p else None
        rec.update({"reference_run": reference_run, "reference_false_negatives": ref, "equal": ref == total})
    return rec


def main() -> None:
    parser = base_parser(__doc__)
    parser.add_argument("--final", action="store_true", help="test split, once, with the frozen plan")
    parser.add_argument("--frozen-from", default=None, help="dev selection run id the plan comes from")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    mode = cfg.get("mode", "dev")
    dist_bins = cfg["distance_bins"]
    workers = cfg.get("workers", 4)

    if mode == "nuscenes":
        return run_nuscenes(cfg, dist_bins, workers)

    part = cfg["sequences"].partition(":")[2]
    access = check_split_access(part, final=args.final, frozen_from=args.frozen_from)
    seqs = resolve_sequences(cfg["sequences"])
    m = cfg["models"][cfg["model"]]
    if part == "dev":
        configs = grid_configs(cfg["grid"])
    else:
        configs = {"chosen": [cfg["chosen"]["configuration"]]}
    only = sorted({cluster_key(c["cluster"]) for cs in configs.values() for c in cs if "cluster" in c})
    run = start_run("E10", cfg, seed=cfg["seed"], tag=f"e10_hints_{part}", dataset="kitti_tracking",
                    split=access["split"], model=cfg["model"], weights=PROJECT_ROOT / m["weights"], detector_fov="camera")
    log_start(run)
    collected = run_jobs(kitti_jobs(cfg, seqs, only_clusters=only), workers)
    frames = [f for o in collected for f in o["frames"]]
    check = check_missed_against(collected, cfg.get("reference_e3_run") if part == "dev" else None)
    print(f"missed objects: {check}", flush=True)

    results = {src: [evaluate(frames, c, dist_bins) for c in cs] for src, cs in configs.items()}
    metrics = {"split_access": {**access, "purpose": "E10 hints", "tuned": part == "dev"}, "sequences": seqs,
               "frames": len(frames), "missed_check": check,
               "ground_not_fitted_frames": sum(o["ground_unfitted"] for o in collected),
               "clear_mot_system": {o["seq"]: o["clear_mot"] for o in collected}, "results": results}
    if part == "dev":
        sel = {}
        for src in SOURCES:
            rows = results[src]
            sel[src] = {f"budget_{b:g}": (select(rows, b) or {}).get("name") for b in cfg["selection"]["budgets"]}
            sel[src]["pareto"] = pareto(rows)
        main_b = cfg["selection"]["main_budget"]
        chosen = {src: select(results[src], main_b) for src in SOURCES}
        ranked = sorted((r for r in chosen.values() if r), key=lambda r: (-(r["coverage"] or 0.0), r["false_per_frame_mean"]))
        metrics["selection"] = {"rule": cfg["selection"]["rule"], "per_source": sel,
                                "chosen_at_main_budget": {s: (r["name"] if r else None) for s, r in chosen.items()},
                                "best_source": ranked[0]["configuration"]["source"] if ranked else None,
                                "best": ranked[0] if ranked else None}
        for src in SOURCES:
            r = chosen[src]
            print(f"  {src:3s} budget {main_b:g}: " + (f"{r['name']} coverage {r['coverage']:.4f} false/frame "
                  f"{r['false_per_frame_mean']:.3f} (median {r['false_per_frame_median']:g})" if r else "none"), flush=True)
    path = finish_run(run, metrics=metrics, notes=f"E10 hints on {part}, ADR 0039")
    print(f"result: {path}")


def run_nuscenes(cfg: dict, dist_bins: list, workers: int) -> None:
    from detection.fov import describe
    from experiments.run_e6_nuscenes_detection import scene_info

    ns = cfg["nuscenes"]
    infos = scene_info(ns["variant"])
    scenes = sorted(infos)
    resolved = describe("azimuth")
    configs = cfg["chosen_per_source"]
    only = sorted({cluster_key(c["cluster"]) for c in configs.values() if c and "cluster" in c})
    run = start_run("E10", cfg, seed=cfg["seed"], tag="e10_hints_nuscenes", dataset="nuscenes_mini",
                    split="all 10 scenes (descriptive, frozen parameters)", model="+".join(ns["models"]), detector_fov="azimuth")
    log_start(run)
    out = {}
    for name in ns["models"]:
        m = ns["model_specs"][name]
        meta = cache_meta(PROJECT_ROOT / m["cfg"], PROJECT_ROOT / m["weights"], resolved, split=f"nuscenes_mini_{ns['variant']}")
        jobs = []
        for s in scenes:
            d, _u, reasons = load_cached_detections(detection_cache(m["cache_experiment"], f"{name}/{ns['variant']}", resolved, s),
                                                    meta, infos[s]["n_frames"])
            if d is None:
                raise SystemExit(f"{name} {s}: no cached detections {reasons}")
            jobs.append({"cfg": cfg, "seq": s, "dataset": "nuscenes", "detections": d, "info": infos[s], "only_clusters": only})
        collected = run_jobs(jobs, workers)
        frames = [f for o in collected for f in o["frames"]]
        out[name] = {"keyframes": len(frames),
                     "missed_in_view": sum(1 for f in frames for m_ in f["missed"] if m_["in_view"]),
                     "clear_mot_system": {o["seq"]: o["clear_mot"] for o in collected},
                     "results": {src: evaluate(frames, c, dist_bins) for src, c in configs.items() if c}}
        for src, r in out[name]["results"].items():
            print(f"  {name:14s} {src:3s} {r['name']}: coverage {r['coverage']:.4f} false/keyframe "
                  f"{r['false_per_frame_mean']:.3f}", flush=True)
    path = finish_run(run, metrics={"note": ns["note"], "results": out}, notes="E10 hints on nuScenes mini, descriptive")
    print(f"result: {path}")


def write_plan(dev_result: Path, template: Path, out: Path) -> None:
    """Frozen test plan from a dev selection result (called by hand after the dev report)."""
    res = json.loads(dev_result.read_text())
    sel = res["metrics"]["selection"]
    plan = yaml.safe_load(template.read_text(encoding="utf-8"))
    plan["chosen"] = {"source": sel["best_source"], "configuration": sel["best"]["configuration"], "name": sel["best"]["name"]}
    byname = {r["name"]: r["configuration"] for rows in res["metrics"]["results"].values() for r in rows}
    plan["chosen_per_source"] = {s: byname.get(n) for s, n in sel["chosen_at_main_budget"].items()}
    plan["frozen_from"] = res["run_id"]
    out.write_text(yaml.safe_dump(plan, sort_keys=False, allow_unicode=True), encoding="utf-8")


if __name__ == "__main__":
    main()
