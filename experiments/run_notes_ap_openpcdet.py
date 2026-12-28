"""Note: the repo's AP40 (evaluation/) vs OpenPCDet's KITTI evaluator (eval.py), clean_666, KITTI val,
without difficulty levels. CPU only, on the cached E1 predictions (no detector run).

OpenPCDet's eval.py has no "no difficulty" mode: clean_data() drops GT and detections by the KITTI
limits on occlusion, truncation and 2D box height (Easy / Moderate / Hard). Its code stays
unchanged; the limits are switched off through its input instead: every GT gets occluded = 0,
truncated = 0, and every GT and detection a 2D box 1000 px high (top kept). Then all three
difficulties keep every object (checked: Easy = Moderate = Hard). The 2D box enters the 3D and BEV
metrics nowhere else (DontCare boxes are used only for the 2D bbox metric, `metric == 0`), so the
3D / BEV numbers are those of eval.py's matching and R40 on all objects.

The repo side (experiments/lib/repo_eval.py, which calls evaluation/detection_metrics.py) is run as
  * repo_default: what the application reports (ignore classes Van/Truck/Tram/Person_sitting/Misc at
    IoU 0.3, camera-FOV filter on detections);
  * aligned: OpenPCDet's rules without difficulty (Van ignored for Car, Person_sitting for
    Pedestrian, at the class IoU threshold; no FOV filter);
  * aligned_kitti_sampling: aligned matching, but OpenPCDet's 41-threshold recall sampling.

    python -m experiments.run_notes_ap_openpcdet [--cache <val_camera.pkl>] [--out results/notes/ap_openpcdet_crosscheck.json]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import pickle
import subprocess
import time
from pathlib import Path

import numpy as np

from experiments.lib import kitti_eval as ke
from experiments.lib import repo_eval as re_
from experiments.lib.paths import PROJECT_ROOT
from experiments.run_metric_crosscheck import build_val_frames

DEFAULT_CACHE = PROJECT_ROOT.parent / "LiDAR-AutoLabeler-exp" / "results" / "E1" / "cache" / "clean_666" / "val_camera.pkl"
DEFAULT_OUT = PROJECT_ROOT / "results" / "notes" / "ap_openpcdet_crosscheck.json"
E1_RESULT = "results/E1/20261205-160657_detection_val_clean_666_d23a49.json"
ALIGNED = {"ignore": "kitti", "ignore_iou": "class", "fov_filter": False, "dontcare_2d": None, "difficulty": None}
TALL = 1000.0


def without_difficulty(annos: list[dict], gt: bool) -> list[dict]:
    out = []
    for a in annos:
        a = {k: np.copy(v) if isinstance(v, np.ndarray) else v for k, v in a.items()}
        if len(a["bbox"]):
            a["bbox"] = a["bbox"].astype(np.float64)
            a["bbox"][:, 3] = a["bbox"][:, 1] + TALL
        if gt:
            a["occluded"] = np.zeros_like(a["occluded"])
            a["truncated"] = np.zeros_like(a["truncated"])
        out.append(a)
    return out


def git_commit() -> str:
    r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True)
    return r.stdout.strip()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()
    t0 = time.perf_counter()
    cached = pickle.loads(args.cache.read_bytes())
    infos = ke.load_infos("val")
    gt_annos, det_annos = ke.align_to_infos(cached["annos"], infos)
    print(f"{len(det_annos)} frames from {args.cache.name}")

    _, official = ke.official_eval(gt_annos, det_annos)
    _, flat = ke.official_eval(without_difficulty(gt_annos, gt=True), without_difficulty(det_annos, gt=False))
    flat_table = ke.r40_table(flat)
    equal = all(len({round(v, 9) for v in flat_table[c][m].values()}) == 1 for c in ke.CLASSES for m in ("3d", "bev"))
    openpcdet = {c: {m: flat_table[c][m]["easy"] for m in ("3d", "bev")} for c in ke.CLASSES}
    print("OpenPCDet without difficulty:", openpcdet, "easy = moderate = hard:", equal)

    frames = build_val_frames(infos, det_annos)
    eval_mod = ke.load_eval_module()
    repo: dict = {"repo_default": {}, "aligned": {}, "aligned_kitti_sampling": {}}
    num_gt: dict = {}
    for kind in ("3d", "bev"):
        d = re_.evaluate(frames, {**re_.REPO_DEFAULT, "iou": kind})
        evs: dict = {}
        a = re_.evaluate(frames, {**ALIGNED, "iou": kind}, evaluators=evs)
        for c in ke.CLASSES:
            repo["repo_default"].setdefault(c, {})[kind] = 100 * d[c]["AP40"]
            repo["aligned"].setdefault(c, {})[kind] = 100 * a[c]["AP40"]
            repo["aligned_kitti_sampling"].setdefault(c, {})[kind] = 100 * re_.kitti_sampled_ap(
                evs[c], c, eval_mod.get_thresholds)
            num_gt[c] = int(a[c]["num_gt"])
    n_labels = {c: int(sum((g["name"] == c).sum() for g in gt_annos)) for c in ke.CLASSES}

    diffs = {}
    for variant, table in repo.items():
        rows = [(c, m, table[c][m] - openpcdet[c][m]) for c in ke.CLASSES for m in ("3d", "bev")]
        c, m, worst = max(rows, key=lambda r: abs(r[2]))
        diffs[variant] = {"per_class_pp": {f"{c}/{m}": v for c, m, v in rows},
                          "max_abs_pp": abs(worst), "max_at": f"{c}/{m}"}
        print(f"{variant}: max |diff| {abs(worst):.2f} pp at {c} {m}")

    out = {
        "note": "repo AP40 vs OpenPCDet eval.py R40, clean_666, KITTI object val, no difficulty filtering",
        "created": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "predictions": {"cache": str(args.cache), "meta": cached["meta"], "frames": len(det_annos),
                        "same_predictions_as": E1_RESULT},
        "method": {
            "openpcdet": "eval.py unchanged (rotate_iou CPU stand-in, experiments/lib/kitti_eval.py); input: "
                         "GT occluded=0, truncated=0, GT and detection 2D box height set to 1000 px",
            "openpcdet_difficulties_equal": equal,
            "repo_variants": {"repo_default": re_.REPO_DEFAULT, "aligned": ALIGNED,
                              "aligned_kitti_sampling": "aligned, AP with eval.py get_thresholds (41 points)"},
        },
        "num_gt": {"repo_aligned": num_gt, "labels_in_val": n_labels},
        "openpcdet_no_difficulty_R40": openpcdet,
        "openpcdet_with_difficulty_R40": ke.r40_table(official),
        "repo_AP40": repo,
        "repo_minus_openpcdet": diffs,
        "seconds": time.perf_counter() - t0,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"result: {args.out}")


if __name__ == "__main__":
    main()
