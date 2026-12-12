"""Check of the application's hints against E10 (docs/adr/0041, section "Check against E10").

KITTI dev sequence 0001, model pointpillars_clean (= clean_666, the E10 system), threshold 0.6,
tracker defaults (min_hits 3, max_age 5 = E10 configuration (a)), camera crop.

1. The application's hint function (pipeline.detect_track: tracker on the detections >= 0.6, then
   verification.hints.hint_candidates in the run's view) applied to the E1 cached detections of 0001
   gives exactly the E10 hints of 0001 (experiments.run_e10_hints.candidate_a, filtered at s_min 0.4):
   same frames, classes, boxes, scores.
2. The end-to-end detection job (infra.tasks detect_track, thread mode, network at hint_min_score 0.4,
   in a fresh process, its cache in a temporary folder) gives the same hints as (1): same count,
   frames and classes, boxes and scores within 1e-4.

    python -m scripts.check_hints_e10 --out results/ADR0041/check_e10.json \
           [--e1-cache <results root of the experiments>/E1/cache/clean_666/fov_camera/0001.json]

The E1 cache file is read only if its metadata equals that of this repository's model files and the
crop (experiments.lib.tracking_eval.load_cached_detections with cache_meta), as E3 and E10 read it.

Part 2 runs the network on the GPU (443 frames): start it only when no other GPU job runs.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEQ = "0001"
MODEL = "pointpillars_clean"
THRESHOLD = 0.6
S_MIN = 0.4
TOL = 1e-4
FIELDS = ("x", "y", "z", "dx", "dy", "dz", "heading")


def _row(box: dict, score: float) -> dict:
    return {"label": box["label"], **{k: float(box[k]) for k in FIELDS}, "score": float(score)}


def part1(e1_cache: Path | None) -> dict:
    """E10 reference and the application's function on the E1 cached detections."""
    from detection.fov import sequence_mode
    from evaluation.ground_truth import filter_to_camera_fov
    from experiments.lib.config import load_config
    from experiments.lib.tracking_eval import (
        cache_meta,
        detection_cache,
        load_cached_detections,
    )
    from experiments.lib.variants import tracks_per_frame
    from experiments.run_e10_hints import candidate_a
    from ingestion.calibration import Calibration
    from ingestion.sequence import SequenceLoader
    from pipeline.detect_track import _view_of
    from tracking.tracker import Tracker
    from verification.hints import MAX_BEV_IOU_WITH_SYSTEM, hint_candidates

    cfg = load_config(ROOT / "experiments/configs/E10_hints.yaml")
    assert cfg["system"] == {"score_threshold": THRESHOLD, "tracker": {"min_hits": 3, "max_age": 5}}, cfg["system"]
    assert cfg["A_fixed"]["max_bev_iou_with_system"] == MAX_BEV_IOU_WITH_SYSTEM
    loader = SequenceLoader(ROOT / "data/raw", "training", SEQ)
    n = len(loader)
    crop = sequence_mode(loader, cfg["detector_fov"])           # as experiments.lib.variants.load_cached
    model = cfg["models"][cfg["model"]]
    path = e1_cache or detection_cache(cfg["cache_experiment"], cfg["model"], crop, SEQ)
    dets, used, reasons = load_cached_detections(path, cache_meta(ROOT / model["cfg"], ROOT / model["weights"], crop), n)
    if dets is None:
        raise SystemExit(f"{path}: no cached detections with these settings {reasons}")

    # E10, as collect_sequence: tracker (a), its output in the camera FOV, candidate_a, then s >= s_min
    calib = Calibration.from_file(ROOT / "data/raw/training/calib" / f"{SEQ}.txt")
    tracks = tracks_per_frame(dets, THRESHOLD, cfg["system"]["tracker"])
    e10 = []
    for t in range(n):
        system = filter_to_camera_fov(tracks[t], calib)
        hs = [h for h in candidate_a(dets[t], system, THRESHOLD, calib.in_image_fov, MAX_BEV_IOU_WITH_SYSTEM)
              if h.score >= S_MIN]
        e10.append(sorted((_row(asdict(h.box), h.score) for h in hs), key=lambda r: -r["score"]))

    # the application: track_sequence's split and filter on the same detections
    view = _view_of(loader, range(n), "auto")
    tracker = Tracker()
    app = []
    for t in range(n):
        tracked = tracker.update([d for d in dets[t] if d.score >= THRESHOLD])
        app.append([_row(asdict(h), h.score) for h in hint_candidates(dets[t], tracked, THRESHOLD, S_MIN, view)])

    diff = [t for t in range(n) if app[t] != e10[t]]
    return {"frames": n, "resolved_crop": crop, "e1_cache_file": f"E1/cache/{cfg['model']}/{Path(used).parent.name}/{Path(used).name}",
            "detections_cached": sum(map(len, dets)), "hints_e10": sum(map(len, e10)),
            "hints_app": sum(map(len, app)), "frames_with_hints": sum(1 for f in app if f),
            "frames_different": diff, "identical": not diff, "per_frame": [len(f) for f in app],
            "by_class": _by_class(app)}, app


def _by_class(frames: list[list[dict]]) -> dict:
    out: dict[str, int] = {}
    for f in frames:
        for r in f:
            out[r["label"]] = out.get(r["label"], 0) + 1
    return dict(sorted(out.items()))


def part2_child(results_dir: str, out: str, benchmark: bool) -> None:
    """In a fresh process: the detect_track job of 0001 with pointpillars_clean (hints on). The
    application leaves cuDNN at PyTorch's defaults; `benchmark` sets cudnn.benchmark as the experiment
    runs did (experiments.lib.seeds, E1 / E4), for the diagnosis only."""
    import torch

    if benchmark:
        torch.backends.cudnn.benchmark = True
    os.environ["LAL_RESULTS_DIR"] = results_dir
    os.environ["LAL_HINTS_ENABLED"] = "true"
    os.environ["LAL_WORKER_DETECTOR_FACTORY"] = "detection.detector:Detector"
    from infra.jobs import ThreadTaskQueue
    from infra.tasks import detect_track_payload
    from pipeline.session_builder import make_args

    t0 = time.perf_counter()
    q = ThreadTaskQueue(background=False)
    st = q.status(q.submit("detect_track", detect_track_payload(make_args(
        data_root=str(ROOT / "data/raw"), split="training", sequence=SEQ, model=MODEL))))
    assert st.state == "done", st.message
    data = json.loads((Path(results_dir) / st.result["hints_key"]).read_text())
    Path(out).write_text(json.dumps({"seconds": time.perf_counter() - t0, "hints_key": st.result["hints_key"],
                                     "cudnn": {"benchmark": bool(torch.backends.cudnn.benchmark),
                                               "deterministic": bool(torch.backends.cudnn.deterministic)},
                                     "meta": data["meta"], "start": data["start"], "stop": data["stop"],
                                     "frames": [[_row(h["box"], h["score"]) for h in f] for f in data["frames"]]}))


def part2(app: list[list[dict]], benchmark: bool) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "job.json"
        r = subprocess.run([sys.executable, "-m", "scripts.check_hints_e10", "--child", str(Path(tmp) / "results"),
                            str(out), str(int(benchmark))], cwd=ROOT, check=False, capture_output=True, text=True, timeout=3600)
        if r.returncode != 0:
            raise SystemExit(f"the detection job failed (exit {r.returncode}):\n{r.stderr[-3000:]}")
        job = json.loads(out.read_text())
    frames = job["frames"]
    assert (job["start"], job["stop"]) == (0, len(app))
    count_diff, class_diff, max_box, max_score = [], [], 0.0, 0.0
    for t, (a, b) in enumerate(zip(app, frames)):
        if len(a) != len(b):
            count_diff.append(t)
            continue
        # pair by nearest box (the order by score may swap nearly equal scores between processes)
        rest = list(b)
        for x in a:
            y = min(rest, key=lambda r: max(abs(x[k] - r[k]) for k in FIELDS))
            rest.remove(y)
            if x["label"] != y["label"]:
                class_diff.append(t)
            max_box = max(max_box, max(abs(x[k] - y[k]) for k in FIELDS))
            max_score = max(max_score, abs(x["score"] - y["score"]))
    ok = not count_diff and not class_diff and max_box <= TOL and max_score <= TOL
    return {"hints_job": sum(map(len, frames)), "frames_count_different": count_diff,
            "frames_class_different": sorted(set(class_diff)), "max_abs_box_difference": max_box,
            "max_abs_score_difference": max_score, "tolerance": TOL, "within_tolerance": ok,
            "job_seconds": round(job["seconds"], 1), "hints_key": job["hints_key"], "cudnn": job["cudnn"],
            "job_meta": {k: v for k, v in job["meta"].items() if k != "git_commit"}}


def main() -> None:
    if len(sys.argv) == 5 and sys.argv[1] == "--child":
        part2_child(sys.argv[2], sys.argv[3], sys.argv[4] == "1")
        return
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--e1-cache", type=Path, default=None, help="the E1 cache file of 0001 (default: this repo's results)")
    args = p.parse_args()
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=False, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, check=False,
                                capture_output=True, text=True).stdout.strip())
    p1, app = part1(args.e1_cache)
    print(f"part 1: {p1['hints_app']} hints (E10 {p1['hints_e10']}), identical: {p1['identical']}")
    p2 = part2(app, benchmark=False)            # the application as it runs
    p2b = part2(app, benchmark=True)            # diagnosis: cuDNN as in the experiment runs
    for tag, r in (("part 2", p2), ("part 2, cudnn.benchmark", p2b)):
        print(f"{tag}: {r['hints_job']} hints, within {TOL}: {r['within_tolerance']} (frames with another count "
              f"{r['frames_count_different']}, box {r['max_abs_box_difference']:.2e}, score {r['max_abs_score_difference']:.2e})")
    res = {"check": "ADR 0041 hints against E10", "sequence": f"training/{SEQ}", "split": "dev", "model": MODEL,
           "threshold": THRESHOLD, "hint_min_score": S_MIN, "tracker": {"min_hits": 3, "max_age": 5},
           "git_commit": git, "git_dirty": dirty, "part1_e1_cache": p1, "part2_detection_job": p2,
           "part2_diagnosis_cudnn_benchmark": p2b,
           "passed": p1["identical"] and p2["within_tolerance"]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2) + "\n")
    print(f"written {args.out}; passed: {res['passed']}")
    sys.exit(0 if res["passed"] else 1)


if __name__ == "__main__":
    main()
