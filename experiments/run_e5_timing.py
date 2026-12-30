"""E5 end-to-end performance: time per frame of reading, detection, tracking and export, per-sequence
totals, cold vs warm start.

    python -m experiments.run_e5_timing --config experiments/configs/E5_timing.yaml

Warm: one process; the detector is built once; the first `warmup_frames` frames of the run are
timed but reported apart (they include CUDA kernel selection), the rest are the warm statistics
(median, IQR, p90, n). Per frame: read (SequenceLoader, the .bin from disk), detect
(Detector.predict incl. the FOV crop, followed by torch.cuda.synchronize), track (Tracker.update on
detections >= threshold), export (export.formats.to_kitti + kitti_line for every tracked box, the
code of the KITTI tracking export, without writing a file). Per-sequence totals of each step.
Cold: `cold_repeats` fresh processes (`--cold-probe`), each timing the imports (torch, pcdet),
building the Detector (config + checkpoint to GPU) and the first frame. Peak GPU memory
(torch.cuda.max_memory_allocated) of the warm run. Nothing is cached: detection is the thing timed.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time

from experiments.lib.config import base_parser, load_config
from experiments.lib.paths import KITTI_TRACKING_ROOT, PROJECT_ROOT
from experiments.lib.results_io import finish_run, log_start, start_run
from experiments.run_e1_tracking import time_stats
from experiments.run_model_tracking_eval import resolve_sequences

STEPS = ("read", "detect", "track", "export")


def cold_probe(cfg: dict, seq: str) -> dict:
    """Run in a fresh process: imports, detector construction, first frame."""
    t0 = time.perf_counter()
    import torch

    from detection.detector import Detector
    from ingestion.sequence import SequenceLoader
    t_import = time.perf_counter() - t0
    model = cfg["models"][cfg["model"]]
    t1 = time.perf_counter()
    det = Detector(cfg_file=PROJECT_ROOT / model["cfg"], checkpoint=PROJECT_ROOT / model["weights"],
                   score_threshold=cfg["raw_threshold"], fov=cfg["detector_fov"])
    torch.cuda.synchronize()
    t_build = time.perf_counter() - t1
    frame = SequenceLoader(KITTI_TRACKING_ROOT, "training", seq)[0]
    t2 = time.perf_counter()
    det.predict(frame)
    torch.cuda.synchronize()
    t_first = time.perf_counter() - t2
    t3 = time.perf_counter()
    det.predict(frame)
    torch.cuda.synchronize()
    t_second = time.perf_counter() - t3
    return {"import_s": t_import, "build_detector_s": t_build, "first_frame_s": t_first, "second_frame_s": t_second,
            "total_to_first_result_s": t_import + t_build + t_first}


def warm_run(cfg: dict, seqs: list[str]) -> tuple[dict, dict]:
    import torch

    from detection.detector import Detector
    from export.formats import kitti_line, to_kitti
    from ingestion.calibration import Calibration
    from ingestion.sequence import SequenceLoader
    from tracking.tracker import Tracker

    model = cfg["models"][cfg["model"]]
    det = Detector(cfg_file=PROJECT_ROOT / model["cfg"], checkpoint=PROJECT_ROOT / model["weights"],
                   score_threshold=cfg["raw_threshold"], fov=cfg["detector_fov"])
    torch.cuda.reset_peak_memory_stats()
    times = {s: {k: [] for k in STEPS} for s in seqs}
    counts = {s: {"frames": 0, "points_mean": 0.0, "detections": 0, "tracked": 0} for s in seqs}
    for s in seqs:
        loader = SequenceLoader(KITTI_TRACKING_ROOT, "training", s)
        calib = Calibration.from_file(KITTI_TRACKING_ROOT / "training" / "calib" / f"{s}.txt")
        tracker, npts = Tracker(**cfg.get("tracker", {})), 0
        for i in range(len(loader)):
            t0 = time.perf_counter()
            frame = loader[i]
            t1 = time.perf_counter()
            boxes = det.predict(frame)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            tracked = tracker.update([b for b in boxes if b.score >= cfg["threshold"]])
            t3 = time.perf_counter()
            lines = [kitti_line(i, b.track_id, b, to_kitti(b, calib)) for b in tracked]
            t4 = time.perf_counter()
            for k, v in zip(STEPS, (t1 - t0, t2 - t1, t3 - t2, t4 - t3), strict=True):
                times[s][k].append(v)
            npts += len(frame.points)
            counts[s]["detections"] += len(boxes)
            counts[s]["tracked"] += len(lines)
        counts[s]["frames"] = len(loader)
        counts[s]["points_mean"] = npts / max(len(loader), 1)
        print(f"  {s}: {len(loader)} frames, detect median {time_stats(times[s]['detect'])['median_ms']:.1f} ms")
    peak = torch.cuda.max_memory_allocated() / 2**20
    return times, {"counts": counts, "peak_gpu_memory_allocated_mib": peak,
                   "peak_gpu_memory_reserved_mib": torch.cuda.max_memory_reserved() / 2**20}


def main() -> None:
    parser = base_parser(__doc__)
    parser.add_argument("--cold-probe", default=None, help="internal: one cold start on this sequence, in a fresh process")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    if args.cold_probe:
        print("COLD " + json.dumps(cold_probe(cfg, args.cold_probe)))
        return
    seqs = resolve_sequences(cfg["sequences"])
    model = cfg["models"][cfg["model"]]
    run = start_run("E5", cfg, seed=cfg["seed"], tag=f"timing_{cfg['model']}", dataset="kitti_tracking",
                    split=cfg["sequences"].partition(":")[2] or "custom", model=cfg["model"],
                    weights=PROJECT_ROOT / model["weights"], detector_fov=cfg["detector_fov"])
    print(f"start: {log_start(run)}")

    cold = []
    for k in range(cfg["cold_repeats"]):
        cmd = [sys.executable, "-m", "experiments.run_e5_timing", "--config", args.config, "--cold-probe", seqs[0]]
        if args.overrides:
            cmd += ["--set", *args.overrides]
        out = subprocess.run(cmd, capture_output=True, text=True, cwd=PROJECT_ROOT, check=False)
        line = next((ln for ln in out.stdout.splitlines() if ln.startswith("COLD ")), None)
        if out.returncode != 0 or line is None:
            raise SystemExit(f"cold probe {k} failed (exit {out.returncode}): {out.stderr[-2000:]}")
        cold.append(json.loads(line[5:]))
        print(f"  cold {k}: " + ", ".join(f"{a} {b:.2f} s" for a, b in cold[-1].items()))

    times, extra = warm_run(cfg, seqs)
    w = cfg["warmup_frames"]
    first = seqs[0]
    warmup = {k: times[first][k][:w] for k in STEPS}
    warm = {k: [t for s in seqs for t in (times[s][k][w:] if s == first else times[s][k])] for k in STEPS}
    per_seq = {s: {"totals_s": {k: sum(times[s][k]) for k in STEPS}, "per_frame": {k: time_stats(times[s][k]) for k in STEPS},
                   **extra["counts"][s]} for s in seqs}
    total_frame = [sum(x) for x in zip(*(warm[k] for k in STEPS), strict=True)]
    metrics = {
        "sequences": seqs,
        "warm_per_frame": {**{k: time_stats(warm[k]) for k in STEPS}, "all_steps": time_stats(total_frame)},
        "warmup_frames": {k: [1000 * t for t in warmup[k]] for k in STEPS},
        "cold_start": {"repeats": cold,
                       "median": {k: sorted(c[k] for c in cold)[len(cold) // 2] for k in cold[0]}},
        "per_sequence": per_seq,
        "peak_gpu_memory_allocated_mib": extra["peak_gpu_memory_allocated_mib"],
        "peak_gpu_memory_reserved_mib": extra["peak_gpu_memory_reserved_mib"],
    }
    path = finish_run(run, metrics=metrics, timing={"total_s": sum(sum(times[s][k]) for s in seqs for k in STEPS)},
                      notes="warm statistics exclude the first warmup_frames frames of the first sequence")
    m = metrics["warm_per_frame"]
    print("warm median ms/frame: " + ", ".join(f"{k} {m[k]['median_ms']:.2f}" for k in (*STEPS, "all_steps")))
    print(f"cold median: {metrics['cold_start']['median']}")
    print(f"result: {path}")


if __name__ == "__main__":
    main()
