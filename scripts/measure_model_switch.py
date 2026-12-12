"""Time the model switches of a GPU worker (docs/adr/0040): in one process, through
infra.worker_detector.use_detector, every registry model after another; per switch the release of
the old model, the build + checkpoint of the new one, its first inference (CUDA kernels) and the
later inference time on KITTI tracking 0000 frames.

    python -m scripts.measure_model_switch --out results/ADR0040/switch_time.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

ORDER = ["pointpillars", "pointpillars_clean", "second", "pv_rcnn", "voxel_rcnn_car", "pointpillars_nuscenes",
         "pointpillars", "pv_rcnn", "pointpillars", "voxel_rcnn_car", "second", "pointpillars_nuscenes"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--frames", type=int, default=5)
    args = p.parse_args()
    os.environ["LAL_WORKER_DETECTOR_FACTORY"] = "detection.detector:Detector"
    t0 = time.perf_counter()
    import torch

    from infra import worker_detector as wd
    from ingestion.sequence import SequenceLoader

    imports = time.perf_counter() - t0
    seq = SequenceLoader(Path("data/raw"), "training", "0000")
    frames = [seq[i] for i in range(args.frames)]
    rows = []
    for m in ORDER:
        t = time.perf_counter()
        with wd.use_detector(m, "auto") as det:
            ready = time.perf_counter()
            det.predict(frames[0])
            torch.cuda.synchronize()
            first = time.perf_counter()
            for f in frames[1:]:
                det.predict(f)
            torch.cuda.synchronize()
            later = (time.perf_counter() - first) / (len(frames) - 1)
        sw = wd.SWITCHES[-1]
        rows.append({"model": m, "from": sw["from"], "release_s": sw["release_seconds"], "load_s": sw["load_seconds"],
                     "first_inference_s": round(first - ready, 3), "later_s_per_frame": round(later, 4),
                     "switch_total_s": round(first - t, 3),
                     "allocated_mib": round(torch.cuda.memory_allocated() / 2**20)})
    commit = subprocess.run(["git", "rev-parse", "HEAD"], check=False, capture_output=True, text=True).stdout.strip()
    out = {"what": "in-process model switches through infra.worker_detector.use_detector (ADR 0040)",
           "code": commit, "dirty": bool(subprocess.run(["git", "status", "--porcelain", "--", "detection", "infra"], check=False,
                                                          capture_output=True, text=True).stdout.strip()),
           "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "imports_s": round(imports, 2),
           "frames": f"KITTI tracking training 0000, frames 0..{args.frames - 1}", "rows": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
