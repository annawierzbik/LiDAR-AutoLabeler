"""Write the reference detections of the GPU test `test_detector_registry.py::test_clean_reference`
(ADR 0040): clean PointPillars (clean_666) on a few KITTI tracking frames, score >= 0.1, camera crop.
Recorded once with the detector code from before the ADR 0040 fix, so the test shows that the fix
(own config per detector, strict loading) does not change the detections.

    python -m tests.test_detection.record_reference
"""
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).with_name("data") / "clean666_reference.json"
CFG = ROOT / "OpenPCDet/tools/cfgs/kitti_models_clean/pointpillar_train_clean.yaml"
CKPT = ROOT / "OpenPCDet/output/kitti_models_clean/pointpillar_train_clean/seed666/pointpillar_train_clean_seed666.pth"
SEQUENCE, FRAMES, THRESHOLD = "0001", [0, 100, 200, 300, 400], 0.1


def main() -> None:
    from detection.detector import Detector
    from ingestion.sequence import SequenceLoader

    det = Detector(CFG, CKPT, score_threshold=THRESHOLD, fov="auto")
    seq = SequenceLoader(ROOT / "data/raw", "training", SEQUENCE)
    frames = {}
    for i in FRAMES:
        frames[str(i)] = [{"box": [b.x, b.y, b.z, b.dx, b.dy, b.dz, b.heading], "label": b.label, "score": b.score}
                          for b in det.predict(seq[i])]
    commit = subprocess.run(["git", "rev-parse", "HEAD"], check=False, capture_output=True, text=True, cwd=ROOT).stdout.strip()
    OUT.write_text(json.dumps({"sequence": SEQUENCE, "score_threshold": THRESHOLD, "fov": "auto",
                               "cfg": str(CFG.relative_to(ROOT)).replace("\\", "/"),
                               "checkpoint": str(CKPT.relative_to(ROOT)).replace("\\", "/"),
                               "code": commit, "frames": frames}, indent=1), encoding="utf-8")
    print(OUT, {k: len(v) for k, v in frames.items()})


if __name__ == "__main__":
    main()
