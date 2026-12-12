"""ADR 0040 with the real models (marker `gpu`): several models in one process, strict checkpoint
loading, and clean PointPillars unchanged by the fix. Needs CUDA, OpenPCDet, the weights of the
registry (detection/registry.yaml) and the KITTI tracking data under data/raw.

    pytest -m gpu tests/test_detection/test_detector_registry.py
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.gpu

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "raw"
REFERENCE = Path(__file__).with_name("data") / "clean666_reference.json"
FRAMES = [0, 50, 100]
TOL = 1e-4      # E4: separate processes differ in the 6th-7th digit; the same process is bit-identical


def _need(*model_ids):
    from detection.registry import load_registry

    reg = load_registry()
    for m in model_ids:
        if not reg.get(m).available():
            pytest.skip(f"model {m} not available: {reg.get(m).reason()}")
    if not (DATA / "training" / "velodyne" / "0000").exists():
        pytest.skip("KITTI data missing")
    return reg


def _boxes(det, frames):
    return [[[b.x, b.y, b.z, b.dx, b.dy, b.dz, b.heading, b.score, b.label] for b in det.predict(f)] for f in frames]


def _frames(sequence="0000", indices=FRAMES):
    from ingestion.sequence import SequenceLoader

    seq = SequenceLoader(DATA, "training", sequence)
    return [seq[i] for i in indices]


def _alone(model_id: str) -> list:
    """Detections of one model in a fresh process (nothing else ever loaded there), at the score
    threshold the worker builds it with (detection_threshold: hint_min_score with hints on, ADR 0041)."""
    code = ("import json, sys; from detection.registry import load_registry; from detection.detector import Detector; "
            "from infra.worker_detector import detection_threshold; "
            "from tests.test_detection.test_detector_registry import _boxes, _frames; "
            f"e = load_registry().get({model_id!r}); "
            "d = Detector(e.config, e.checkpoint, score_threshold=detection_threshold(e), fov='auto'); "
            "print('RESULT' + json.dumps(_boxes(d, _frames())))")
    out = subprocess.run([sys.executable, "-c", code], check=False, cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(next(line for line in out.stdout.splitlines() if line.startswith("RESULT"))[6:])


def _same(a: list, b: list) -> None:
    """Same boxes per frame within TOL: each box is paired with the closest box of the other run (pairing
    by score order mismatches boxes whose scores are nearly equal, which separate processes may swap)."""
    assert [len(f) for f in a] == [len(f) for f in b]
    for fa, fb in zip(a, b):
        rest = list(fb)
        for x in fa:
            y = min(rest, key=lambda r: max(abs(p - q) for p, q in zip(x[:8], r[:8])))
            rest.remove(y)
            assert x[8] == y[8]
            assert max(abs(p - q) for p, q in zip(x[:8], y[:8])) <= TOL, (x, y)


def test_switching_models_in_one_process_gives_the_detections_of_separate_processes(monkeypatch):
    """PointPillars -> Voxel R-CNN -> PointPillars through the worker's model switching (one model
    at a time, the old one released) equals each model alone in its own process."""
    _need("pointpillars", "voxel_rcnn_car")
    from infra import worker_detector as wd
    from infra.settings import get_settings

    monkeypatch.setenv("LAL_WORKER_DETECTOR_FACTORY", "detection.detector:Detector")
    get_settings.cache_clear()
    wd.reset()
    frames = _frames()
    got = []
    try:
        for model in ("pointpillars", "voxel_rcnn_car", "pointpillars"):
            with wd.use_detector(model, "auto") as det:     # at detection_threshold, as _alone
                got.append(_boxes(det, frames))
        assert [(s["from"], s["to"]) for s in wd.SWITCHES] == [(None, "pointpillars"), ("pointpillars", "voxel_rcnn_car"),
                                                               ("voxel_rcnn_car", "pointpillars")]
    finally:
        wd.reset()
        wd.release()
        get_settings.cache_clear()
    assert got[0] == got[2]                                   # same process: bit-identical after the round trip
    assert all(r[8] == "Car" for f in got[1] for r in f) and sum(map(len, got[1])) > 0
    _same(got[0], _alone("pointpillars"))
    _same(got[1], _alone("voxel_rcnn_car"))


def test_a_checkpoint_that_does_not_fill_the_model_is_refused():
    """The old bug reproduced (E6): PV-RCNN built from a shared config, then Voxel R-CNN merged into
    the same object (what the process-wide cfg did; building PV-RCNN also adds keys to it) loads 257
    of 457 parameters; strict loading raises instead of running a wrong model."""
    reg = _need("pv_rcnn", "voxel_rcnn_car")
    import torch  # noqa: F401  (before pcdet)
    from pcdet.config import cfg_from_yaml_file
    from pcdet.models import build_network
    from pcdet.utils import common_utils

    from detection.detector import (
        CheckpointMismatch,
        _chdir,
        _InMemoryDataset,
        load_checkpoint_strict,
        model_config,
    )

    logger = common_utils.create_logger()

    def build(config):
        ds = _InMemoryDataset(config.DATA_CONFIG, list(config.CLASS_NAMES), logger)
        return build_network(model_cfg=config.MODEL, num_class=len(config.CLASS_NAMES), dataset=ds)

    shared = model_config(reg.get("pv_rcnn").config)
    build(shared)                                                     # PV-RCNN first, as in E6
    voxel = reg.get("voxel_rcnn_car")
    with _chdir(voxel.config.parents[2]):
        cfg_from_yaml_file(str(voxel.config), shared)                 # stale PV-RCNN keys stay
    with pytest.raises(CheckpointMismatch, match="loaded 257 of 457 model parameters"):
        load_checkpoint_strict(build(shared), voxel.checkpoint, logger, to_cpu=False)
    assert load_checkpoint_strict(build(model_config(voxel.config)), voxel.checkpoint, logger, to_cpu=False) == 257


def test_clean_pointpillars_detections_are_unchanged_by_the_fix():
    """Reference recorded with the detector code before ADR 0040 (tests/test_detection/record_reference.py)."""
    ref = json.loads(REFERENCE.read_text(encoding="utf-8"))
    _need("pointpillars_clean")
    from detection.detector import Detector

    det = Detector(ROOT / ref["cfg"], ROOT / ref["checkpoint"], score_threshold=ref["score_threshold"], fov=ref["fov"])
    frames = _frames(ref["sequence"], [int(i) for i in ref["frames"]])
    got = _boxes(det, frames)
    want = [[[*b["box"], b["score"], b["label"]] for b in ref["frames"][i]] for i in ref["frames"]]
    _same(got, want)


def test_proposals_of_a_run_at_the_hint_bound_equal_a_run_at_the_threshold():
    """ADR 0041: the network runs once at hint_min_score (0.4); its detections >= 0.6 are the same boxes
    and scores as a run at 0.6 (OpenPCDet's post-processing removes a box only in favour of higher-scored
    boxes). Same process, KITTI tracking 0000 and 0001, every model of the registry that is here."""
    from detection.detector import Detector
    from detection.registry import load_registry

    _need("pointpillars")
    checked = []
    for e in load_registry():
        if not e.available() or e.id == "pointpillars_nuscenes":
            continue
        frames = _frames("0000", [0, 50, 100]) + _frames("0001", [0, 200])
        low = Detector(e.config, e.checkpoint, score_threshold=e.hint_min_score, fov="auto")
        at_low = [[r for r in f if r[7] >= e.score_threshold] for f in _boxes(low, frames)]
        del low
        high = Detector(e.config, e.checkpoint, score_threshold=e.score_threshold, fov="auto")
        at_high = _boxes(high, frames)
        del high
        assert at_low == at_high, e.id                    # bit-identical in one process
        assert sum(map(len, at_high)) > 0
        checked.append(e.id)
    assert "pointpillars" in checked

