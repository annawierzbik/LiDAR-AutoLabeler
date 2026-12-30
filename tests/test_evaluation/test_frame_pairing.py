"""Scans and labels are paired by KITTI frame number, not by file position (docs/adr/0043).

Synthetic sequence with a gap like KITTI tracking 0001 (which lacks the scans 177-180): scans of
frames 0, 1, 2, 5, 6, 7; labels for frames 0-7. A Car stands in every frame; a Cyclist is labelled only
in frames 3 and 4, which have no scan. Detections are the Car of every scan. Paired by frame number,
every GT is matched (6 GT, MOTA 1); paired by position, scans 3 and 4 (frames 5 and 6) would meet the
labels of frames 3 and 4 and the Cyclist would count twice as missed (8 GT, 2 FN).
"""
from dataclasses import replace

import numpy as np
import pytest

from study.tests.user_study_data import CAR, CYCLIST, write_kitti

SEQ = "0093"
SCANS = [0, 1, 2, 5, 6, 7]
LABELS = {f: [(1, CAR)] + ([(2, CYCLIST)] if f in (3, 4) else []) for f in range(8)}


@pytest.fixture
def kitti(tmp_path):
    root = write_kitti(tmp_path / "kitti", SEQ, 8, LABELS)
    velo = root / "training" / "velodyne" / SEQ
    for f in (3, 4):
        (velo / f"{f:06d}.bin").unlink()
    return root


def car_detections() -> list[list]:
    return [[replace(CAR, track_id=None)] for _ in SCANS]


def test_loader_numbers_scans_by_file_name(kitti):
    from ingestion.sequence import SequenceLoader, frame_numbers

    loader = SequenceLoader(kitti, "training", SEQ)
    assert frame_numbers(kitti / "training" / "velodyne" / SEQ) == SCANS
    assert loader.frame_ids == SCANS
    frame = loader[3]
    assert frame.frame_id == 5 and [lab["type"] for lab in frame.labels_gt] == ["Car"]


def test_experiment_tracking_evaluation_pairs_by_frame_number(kitti, monkeypatch):
    from evaluation.detection_metrics import DetectionEvaluator
    from experiments.lib import tracking_eval

    monkeypatch.setattr(tracking_eval, "KITTI_TRACKING_ROOT", kitti)
    t = tracking_eval.evaluate_sequence(SEQ, car_detections(), 0.5, {"max_age": 3}, 0.3, DetectionEvaluator())["tracking"]
    assert (t["frames"], t["gt_objects"], t["false_negatives"], t["false_positives"]) == (6, 6, 0, 0)
    assert t["MOTA"] == pytest.approx(1.0)


def test_application_evaluation_pairs_by_frame_number(kitti, monkeypatch):
    from evaluation import runner
    from evaluation.detection_metrics import DetectionEvaluator

    monkeypatch.setattr(runner, "load_or_detect", lambda seq, indices, *a, **k: car_detections()[indices.start:indices.stop])
    t = runner.evaluate_sequence(SEQ, kitti, "training", 0.5, True, DetectionEvaluator())
    assert (t["frames"], t["gt_objects"], t["false_negatives"], t["false_positives"]) == (6, 6, 0, 0)
    part = runner.evaluate_sequence(SEQ, kitti, "training", 0.5, True, DetectionEvaluator(), start=3, stop=6)
    assert (part["frames"], part["gt_objects"], part["false_negatives"]) == (3, 3, 0)   # frames 5-7, no Cyclist


def test_effort_ground_truth_pairs_by_frame_number(kitti, monkeypatch):
    from experiments.lib import variants

    monkeypatch.setattr(variants, "KITTI_TRACKING_ROOT", kitti)
    monkeypatch.setattr(variants, "_GT", {})
    gts, _ = variants.gt_frames(SEQ, len(SCANS))
    assert [[b.label for b in g] for g in gts] == [["Car"]] * len(SCANS)


def test_e8_kitti_mot_pairs_by_frame_number(kitti, monkeypatch):
    from experiments import run_e8_smoothing

    monkeypatch.setattr(run_e8_smoothing, "KITTI_TRACKING_ROOT", kitti)
    tracks = [[replace(CAR, track_id=0)] for _ in SCANS]
    t = run_e8_smoothing.kitti_mot(SEQ, tracks, 0.3)
    assert (t["gt_objects"], t["false_negatives"], t["false_positives"]) == (6, 0, 0)


def test_study_fragment_points_are_taken_by_frame_number(kitti):
    from ingestion.calibration import Calibration
    from ingestion.loader import load_point_cloud
    from ingestion.sequence import SequenceLoader
    from study import setup_user_study as su

    seq = SequenceLoader(kitti, "training", SEQ)
    calib = Calibration.from_file(kitti / "training" / "calib" / f"{SEQ}.txt")
    raw = load_point_cloud(kitti / "training" / "velodyne" / SEQ / "000005.bin")
    assert np.array_equal(su.fragment_points(seq, calib, 5), raw[calib.in_image_fov(raw[:, :3])])
    with pytest.raises(su.StudyError, match="no scan of frame 3"):
        su.fragment_points(seq, calib, 3)
