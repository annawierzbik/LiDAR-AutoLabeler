"""nuScenes -> KITTI tracking conversion (experiments/lib/nuscenes_convert.py, run_convert_nuscenes.py).

The first group needs no data. The second converts real v1.0-mini frames into a temporary folder and
checks them against the devkit's own geometry; it is skipped until the data is under
data/raw/nuscenes.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from evaluation.ground_truth import load_frame_gt
from experiments.lib.nuscenes_convert import (
    KITTI_SENSOR_HEIGHT,
    calib_text,
    convert_box,
    convert_points,
    kitti_type,
    label_line,
    quaternion_to_matrix,
    select_10hz,
)
from experiments.lib.paths import NUSCENES_MINI_ROOT
from ingestion.calibration import Calibration
from ingestion.loader import parse_calib_text, parse_tracking_labels

# nuScenes LiDAR (x right, y forward) -> ego (x forward, y left): a -90 deg turn about z
YAW_M90 = (math.cos(-math.pi / 4), 0.0, 0.0, math.sin(-math.pi / 4))
R = quaternion_to_matrix(YAW_M90)


def _calib() -> Calibration:
    return Calibration.from_dict(parse_calib_text(calib_text()))


def _corners_match(a: np.ndarray, b: np.ndarray, tol: float) -> bool:
    return all(np.min(np.linalg.norm(b - c, axis=1)) < tol for c in a)


# ------------------------------------------------------------------------------------- no data
def test_axes_point_ahead_becomes_plus_x():
    out = convert_points(np.array([[0.0, 10.0, 0.0, 100.0], [-2.0, 0.0, 0.0, 0.0]]), R, "raw", 1.84)
    np.testing.assert_allclose(out[0, :3], [10.0, 0.0, 0.0], atol=1e-5)    # forward
    np.testing.assert_allclose(out[1, :3], [0.0, 2.0, 0.0], atol=1e-5)     # 2 m to the left
    assert out.dtype == np.float32 and out.shape == (2, 4) and out[0, 3] == 100.0


def test_aligned_variant_moves_ground_and_scales_intensity():
    h = 1.84
    ground = np.array([[0.0, 10.0, -h, 255.0, 7.0]])             # a ground point, with the ring column
    raw, al = convert_points(ground, R, "raw", h), convert_points(ground, R, "aligned", h)
    assert raw[0, 2] == pytest.approx(-h) and raw[0, 3] == 255.0
    assert al[0, 2] == pytest.approx(-KITTI_SENSOR_HEIGHT) and al[0, 3] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        convert_points(ground, R, "other", h)


@pytest.mark.parametrize("variant", ["raw", "aligned"])
@pytest.mark.parametrize("yaw", [0.0, 0.7, -2.5, math.pi])
def test_label_round_trip_through_pipeline_loader(tmp_path, variant, yaw):
    """box -> label_02 line -> parse_tracking_labels -> load_frame_gt gives the same box back."""
    q = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))           # box yaw in the nuScenes LiDAR frame
    box = convert_box([3.0, 12.0, -0.9], [1.9, 4.6, 1.5], q, R, variant, 1.84, "Car", 7)
    (tmp_path / "l.txt").write_text(label_line(4, box) + "\n")
    labels = parse_tracking_labels(tmp_path / "l.txt")
    gt, ignore = load_frame_gt(labels[4], _calib())
    assert not ignore and len(gt) == 1
    g = gt[0]
    np.testing.assert_allclose([g.x, g.y, g.z, g.dx, g.dy, g.dz], [box.x, box.y, box.z, 4.6, 1.9, 1.5], atol=1e-5)
    assert math.cos(g.heading - box.heading) == pytest.approx(1.0, abs=1e-9)
    assert g.track_id == 7 and g.label == "Car"
    # yaw in the nuScenes LiDAR frame -> yaw - 90 deg in KITTI axes (the frame turns by -90 deg)
    assert math.cos(box.heading - (yaw - math.pi / 2)) == pytest.approx(1.0, abs=1e-9)


def test_ignore_types_become_ignore_regions(tmp_path):
    box = convert_box([0.0, 10.0, 0.0], [2.5, 10.0, 3.0], YAW_M90, R, "raw", 1.84, "Truck", 1)
    (tmp_path / "l.txt").write_text(label_line(0, box) + "\n")
    gt, ignore = load_frame_gt(parse_tracking_labels(tmp_path / "l.txt")[0], _calib())
    assert not gt and len(ignore) == 1


def test_class_mapping():
    assert kitti_type("vehicle.car", [], 10) == "Car"
    assert kitti_type("human.pedestrian.child", [], 3) == "Pedestrian"
    assert kitti_type("vehicle.bicycle", ["cycle.with_rider"], 5) == "Cyclist"
    assert kitti_type("vehicle.bicycle", ["cycle.without_rider"], 5) == "Misc"
    assert kitti_type("vehicle.car", [], 0) == "Misc"                # no LiDAR point: ignore region
    assert kitti_type("vehicle.bus.rigid", [], 50) == "Truck"
    assert kitti_type("movable_object.barrier", [], 50) is None
    assert kitti_type("vehicle.emergency.police", [], 50) == "Van"


def test_10hz_keeps_every_keyframe():
    is_key = [i % 10 == 2 for i in range(41)]                        # parity consistent
    idx, info = select_10hz(is_key)
    assert idx == list(range(0, 41, 2)) and info["parity_consistent"] and info["n_steps_not_2_sweeps"] == 0
    is_key = [i in (1, 11, 20, 30) for i in range(35)]               # 11 -> 20 is an odd gap
    idx, info = select_10hz(is_key)
    assert {1, 11, 20, 30} <= set(idx) and not info["parity_consistent"]
    assert set(np.diff(idx)) <= {1, 2} and info["n_steps_not_2_sweeps"] == 1
    with pytest.raises(ValueError):
        select_10hz([False] * 5)


def test_calib_file_is_parsed_as_kitti():
    c = _calib()
    np.testing.assert_allclose(c.velo_to_cam([[10.0, 2.0, -1.0]]), [[-2.0, 1.0, 10.0]])


# ------------------------------------------------------------------------------- real frames
needs_data = pytest.mark.skipif(not (NUSCENES_MINI_ROOT / "v1.0-mini").is_dir(),
                                reason="nuScenes v1.0-mini not under data/raw/nuscenes")


@pytest.fixture(scope="module")
def converted(tmp_path_factory):
    pytest.importorskip("nuscenes")
    from nuscenes.nuscenes import NuScenes

    from experiments.run_convert_nuscenes import convert_scene
    nusc = NuScenes(version="v1.0-mini", dataroot=str(NUSCENES_MINI_ROOT), verbose=False)
    scene = nusc.scene[0]
    out = tmp_path_factory.mktemp("nusc")
    return nusc, scene, out, convert_scene(nusc, scene, out)


@needs_data
def test_real_scene_frames_and_keyframes(converted):
    _nusc, scene, out, info = converted
    meta = json.loads((out / "raw" / "frames" / f"{scene['name']}.json").read_text())
    keys = [f for f in meta["frames"] if f["is_key_frame"]]
    assert len(keys) == scene["nbr_samples"] == info["n_keyframes"]
    bins = sorted((out / "raw" / "training" / "velodyne" / scene["name"]).glob("*.bin"))
    assert len(bins) == len(meta["frames"]) == info["n_frames"]
    assert 0.08 < info["frame_period_s"]["median"] < 0.12 and 0.4 < info["keyframe_period_s"]["median"] < 0.6


@needs_data
def test_real_keyframe_points_and_boxes_match_devkit(converted):
    from nuscenes.utils.data_classes import LidarPointCloud
    from nuscenes.utils.geometry_utils import BoxVisibility
    from pyquaternion import Quaternion

    from ingestion.sequence import SequenceLoader
    nusc, scene, out, _ = converted
    meta = json.loads((out / "raw" / "frames" / f"{scene['name']}.json").read_text())
    key = [f for f in meta["frames"] if f["is_key_frame"]][1]
    sd = nusc.get("sample_data", key["sample_data_token"])
    cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
    pc = LidarPointCloud.from_file(str(NUSCENES_MINI_ROOT / sd["filename"]))
    pc.rotate(Quaternion(cs["rotation"]).rotation_matrix)              # devkit: sensor -> ego axes
    frame = SequenceLoader(out / "raw", "training", scene["name"])[key["frame"]]
    assert frame.points.shape == (pc.points.shape[1], 4)
    np.testing.assert_allclose(frame.points[:, :3], pc.points[:3].T, atol=1e-4)

    _, boxes, _ = nusc.get_sample_data(sd["token"], box_vis_level=BoxVisibility.NONE)
    gt, ignore = load_frame_gt(frame.labels_gt, Calibration.from_dict(frame.calib))
    ours = gt + ignore
    written = [b for b in boxes if kitti_type(
        nusc.get("sample_annotation", b.token)["category_name"],
        [nusc.get("attribute", t)["name"] for t in nusc.get("sample_annotation", b.token)["attribute_tokens"]],
        nusc.get("sample_annotation", b.token)["num_lidar_pts"]) is not None]
    assert len(ours) == len(written) > 0
    for b in written:
        b.rotate(Quaternion(cs["rotation"]))
        c = b.corners().T                                               # (8, 3), devkit's own geometry
        # in the LiDAR frame the boxes are tilted by the road slope (up to 4.6 deg on mini); KITTI boxes
        # have yaw only, so the corners may move by at most sin(tilt) * half the box diagonal
        tilt = math.acos(min(1.0, b.orientation.rotation_matrix[2, 2]))
        tol = math.sin(tilt) * np.linalg.norm(b.wlh) / 2 + 1e-3
        same = [o for o in ours if np.linalg.norm(o.center - b.center) < 1e-4]
        assert len(same) == 1 and _corners_match(c, same[0].corners, tol), b


@needs_data
def test_real_aligned_ground_near_kitti_height(converted):
    _nusc, scene, out, _info = converted
    pts = np.fromfile(next((out / "aligned" / "training" / "velodyne" / scene["name"]).glob("*.bin")),
                      dtype=np.float32).reshape(-1, 4)
    near = pts[(pts[:, 0] > 5) & (pts[:, 0] < 20) & (np.abs(pts[:, 1]) < 3)]
    assert abs(np.percentile(near[:, 2], 5) + KITTI_SENSOR_HEIGHT) < 0.3   # road ahead of the car
    assert 0.0 <= pts[:, 3].min() and pts[:, 3].max() <= 1.0
