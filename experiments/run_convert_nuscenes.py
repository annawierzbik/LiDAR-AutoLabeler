"""Convert nuScenes v1.0-mini LIDAR_TOP into the KITTI tracking layout (E6, E7; ADR 0035). CPU only.

    python -m experiments.run_convert_nuscenes [--dataroot data/raw/nuscenes]
                                               [--out data/processed/nuscenes_mini] [--scenes scene-0061 ...]

For every scene and both variants (raw, aligned; experiments/lib/nuscenes_convert.py) it writes
    <out>/<variant>/training/velodyne/<scene>/<frame:06d>.bin    float32 x, y, z, intensity
    <out>/<variant>/training/label_02/<scene>.txt               GT of the keyframes only
    <out>/<variant>/training/calib/<scene>.txt                  virtual camera at the sensor
    <out>/<variant>/frames/<scene>.json                         per frame: sweep token, timestamp, keyframe
and records the conversion (counts per scene, constants, devkit version) as a result in results/E6.
Frames are every other LIDAR_TOP sweep (~10 Hz) on the parity that holds every keyframe, one sweep per
frame; labels exist only for the 2 Hz keyframes.
"""
from __future__ import annotations

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np

from experiments.lib.nuscenes_convert import (
    KITTI_SENSOR_HEIGHT,
    VARIANTS,
    calib_text,
    convert_box,
    convert_points,
    kitti_type,
    label_line,
    quaternion_to_matrix,
    select_10hz,
    z_shift,
)
from experiments.lib.paths import NUSCENES_MINI_CONVERTED, NUSCENES_MINI_ROOT
from experiments.lib.results_io import finish_run, log_start, start_run

VERSION = "v1.0-mini"


def sweep_chain(nusc, scene: dict) -> list[dict]:
    """All LIDAR_TOP sample_data records of a scene, in time order."""
    first = nusc.get("sample", scene["first_sample_token"])
    sd = nusc.get("sample_data", first["data"]["LIDAR_TOP"])
    while sd["prev"]:
        sd = nusc.get("sample_data", sd["prev"])
    chain = [sd]
    while chain[-1]["next"]:
        chain.append(nusc.get("sample_data", chain[-1]["next"]))
    return [s for s in chain if s["sensor_modality"] == "lidar"]


def scene_split(scene_name: str) -> str:
    from nuscenes.utils.splits import create_splits_scenes
    s = create_splits_scenes()
    return "mini_train" if scene_name in s["mini_train"] else "mini_val" if scene_name in s["mini_val"] else "?"


def convert_scene(nusc, scene: dict, out: Path) -> dict:
    from nuscenes.utils.data_classes import LidarPointCloud
    from nuscenes.utils.geometry_utils import BoxVisibility

    name = scene["name"]
    chain = sweep_chain(nusc, scene)
    idx, info = select_10hz([s["is_key_frame"] for s in chain])
    cs = {nusc.get("calibrated_sensor", s["calibrated_sensor_token"])["token"] for s in (chain[i] for i in idx)}
    if len(cs) != 1:
        raise SystemExit(f"{name}: {len(cs)} LiDAR calibrations in one scene; expected one")
    calib = nusc.get("calibrated_sensor", cs.pop())
    rotation = quaternion_to_matrix(calib["rotation"])
    height = float(calib["translation"][2])
    cam = nusc.get("sample", scene["first_sample_token"])["data"]["CAM_FRONT"]
    intrinsic = nusc.get("calibrated_sensor", nusc.get("sample_data", cam)["calibrated_sensor_token"])["camera_intrinsic"]

    track_ids: dict[str, int] = {}
    labels = {v: [] for v in VARIANTS}
    frames, n_points, types = [], [], {}
    for f, i in enumerate(idx):
        sd = chain[i]
        pts = LidarPointCloud.from_file(str(Path(nusc.dataroot) / sd["filename"])).points.T   # (N, 4)
        n_points.append(len(pts))
        for v in VARIANTS:
            d = out / v / "training" / "velodyne" / name
            d.mkdir(parents=True, exist_ok=True)
            convert_points(pts, rotation, v, height).tofile(d / f"{f:06d}.bin")
        frames.append({"frame": f, "sweep_index": i, "sample_data_token": sd["token"], "timestamp_us": sd["timestamp"],
                       "is_key_frame": bool(sd["is_key_frame"]), "sample_token": sd["sample_token"] if sd["is_key_frame"] else None})
        if not sd["is_key_frame"]:
            continue
        _, boxes, _ = nusc.get_sample_data(sd["token"], box_vis_level=BoxVisibility.NONE)
        for b in boxes:
            ann = nusc.get("sample_annotation", b.token)
            attrs = [nusc.get("attribute", t)["name"] for t in ann["attribute_tokens"]]
            typ = kitti_type(ann["category_name"], attrs, ann["num_lidar_pts"])
            if typ is None:
                continue
            types[typ] = types.get(typ, 0) + 1
            tid = track_ids.setdefault(ann["instance_token"], len(track_ids))
            for v in VARIANTS:
                box = convert_box(b.center, b.wlh, b.orientation.rotation_matrix, rotation, v, height, typ, tid)
                labels[v].append(label_line(f, box))

    for v in VARIANTS:
        t = out / v / "training"
        for sub in ("label_02", "calib"):
            (t / sub).mkdir(parents=True, exist_ok=True)
        (t / "label_02" / f"{name}.txt").write_text("\n".join(labels[v]) + "\n", encoding="utf-8")
        (t / "calib" / f"{name}.txt").write_text(calib_text(intrinsic), encoding="utf-8")
        (out / v / "frames").mkdir(parents=True, exist_ok=True)
        (out / v / "frames" / f"{name}.json").write_text(json.dumps(
            {"scene": name, "scene_token": scene["token"], "split": scene_split(name), "variant": v,
             "sensor_height": height, "z_shift": z_shift(v, height), "lidar_rotation": rotation.tolist(),
             **info, "frames": frames}, indent=1), encoding="utf-8")
    ts = np.array([f["timestamp_us"] for f in frames], dtype=np.int64)
    key_ts = ts[[f["is_key_frame"] for f in frames]]
    return {"scene": name, "split": scene_split(name), **info, "sensor_height": height,
            "frame_period_s": {"median": float(np.median(np.diff(ts))) / 1e6, "max": float(np.max(np.diff(ts))) / 1e6},
            "keyframe_period_s": {"median": float(np.median(np.diff(key_ts))) / 1e6,
                                  "max": float(np.max(np.diff(key_ts))) / 1e6},
            "points_per_frame": {"min": int(min(n_points)), "median": float(np.median(n_points)), "max": int(max(n_points))},
            "gt_boxes_by_type": types, "n_tracks": len(track_ids)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataroot", type=Path, default=NUSCENES_MINI_ROOT)
    p.add_argument("--out", type=Path, default=NUSCENES_MINI_CONVERTED)
    p.add_argument("--scenes", nargs="*", help="scene names (default: all)")
    args = p.parse_args()
    if not (args.dataroot / VERSION).is_dir():
        raise SystemExit(f"{args.dataroot / VERSION} not found (expected the extracted {VERSION} with its table folder)")
    from nuscenes.nuscenes import NuScenes
    nusc = NuScenes(version=VERSION, dataroot=str(args.dataroot), verbose=False)
    scenes = [s for s in nusc.scene if not args.scenes or s["name"] in args.scenes]
    cfg = {"dataroot": str(args.dataroot), "out": str(args.out), "version": VERSION, "variants": list(VARIANTS),
           "kitti_sensor_height": KITTI_SENSOR_HEIGHT, "nuscenes_devkit": version("nuscenes-devkit"),
           "scenes": [s["name"] for s in scenes]}
    run = start_run("E6", cfg, tag="nuscenes_conversion", dataset="nuscenes_mini", split="all")
    log_start(run)
    per_scene = []
    for s in scenes:
        r = convert_scene(nusc, s, args.out)
        per_scene.append(r)
        print(f"  {r['scene']} ({r['split']}): {r['n_frames']} frames of {r['n_sweeps']} sweeps, {r['n_keyframes']} keyframes, "
              f"parity {'ok' if r['parity_consistent'] else 'restarted'} ({r['n_steps_not_2_sweeps']} steps != 2), "
              f"sensor {r['sensor_height']:.3f} m, GT {r['gt_boxes_by_type']}")
    path = finish_run(run, metrics={"per_scene": per_scene})
    print(f"result: {path}")


if __name__ == "__main__":
    main()
