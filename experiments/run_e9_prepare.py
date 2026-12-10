"""E9: training data for fine-tuning on nuScenes trainval part 01 in OpenPCDet's KITTI object layout (ADR 0038).
CPU only; nothing in OpenPCDet/ changes.

    python -m experiments.run_e9_prepare --config experiments/configs/E9_finetune.yaml

From the converted `aligned` data (`python -m experiments.run_convert_nuscenes --version v1.0-trainval ...`)
it writes into data/processed/e9_kitti/:
    training/velodyne/<id>.bin   keyframe points cropped to the front wedge (detection.fov.azimuth_mask, as
                                 the detector input of E6 / E7); id = 4-digit scene number + 3-digit frame
    training/calib/<id>.txt      the virtual camera of ADR 0035 in the KITTI object format
    ImageSets/<set>.txt          sample ids of each training set (s5, s20, all) and of the stub test split
    kitti_infos_<set>.pkl        OpenPCDet infos: annotations of the boxes whose center is in the wedge
                                 (every type of the label file; OpenPCDet's class filter keeps Car,
                                 Pedestrian, Cyclist), difficulty 0, empty 2D box
    gt_database_<set>/, kitti_dbinfos_<set>.pkl   GT database of that set's samples only, same records as
                                 OpenPCDet's create_groundtruth_database (points_in_boxes_cpu)
Only the training scenes of the config are read; a scene of the evaluation logs stops the script.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np

from detection.fov import AZIMUTH_THETA_DEG, azimuth_mask
from experiments.lib.config import base_parser, load_config
from experiments.lib.paths import PROJECT_ROOT
from experiments.lib.results_io import finish_run, start_run

OUT = PROJECT_ROOT / "data" / "processed" / "e9_kitti"
IMAGE_SHAPE = np.array([900, 1600], dtype=np.int32)   # CAM_FRONT; only carried along, the camera FOV is off
STUB_SIZE = 8
TRAINED_CLASSES = ("Car", "Pedestrian", "Cyclist")   # CLASS_NAMES of clean_666 (ADR 0035)


def sample_id(scene: str, frame: int) -> str:
    return f"{int(scene.split('-')[1]):04d}{frame:03d}"


def object_calib_text(tracking_calib: Path) -> str:
    """Calib of the converter (P2, R_rect, Tr_velo_cam; ADR 0035) -> the 7 lines of the KITTI object format
    (OpenPCDet reads lines 2 to 5: P2, P3, R0_rect, Tr_velo_to_cam). P0, P1, P3 repeat P2; the camera is
    virtual and no image is used; Tr_imu_to_velo is the identity (not read)."""
    rows = {}
    for line in tracking_calib.read_text(encoding="utf-8").splitlines():
        if line.strip():
            key, *vals = line.replace(":", " ").split()
            rows[key] = vals
    p2, r0, v2c = rows["P2"], rows["R_rect"], rows["Tr_velo_cam"]
    eye = ["1", "0", "0", "0", "0", "1", "0", "0", "0", "0", "1", "0"]
    lines = [("P0", p2), ("P1", p2), ("P2", p2), ("P3", p2), ("R0_rect", r0), ("Tr_velo_to_cam", v2c),
             ("Tr_imu_to_velo", eye)]
    return "".join(f"{k}: {' '.join(v)}\n" for k, v in lines)


def keyframe_labels(label_file: Path) -> dict[int, list[list[str]]]:
    out: dict[int, list[list[str]]] = {}
    for line in label_file.read_text(encoding="utf-8").splitlines():
        p = line.split()
        if p:
            out.setdefault(int(p[0]), []).append(p)
    return out


def annotations(objs: list[list[str]], calib) -> dict:
    """OpenPCDet's annotation dict from label_02 fields (type, trunc, occ, alpha, bbox, h w l, x y z, ry)."""
    n = len(objs)
    f = lambda i, j: np.array([[float(o[k]) for k in range(i, j)] for o in objs], dtype=np.float32).reshape(n, j - i)
    hwl, loc, ry = f(10, 13), f(13, 16), f(16, 17)[:, 0]
    dims = hwl[:, [2, 0, 1]]                                                  # lhw (camera), as get_infos
    loc_lidar = calib.rect_to_lidar(loc) if n else np.zeros((0, 3), np.float32)
    loc_lidar[:, 2] += dims[:, 1] / 2
    gt_lidar = np.concatenate([loc_lidar, dims[:, 0:1], dims[:, 2:3], dims[:, 1:2], -(np.pi / 2 + ry[:, None])], axis=1)
    return {"name": np.array([o[2] for o in objs]), "truncated": f(3, 4)[:, 0], "occluded": f(4, 5)[:, 0],
            "alpha": f(5, 6)[:, 0], "bbox": np.zeros((n, 4), np.float32), "dimensions": dims, "location": loc,
            "rotation_y": ry, "score": -np.ones(n, np.float32), "difficulty": np.zeros(n, np.int32),
            "index": np.arange(n, dtype=np.int32), "gt_boxes_lidar": gt_lidar.astype(np.float32)}


def main() -> None:
    import torch
    from pcdet.ops.roiaware_pool3d import roiaware_pool3d_utils
    from pcdet.utils.box_utils import boxes_to_corners_3d, in_hull
    from pcdet.utils.calibration_kitti import Calibration

    args = base_parser(__doc__).parse_args()
    cfg = load_config(args.config, args.overrides)
    conv = PROJECT_ROOT / cfg["data"]["converted"] / cfg["data"]["variant"]
    excluded = set(cfg["data"]["excluded_by_mini_log"]) | set(cfg["data"]["evaluation_scenes"])
    sets = {"s5": cfg["learning_curve"]["s5"], "s20": cfg["learning_curve"]["s20"], "all": cfg["train_scenes_all"]}
    bad = sorted(set(sets["all"]) & excluded)
    if bad or not (set(sets["s5"]) <= set(sets["s20"]) <= set(sets["all"])):
        raise SystemExit(f"training sets broken: excluded scenes {bad} or subsets not nested")
    run = start_run("E9", cfg, seed=cfg["seed"], tag="prepare", dataset="nuscenes_trainval_part01",
                    split="train scenes (ADR 0038)", detector_fov=f"azimuth:{AZIMUTH_THETA_DEG}")
    (OUT / "training" / "velodyne").mkdir(parents=True, exist_ok=True)
    (OUT / "training" / "calib").mkdir(parents=True, exist_ok=True)
    (OUT / "ImageSets").mkdir(parents=True, exist_ok=True)

    infos: dict[str, dict] = {}
    per_scene = {}
    for scene in sets["all"]:
        frames = json.loads((conv / "frames" / f"{scene}.json").read_text(encoding="utf-8"))["frames"]
        labels = keyframe_labels(conv / "training" / "label_02" / f"{scene}.txt")
        ctext = object_calib_text(conv / "training" / "calib" / f"{scene}.txt")
        kept = 0
        for fr in frames:
            if not fr["is_key_frame"]:
                continue
            sid = sample_id(scene, fr["frame"])
            pts = np.fromfile(conv / "training" / "velodyne" / scene / f"{fr['frame']:06d}.bin", dtype=np.float32).reshape(-1, 4)
            pts = pts[azimuth_mask(pts[:, :3], AZIMUTH_THETA_DEG)]
            pts.tofile(OUT / "training" / "velodyne" / f"{sid}.bin")
            (OUT / "training" / "calib" / f"{sid}.txt").write_text(ctext, encoding="utf-8")
            calib = Calibration(OUT / "training" / "calib" / f"{sid}.txt")
            ann = annotations(labels.get(fr["frame"], []), calib)
            keep = azimuth_mask(ann["gt_boxes_lidar"][:, :3], AZIMUTH_THETA_DEG) if len(ann["name"]) else np.zeros(0, bool)
            ann = {k: v[keep] for k, v in ann.items()}
            ann["index"] = np.arange(len(ann["name"]), dtype=np.int32)
            corners = boxes_to_corners_3d(ann["gt_boxes_lidar"])
            ann["num_points_in_gt"] = np.array([in_hull(pts[:, :3], c).sum() for c in corners], dtype=np.int32)
            infos[sid] = {"point_cloud": {"num_features": 4, "lidar_idx": sid},
                          "image": {"image_idx": sid, "image_shape": IMAGE_SHAPE},
                          "calib": {"P2": np.vstack([calib.P2, [0, 0, 0, 1]]),
                                    "R0_rect": np.pad(calib.R0, ((0, 1), (0, 1))) + np.diag([0, 0, 0, 1.0]),
                                    "Tr_velo_to_cam": np.vstack([calib.V2C, [0, 0, 0, 1]])},
                          "annos": ann, "scene": scene}
            kept += 1
        per_scene[scene] = kept

    summary = {}
    for name, scenes in {**sets, "stub": sets["s5"][:1]}.items():
        ids = sorted(s for s, i in infos.items() if i["scene"] in scenes)
        if name == "stub":
            ids = ids[:STUB_SIZE]
        (OUT / "ImageSets" / f"{name}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
        set_infos = [{k: v for k, v in infos[s].items() if k != "scene"} for s in ids]
        with open(OUT / f"kitti_infos_{name}.pkl", "wb") as fh:
            pickle.dump(set_infos, fh)
        counts = {}
        for i in set_infos:
            for n in i["annos"]["name"]:
                counts[str(n)] = counts.get(str(n), 0) + 1
        summary[name] = {"scenes": len(scenes), "keyframes": len(ids), "gt_in_wedge": dict(sorted(counts.items()))}
        if name == "stub":
            continue
        db_dir = OUT / f"gt_database_{name}"
        db_dir.mkdir(exist_ok=True)
        db: dict[str, list] = {c: [] for c in TRAINED_CLASSES}   # OpenPCDet's sampler reads every class key
        for info in set_infos:
            sid, ann = info["point_cloud"]["lidar_idx"], info["annos"]
            pts = np.fromfile(OUT / "training" / "velodyne" / f"{sid}.bin", dtype=np.float32).reshape(-1, 4)
            boxes = ann["gt_boxes_lidar"]
            if not len(boxes):
                continue
            idx = roiaware_pool3d_utils.points_in_boxes_cpu(torch.from_numpy(pts[:, :3]), torch.from_numpy(boxes)).numpy()
            for k in range(len(boxes)):
                gp = pts[idx[k] > 0].copy()
                gp[:, :3] -= boxes[k, :3]
                rel = f"gt_database_{name}/{sid}_{ann['name'][k]}_{k}.bin"
                gp.tofile(OUT / rel)
                db.setdefault(str(ann["name"][k]), []).append(
                    {"name": ann["name"][k], "path": rel, "image_idx": sid, "gt_idx": k, "box3d_lidar": boxes[k],
                     "num_points_in_gt": gp.shape[0], "difficulty": ann["difficulty"][k], "bbox": ann["bbox"][k],
                     "score": ann["score"][k]})
        with open(OUT / f"kitti_dbinfos_{name}.pkl", "wb") as fh:
            pickle.dump(db, fh)
        summary[name]["gt_database"] = {k: len(v) for k, v in sorted(db.items())}
        print(name, summary[name])
    path = finish_run(run, metrics={"out": str(OUT), "sets": summary, "keyframes_per_scene": per_scene})
    print(f"result: {path}")


if __name__ == "__main__":
    main()
