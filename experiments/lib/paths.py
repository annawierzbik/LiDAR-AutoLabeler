"""Locations of datasets and experiment outputs (all absolute, independent of the working directory)."""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OPENPCDET_ROOT = PROJECT_ROOT / "OpenPCDet"

KITTI_OBJECT_ROOT = OPENPCDET_ROOT / "data" / "kitti"        # training/, testing/, ImageSets/, devkit_object/
KITTI_TRACKING_ROOT = PROJECT_ROOT / "data" / "raw"           # training/{velodyne,calib,label_02}/<seq>
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
NUSCENES_MINI_ROOT = PROJECT_ROOT / "data" / "raw" / "nuscenes"                   # extracted v1.0-mini: maps, samples, sweeps, v1.0-mini/*.json
NUSCENES_MINI_CONVERTED = PROJECT_ROOT / "data" / "processed" / "nuscenes_mini"  # <variant>/training/... (ADR 0035)
NUSCENES_TRAINVAL_ROOT = PROJECT_ROOT / "data" / "raw" / "nuscenes_trainval"      # v1.0-trainval tables + lidar of part 01 (E9, ADR 0038)
NUSCENES_TRAINVAL_CONVERTED = PROJECT_ROOT / "data" / "processed" / "nuscenes_trainval"  # <variant>/training/... (E9)

CONFIGS_DIR = PROJECT_ROOT / "experiments" / "configs"
SPLITS_DIR = PROJECT_ROOT / "splits"
RESULTS_ROOT = PROJECT_ROOT / "results"                       # results/<experiment_id>/<run_id>.json
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
TABLES_DIR = OUTPUTS_DIR / "tables"


def experiment_dir(experiment_id: str) -> Path:
    return RESULTS_ROOT / experiment_id


def cache_dir(experiment_id: str) -> Path:
    """Large intermediate files (detections, hashes) that are not results themselves."""
    return RESULTS_ROOT / experiment_id / "cache"
