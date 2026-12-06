# 0033 E4 detector comparison with pretrained OpenPCDet weights

Status: accepted

## Context
E4 compares detectors in the system. Only PointPillars was trained locally (clean_666, full_666,
seed 1); training SECOND, PV-RCNN and Voxel R-CNN on `train_clean` is not planned. The OpenPCDet model
zoo has pretrained KITTI weights for them, trained on the full KITTI train split (3712 frames). The
E0 leakage control showed that this split shares raw drives with 14 of the 21 tracking sequences and
that a model trained on it is ~21 pp Car AP40 better there than on clean data
(`results/E0/README.md`).

## Decision
* **Weights**: SECOND, PV-RCNN and Voxel R-CNN (Car) from the OpenPCDet model zoo, with their source
  links, sizes, sha256 and `verification.cache.file_hash` in
  `experiments/configs/model_zoo_sources.yaml`. Stored under `checkpoints/model_zoo/` (ignored by
  git). Configs: the unchanged `tools/cfgs/kitti_models/*.yaml` of OpenPCDet.
* **Where they are evaluated**: KITTI object val (disjoint from the train split) and the 7 clean
  tracking sequences (0001 0004 0007 0008 0015 0019 0020) only. Never the 14 others: the configs list
  these models under `full_train_models`, and `experiments.lib.splits.check_model_sequences` refuses
  any other sequence before detection starts (also added to `E1_tracking.yaml` for zoo / full_666).
* **Protocol**: the E1 scripts with `experiment_id: E4` (results and caches under `results/E4/`):
  `run_e1_detection` (official R40, repo AP40, Car distance bins, detector time on val) and
  `run_e1_tracking` (default tracker, threshold 0.5, CLEAR MOT, per-frame times) per model.
  clean_666 and zoo (PointPillars) run under the same configs as references.
* **Car-only tracking** (`class_subsets: [[Car]]`): Voxel R-CNN detects only cars, so its all-class
  MOTA counts every pedestrian and cyclist as missed. `evaluate_sequences(..., classes=("Car",))`
  drops GT boxes, detections and tracks of other classes after the tracker (not as ignore regions);
  matching is between equal classes, so these counts are the Car part of the all-class counts. All
  models report it.
* Not part of the clean result set: these numbers compare detectors on clean data, they are not the
  main results of E1-E5 (clean_666).

## Consequences
* Detector time per frame and GPU memory differ strongly between the models; E4 reports detector time
  from the same wrapper as E1.
* With 7 sequences the tracking comparison is small; the val numbers are the main detector comparison.
