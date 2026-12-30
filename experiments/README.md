# Experiment framework (thesis chapter "Ewaluacja")

Every experiment is a terminal command with a YAML config in `experiments/configs/`. Each run writes
one JSON file `results/<experiment_id>/<run_id>.json` with: experiment_id, run_id, timestamp, git
commit + dirty flag (repo and OpenPCDet), environment (library versions, GPU), full config, seeds,
dataset, split, model, weights, metrics, timing, notes. Notebooks in `notebooks/` only read these
files and write thesis tables (`outputs/tables/*.tex`, booktabs) and figures
(`outputs/figures/*.pdf|png`), labels in Polish by default (`LANG = "pl"`).

All commands are run from the repository root in PowerShell with the venv active
(`.\venv\Scripts\Activate.ps1`). Extra packages: `pip install -r experiments/requirements.txt "numpy==1.26.4"`.

## Code version and shared resources

The experiment runs use a fixed code version in a separate worktree, not the main checkout:
`C:\Users\aniaw\LiDAR-AutoLabeler-exp` at the tag `experiments-v2.2` (`experiments-v2`, plus the run
metadata and this note in `v2.1`, plus the strict detection cache in `v2.2`, ADR 0028). Later work on
main does not change it. Run every command from that
worktree with the main repo's venv.

* `OpenPCDet/`, `checkpoints/`, `data/raw/training` and `data/raw/testing` in the worktree are
  **junctions to the main repo** (`C:\Users\aniaw\LiDAR-AutoLabeler\...`). Every result file records
  this (`environment.shared_resources`: link or not, real path), the OpenPCDet commit
  (`openpcdet_git`), whether `deploy/openpcdet_windows_fixes.patch` is applied
  (`environment.openpcdet_patch.state`: applied / not_applied / unknown) and `nvidia-smi` at the
  start of the run (`environment.nvidia_smi`).
* **Nothing in the main repo's `OpenPCDet/` may change until the experiments are finished** (no
  checkout, no pull, no rebuild of its ops, no patch change, no edits of its configs): the worktree
  uses it as it is.
* Where outputs land: result files and caches in the **worktree's** `results/<E>/`
  (`results/<E>/cache/` for detections, reused only when made with the same checkpoint, config,
  score threshold and FOV crop; files without that metadata are never reused, ADR 0028); training outputs of `run_train_detector` in
  `OpenPCDet/output/<cfg_group>/<name>/<tag>/`, which through the junction is the **main repo's**
  `OpenPCDet/output/`.
* Notebooks read results from the worktree's `results/`. The old E0 results in the main repo's
  `results/` (runs before the rebuild) are used only where a notebook says so explicitly.

## Data locations

| Data | Path |
|---|---|
| KITTI object (training/testing, ImageSets, devkit_object, OpenPCDet infos) | `OpenPCDet/data/kitti/` |
| KITTI tracking (training/testing: velodyne, calib, label_02) | `data/raw/` |
| Weights | `checkpoints/` (only `pointpillar_7728.pth` at the moment) |

OpenPCDet infos were generated once with
`cd OpenPCDet; python -m pcdet.datasets.kitti.kitti_dataset create_kitti_infos tools/cfgs/dataset_configs/kitti_dataset.yaml`
(2.5 min; ~42 MB of pkl files + 169 MB gt_database).

## Leakage protocol

* KITTI detection AP: only the official val split (3769 frames) for models trained on train (3712).
* KITTI tracking: `experiments.run_leakage_check` maps every tracking frame to the object dataset
  by file content (byte-identical .bin) and the object frames to raw drives with
  `devkit_object/mapping`. Sequences containing frames of the detector's train split are excluded;
  the rest is split by whole sequences into dev/test (`splits/kitti_tracking_dev_test.json`,
  report in `splits/tracking_overlap_report.json`). The split file is not overwritten without `--overwrite`.
* Tuning only on dev. The test split is reachable only through
  `experiments.lib.splits.check_split_access("test", final=True, frozen_from=<dev run id>)`;
  scripts expose it as `--final --frozen-from <run_id>` and log it in the result file.

## Model choice for E1-E5

Decided after the E0 leakage control (`results/E0/README.md`): on the 7 tracking sequences that
neither model saw, full_666 - clean_666 is -0.10 pp Car AP40 (val: +0.26 pp moderate), on the 14
sequences that full_666 was trained on it is +21.06 pp, so models trained on the full train split
are contaminated on most tracking sequences.

* **All main results of E1-E5 use `clean_666` (trained on `ImageSets/train_clean.txt`, seed 666)
  with the camera crop** (`detector_fov: auto`, which resolves to `camera` on KITTI) on the v2
  split (`splits/kitti_tracking_dev_test_v2.json`, all 21 sequences are clean for this model).
* `zoo` and `full_666` appear only as a reference and only on the 7 clean sequences
  (0001 0004 0007 0008 0015 0019 0020).
* Seed 666 exists for both trained models; clean_666 also has a second seed (`clean_1`, seed 1,
  trained after E1-E5; `results/E0/README.md`) used only for the seed spread.
* Every run writes `results/<E>/<run_id>.start.json` (git commits, nvidia-smi, shared resources)
  before it starts working, and `<run_id>.json` at the end.

## E4: pretrained detectors, limitation

SECOND, PV-RCNN and Voxel R-CNN (Car only) come from the OpenPCDet model zoo
(`experiments/configs/model_zoo_sources.yaml`: source links, sha256; ADR 0033). **They were trained
by the OpenPCDet authors on the full KITTI train split**, which shares raw drives with 14 of the 21
tracking sequences. They are therefore evaluated only on KITTI object val and on the 7 clean
tracking sequences (0001 0004 0007 0008 0015 0019 0020), never on the 14 others
(`check_model_sequences` refuses them), and never on the v2 dev/test split as a whole. Their
numbers compare detectors; they are not comparable with the clean_666 results on dev or test, and
the 7-sequence tracking set is small. Voxel R-CNN has no Pedestrian/Cyclist results; tracking is
also reported for Car alone (`class_subsets`).

**Sequence 0019 is in the test split of the v2 tracking split** (`splits/kitti_tracking_dev_test_v2.json`).
It is one of the 7 clean sequences, so the E4 tracking table and the descriptive threshold sweep
(`run_e4_threshold_sweep.py`, `E4_threshold_sweep.yaml`) include it. Nothing is tuned on these
sequences: the sweep's best points are marked as oracle upper bounds and choose nothing, and every
choice for the test split is made on dev only. Detector nondeterminism between identical runs:
`run_e4_nondeterminism.py` (`E4_nondeterminism.yaml`).

```powershell
python -m experiments.run_e1_detection --config experiments/configs/E4_detection.yaml --set model=second
python -m experiments.run_e1_tracking  --config experiments/configs/E4_tracking.yaml  --set model=second
```

## E0 (Stage B)

```powershell
python -m experiments.run_env_report --config experiments/configs/E0_env.yaml
python -m experiments.run_leakage_check --config experiments/configs/E0_leakage.yaml
# reference predictions of the OpenPCDet pipeline (its own evaluation step then crashes, see below)
cd OpenPCDet/tools
python test.py --cfg_file cfgs/kitti_models/pointpillar.yaml --ckpt ../../checkpoints/pointpillar_7728.pth --batch_size 4 --workers 0 --extra_tag e0_crosscheck
cd ../..
# optional: unmodified OpenPCDet evaluator in a separate numba 0.60 venv (see the script's docstring)
python -m experiments.run_metric_crosscheck --config experiments/configs/E0_metric_crosscheck.yaml
python -m pytest tests/test_experiments
```

Runtime on the RTX 4070 (measured in Stage B): env report < 10 s, leakage check ~1 min (hashes
~9.7k files), test.py ~2 min, metric cross-check ~4–6 min (OpenPCDet evaluator on CPU ~100 s per call;
detection of the 3 dev tracking sequences ~1 min, cached afterwards).

**OpenPCDet evaluator and numba.** `kitti_object_eval_python/rotate_iou.py` compiles numba.cuda
kernels at import time; with numba 0.68 this fails ("Signature mismatch"), so `tools/test.py`
crashes in evaluation and no OpenPCDet AP can be computed as installed. `experiments/lib/kitti_eval.py`
loads `eval.py` unchanged with a CPU port of `rotate_iou` (`experiments/lib/rotate_iou_cpu.py`).
E0 checked it against the unmodified evaluator under numba 0.60: all 36 AP values identical.

## E3 effort model (prepared before Stage C)

`experiments/lib/effort.py` (tests: `tests/test_experiments/test_effort.py`); matching rules in its
docstring. Per-class thresholds, defaults: Car tau_match 0.5 / tau_fix 0.7, Pedestrian and Cyclist
0.25 / 0.5 (tau_fix = official KITTI 3D IoU threshold). To do in E3, on the v2 dev split only:
sensitivity of the chosen operating point (score threshold) to tau_match in {0.25, 0.5} (all
classes) x tau_fix shifted by {-0.1, 0, +0.1} from the class defaults; combinations with
tau_fix <= tau_match are invalid and are listed as skipped, not run. Table in
`notebooks/30_effort.ipynb`.

**Effort model v2 (ADR 0032).** v1 charges a wholly missed GT track one operation whatever its
length, which made the minimum-effort rule pick threshold 0.9 on dev. v2
(`experiments/lib/effort_v2.py`, tests `tests/test_experiments/test_effort_v2.py`) derives the cost of
uncovered GT boxes from the annotation tool: predictions first get the tool's initial gap filling
(holes up to `verification.interpolation.MAX_GAP` = 3 frames), and each run of uncovered boxes costs
the minimum number of key boxes (add / copy / edit, one operation each) such that the tool's
interpolation between keys reaches tau_fix. The baseline is the same tool from scratch
(`n_manual_keys`). v1 is kept (`effort.effort_v1`); E2 and E3 report both side by side, dev only.

**Effort model v2.1 (ADR 0034)** adds the track-level alternative of the tool: per GT track, the
cheapest choice of predicted tracks to reject (`reject_track`, one operation each) and draw again
with key boxes instead of fixing them frame by frame (`experiments/lib/effort_v21.py`). E2 and E3
report v1, v2 and v2.1. **Joint grid** (`run_e3_joint_grid.py`, `E3_joint_grid.yaml`): score threshold
x min_hits x max_age on dev; the selection rule (within 2 % of the minimum v2.1 ratio, highest MOTA)
is in the config and was committed before the run; the chosen configuration goes to
`experiments/configs/frozen_test_config.yaml` (status `proposed` until approved).

## Final test run (frozen plan)

`experiments/configs/frozen_test_config.yaml` (status `frozen`, tag `experiments-v2.10`) lists the
only runs on the test split: (a) the configuration chosen by the joint grid rule (clean_666,
threshold 0.6, min_hits 3, max_age 5), (b) the same with clean_1 (seed spread), (c) the default
configuration (clean_666, 0.5 / 3 / 3) as reference, (d) the tau_fix curve of (a).
`run_final_test.py` runs them once (`--final --frozen-from <frozen_from>`); it refuses a plan that
is not frozen, `--set` overrides, another `--frozen-from`, and a second run once a result exists.
Each run is also scored on dev from the cache, with the same code, for the report.

```
python -m experiments.run_final_test --config experiments/configs/frozen_test_config.yaml        --final --frozen-from 20261206-130834_e3_grid_thr0.6_mh3_ma5_a780e2
```

## Overview

| Experiment | Script | Config | Results | Notebook | Thesis output |
|---|---|---|---|---|---|
| E0 env | `run_env_report.py` | `E0_env.yaml` | `results/E0/*_env_*.json` | `00_sanity_checks.ipynb` | – |
| E0 leakage + split | `run_leakage_check.py` | `E0_leakage.yaml` | `results/E0/*_leakage_*.json`, `splits/*.json` | `00_sanity_checks.ipynb` | `tab:e0_tracking_overlap` |
| E0 metric cross-check | `run_metric_crosscheck.py` | `E0_metric_crosscheck.yaml` | `results/E0/*_metric_crosscheck_*.json` | `00_sanity_checks.ipynb` | `tab:e0_metric_crosscheck`, `tab:e0_crosscheck_decomposition`, `tab:e0_metric_sensitivity_*`, `fig e0_metric_crosscheck_diff` |
| E1 tracking | `run_e1_tracking.py` | `E1_tracking.yaml` | `results/E1/*_tracking_*.json`, `*_per_sequence.csv` | `20_tracking.ipynb` | – |
| E1 detection | `run_e1_detection.py` | `E1_detection.yaml` | `results/E1/*_detection_val_*.json` | `10_detectors.ipynb` | – |
| E1 matching check | `run_e1_matching_check.py` | `E1_matching_check.yaml` | `results/E1/*_matching_check_*.json` | `20_tracking.ipynb` | – |
| E2 tracker ablation | `run_e2_tracker_ablation.py` | `E2_tracker_ablation.yaml` | `results/E2/*_e2_*.json`, `*_e2_grid_*.csv` | `20_tracking.ipynb` | – |
| E3 threshold + effort | `run_e3_threshold_effort.py` | `E3_threshold_effort.yaml` | `results/E3/*_e3_*.json`, `*_e3_sweep_*.csv` | `30_effort.ipynb` | – |
| E3 joint grid | `run_e3_joint_grid.py` | `E3_joint_grid.yaml` | `results/E3/*_e3_grid_*.json`, `*_e3_joint_grid_selection_*.json` | `30_effort.ipynb` | – |
| E5 timing | `run_e5_timing.py` | `E5_timing.yaml` | `results/E5/*_timing_*.json` | `99_results_overview.ipynb` | – |
| E4 detectors (val) | `run_e1_detection.py` | `E4_detection.yaml` | `results/E4/*_detection_val_*.json` | `10_detectors.ipynb` | – |
| E4 detectors (7 clean seq.) | `run_e1_tracking.py` | `E4_tracking.yaml` | `results/E4/*_tracking_*.json` | `10_detectors.ipynb` | – |
| Final test | `run_final_test.py` | `frozen_test_config.yaml` | `results/TEST/*_final_test_*.json`, `*_per_sequence.csv` | – | – |
| nuScenes mini conversion (E6, E7) | `run_convert_nuscenes.py` | – | `results/E6/*_nuscenes_conversion_*.json` | – | – |
| E6 nuScenes detection | `run_e6_nuscenes_detection.py` (one model per process) | `E6_nuscenes_detection.yaml` | `results/E6/*_e6_nuscenes_detection_*.json`, `results/E6/README.md` | – | – |
| E7 nuScenes tracking and effort | `run_e7_nuscenes_tracking.py` | `E7_nuscenes_tracking.yaml` | `results/E7/*_e7_nuscenes_tracking_*.json`, `results/E7/README.md` | – | – |
| E8 stage 1, track smoothing (dev) | `run_e8_smoothing.py` (ADR 0036) | `E8_smoothing.yaml`, `E8_smoothing_adr0043.yaml` (recomputation, ADR 0043) | `results/E8/*_e8_smoothing_stage1_*.json`, `results/E8/README.md` (closed after stage 1) | – | – |
| ADR 0043 old -> new | `run_adr0043_compare.py` | – | `results/ADR0043/compare.json`, `results/ADR0043/README.md` | – | – |

## Layout

```
experiments/
  configs/        YAML per experiment
  lib/            shared code (paths, results_io, seeds, envinfo, config, timing, splits, leakage,
                  kitti_eval + rotate_iou_cpu, repo_eval, report, tracking_eval, effort)
  tools/          one-off helpers (reference_kitti_eval.py)
  run_*.py        entry points (python -m experiments.run_...)
splits/           dev/test split + overlap report (versioned)
results/E*/       result JSON files (results/ is git-ignored)
outputs/          figures/, tables/ (git-ignored)
notebooks/        analysis only
tests/test_experiments/
```

## Application defaults and the experiment configs (ADR 0037)

Since ADR 0037 the application and the CLI use score threshold 0.6 and `Tracker(max_age=5)` (the E3
choice, confirmed on test). Experiment configs that used the `Tracker()` defaults pin the values they ran
with (`max_age: 3`), so rerunning them gives the same numbers; `tracker: {}` is not allowed in a config
(`tests/test_experiments/test_defaults_adr0037.py`). "System default" in the notes above means 0.5 /
max_age 3, the defaults when those experiments ran.

## E6–E7: nuScenes v1.0-mini

Plan agreed on 2026-12-06 and 2026-12-07 (ADR 0035). No training and no tuning on mini; fine-tuning on nuScenes is
future work.

* **E6, cross-dataset detection**: clean_666, clean_1 and the zoo detectors (trained on KITTI, no
  overlap with nuScenes), AP40 per class and per distance, on the `raw` and the `aligned` points
  (aligned = z shifted to the KITTI sensor height of 1.73 m and intensity / 255; no training).
* **E7, tracking and effort**: configurations a (0.6 / 3 / 5) and c (0.5 / 3 / 3) of the frozen
  plan, CLEAR MOT, effort v1 / v2 / v2.1.
* **Frames**: `python -m experiments.run_convert_nuscenes` writes every other LIDAR_TOP sweep (~10 Hz,
  the parity that holds every keyframe, one sweep per frame) in the KITTI tracking layout under
  `data/processed/nuscenes_mini/<raw|aligned>/`. GT exists only for the 2 Hz keyframes, and evaluation
  and effort use only those.
* **Units at 10 Hz / 2 Hz**: the tracker's `max_age` and `min_hits` count 10 Hz frames, as on KITTI
  (max_age 5 = 0.5 s, min_hits 3 = 0.3 s). The annotation unit of the effort model is the 2 Hz
  keyframe sequence: `MAX_GAP` = 3 counts keyframes, i.e. 1.5 s (on KITTI 3 frames = 0.3 s), and the
  tool's initial gap filling also runs on the keyframes. **Effort on nuScenes is not directly
  comparable with KITTI.**
* **Field of view**: main view = GT and predictions with box center in the azimuth wedge
  |azimuth| <= 39.75 deg, detector crop `azimuth`; secondary view = 360 degrees without a filter,
  detector crop `none`. The KITTI models' point cloud range covers x >= 0 only, so in the 360 degree
  view the rear half is never detected. The camera FOV mode is not valid on the converted sequences.
* **Classes**: bicycle without rider, police and ambulance vehicles, and evaluated objects without
  LiDAR points are ignore regions (ADR 0035).
* **Data**: v1.0-mini extracted under `data/raw/nuscenes` (`maps/`, `samples/`, `sweeps/`, tables in `v1.0-mini/`).
  Requires `pip install -r experiments/requirements.txt "numpy==1.26.4"` (nuscenes-devkit 1.2.0).

## ADR 0043: scans and labels paired by frame number (`experiments-v2.15`)

KITTI tracking 0001 has no scans 177-180; before `a73f8e9` the evaluation paired scans and labels by
file position, so the labels of 0001 were shifted by 4 frames from frame 177 on. Every result that scores
0001 (E0 7 clean, E1, E2, E3, E4, E8 stage 1, E10 dev) was recomputed on CPU from the cache with new run
ids; the notebooks and `scripts/make_thesis_figures.py` read the new runs. Old -> new and what was not
recomputed: `results/ADR0043/README.md` and `docs/adr/0043-scan-label-pairing-by-frame-number.md`.
