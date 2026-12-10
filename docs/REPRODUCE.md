# Reproducing the tables and figures of the thesis

Two levels:

1. **From the committed result files** (CPU only, about 10 s): every table in `tables/`, every
   figure in `figures/` and `figures/thesis/`. This is the normal path; section 1.
2. **From scratch** (data, weights, GPU): the result files themselves, experiments E0 to E8 and the
   test run; sections 2 to 5. Afterwards level 1 turns them into tables and figures.

Experiment details stay where they are documented: `experiments/README.md` (framework, leakage
protocol, model choice), the ADRs in `docs/adr/` and the README of each `results/<E>/` folder.

## 1. Tables and figures from the result files (no GPU)

```powershell
pip install -r requirements.txt -r experiments/requirements.txt "numpy==1.26.4"
$env:CUDA_VISIBLE_DEVICES = ""               # optional: make sure no GPU is used
python -m scripts.run_result_notebooks       # tables/*.tex and figures/*.pdf
python -m scripts.make_thesis_figures        # figures/thesis/*.pdf and figures/thesis/README.md
```

* `scripts/run_result_notebooks.py` executes the four result notebooks (`10_detectors`,
  `20_tracking`, `30_effort`, `99_results_overview`) with nbclient, with `LIDAR_EXP_RESULTS` set to this
  repository's `results/`; the notebooks write the tables and figures, the `.ipynb` files are not
  rewritten. Without `LIDAR_EXP_RESULTS` a notebook opened by hand reads the experiments worktree's
  `results/` (`../LiDAR-AutoLabeler-exp/results`, `experiments/lib/nbstyle.py`), which a fresh clone
  does not have: set it first (`$env:LIDAR_EXP_RESULTS = "$PWD\results"`).
* `scripts/make_thesis_figures.py` reads `<repo>/results` by default (`--results` to change).
* Neither runs a model or reads a detection cache; both read only `results/E*/*.json` and
  `results/TEST/*.json`. The runner fails if a notebook imports torch.
* `notebooks/00_sanity_checks.ipynb` is not part of the thesis output.

**Checked on a clean clone** (2026-12-10, `git clone` of this commit into an empty folder, the venv
of the main checkout, `CUDA_VISIBLE_DEVICES=""`, the two commands above): the four notebooks and the
figure script ran without error in about 10 s, `torch` was never imported in any notebook kernel or in
the script, and every regenerated file in `tables/`, `figures/` and
`figures/thesis/` was byte-identical to the committed one (`git status`: only line endings of
`figures/thesis/README.md` under `core.autocrlf`, no content change). The figure script also gives
byte-identical PDFs when it reads the experiments worktree's `results/` instead.

## 2. Environment of the runs

Recorded in every result file (`environment`, `git`, `openpcdet_git`); the runs used:

| item | version |
|---|---|
| OS | Windows 11 (10.0.26200), PowerShell |
| GPU | NVIDIA GeForce RTX 4070, 12 GB (driver 610.88 at E8), CUDA 12.4, cuDNN 9.1 |
| Python | 3.11.9, venv in `venv/` |
| PyTorch | 2.6.0+cu124 |
| spconv / cumm | 2.3.6 / 0.4.11 |
| numpy / scipy / numba | 1.26.4 / 1.17.1 / 0.68.0 |
| matplotlib | 3.11.2 |
| OpenPCDet | commit `233f849`, with `openpcdet_windows_fixes.patch` (repository root) applied, built in place (`pcdet 0.6.0+233f849`) |
| nuScenes devkit | 1.2.0 (E6, E7 conversion) |

* Install: `pip install -r requirements.txt -r experiments/requirements.txt "numpy==1.26.4"`;
  OpenPCDet and its CUDA extensions following the OpenPCDet install guide (README, section
  "Instalacja"), then `git apply openpcdet_windows_fixes.patch` inside `OpenPCDet/`.
* OpenPCDet's KITTI evaluator does not import with numba 0.68 (`experiments/README.md`, section E0);
  the experiments use `experiments/lib/kitti_eval.py` (CPU port of `rotate_iou`). E0 checked it against
  the unmodified evaluator under numba 0.60: all 36 AP values identical.
* The runs used a separate worktree at a fixed tag (`experiments/README.md`, "Code version and shared
  resources"). Each result file records its commit (`git.commit`, `dirty`); the notebooks print it.
  For an exact rerun, check out that commit. With the current code, the experiment configs pin the
  tracker values they ran with (ADR 0037); checked by recomputation for E2 `default` and E3 `thr0.5`.
* Detection on GPU is not bit-reproducible across processes: identical within a process and against
  an earlier cache with cuDNN benchmark; another process differed in the 6th to 7th digit without
  changing any count on 0001; deterministic cuDNN changed counts (`results/E4/README.md`,
  `results/E1/README.md`). Rerunning detection can therefore shift numbers slightly; reusing the
  caches (ADR 0028) does not.

## 3. Data and weights

| what | where | used by |
|---|---|---|
| KITTI object (training/testing, ImageSets, `devkit_object`, road planes `training/planes`) | `OpenPCDet/data/kitti/` | training, E0, E1, E4 (val) |
| OpenPCDet infos | `cd OpenPCDet; python -m pcdet.datasets.kitti.kitti_dataset create_kitti_infos tools/cfgs/dataset_configs/kitti_dataset.yaml` (about 2.5 min) | training, val |
| KITTI tracking (velodyne, calib, label_02) | `data/raw/training`, `data/raw/testing` | E0 to E5, E8, TEST |
| nuScenes v1.0-mini | `data/raw/nuscenes` (converted to `data/processed/nuscenes_mini` by `run_convert_nuscenes`) | E6, E7, E8 (nuScenes part) |
| splits | `splits/kitti_tracking_dev_test_v2.json` (committed; v2 dev 11 / test 10 sequences), `ImageSets/train_clean.txt` from `run_clean_train_split` | everything after E0 |

Weights (`experiments/configs/*.yaml`, `weights:`):

| model | file | origin |
|---|---|---|
| `clean_666` (main model) | `OpenPCDet/output/kitti_models_clean/pointpillar_train_clean/seed666/pointpillar_train_clean_seed666.pth` | trained here: `train_pointpillar_clean.yaml` (train_clean, seed 666) |
| `clean_1` (seed spread) | `.../pointpillar_train_clean/seed1/pointpillar_train_clean_seed1.pth` | trained here: same config, `--set seed=1 tag=seed1` |
| `full_666` (leakage control) | `.../pointpillar_train_full/seed666/pointpillar_train_full_seed666.pth` | trained here: `train_pointpillar_full.yaml` (full train, seed 666) |
| `zoo`, `second`, `pv_rcnn`, `voxel_rcnn_car` | `checkpoints/pointpillar_7728.pth`, `checkpoints/model_zoo/*.pth` | OpenPCDet model zoo; links and sha256 in `experiments/configs/model_zoo_sources.yaml` (ADR 0033) |

Weights, datasets and detection caches are not in the repository.

## 4. Order of the runs, GPU, time on the RTX 4070

All commands from the repository root with the venv active; `--config experiments/configs/<file>`.
Results go to `results/<E>/<run_id>.json` (plus `.start.json`); detection caches to
`results/<E>/cache/` (not committed). Later steps read the caches of earlier ones, so the order
matters. "GPU" = needs CUDA and the weights; "CPU" = reads caches or result files only.

Times: as recorded in the result files (`timing`, training `wall_s`, `epoch_durations_s`), or, marked
"≈ queue", the span between the start of the first and of the next run of the same queue (run ids are
start times; an upper bound, CPU steps were queued back to back). Not recorded: "–".

| step | command (script, config) | GPU | time on the RTX 4070 |
|---|---|---|---|
| E0 environment | `run_env_report` `E0_env.yaml` | no | < 10 s (`experiments/README.md`) |
| E0 leakage check (tracking frames vs object split) | `run_leakage_check` `E0_leakage.yaml` | no | 60 s (`total_s`) |
| E0 clean train split | `run_clean_train_split` `E0_clean_train_split.yaml` | no | – |
| E0 tracking split v2 | `run_make_tracking_split` `E0_split_v2.yaml` | no | – |
| training clean_666 | `run_train_detector` `train_pointpillar_clean.yaml` | yes | ≈ 2.6 h (median epoch 118 s × 80 epochs); the run's `wall_s` (3359 s) does not cover the whole training |
| training clean_1 | same, `--set seed=1 tag=seed1` | yes | ~152.6 min in two processes (`results/E0/README.md`) |
| training full_666 | `run_train_detector` `train_pointpillar_full.yaml` | yes | 13 891 s ≈ 3.9 h (`wall_s`) |
| E0 val, `tools/test.py` per model | `run_eval_detector_val` `E0_leakage_val.yaml --set model=<m>` | yes | 77 to 108 s test.py + 85 to 104 s evaluation per model |
| E0 tracking leakage control per model | `run_model_tracking_eval` `E0_leakage_tracking.yaml --set model=<m>` (14 overlapping / 7 clean sequences) | yes | detection 65 to 115 s per model and set |
| E0 metric cross-check | `run_metric_crosscheck` `E0_metric_crosscheck.yaml` | yes (3 dev sequences, then cached) | 88 to 101 s OpenPCDet evaluator + 76 to 90 s decomposition, ≈ 4 to 6 min |
| E1 detection on val | `run_e1_detection` `E1_detection.yaml` (seed 1: `--set model=clean_1` with a `models.clean_1` entry, see below) | yes | 72 to 84 s detection + 122 to 123 s evaluation |
| E1 tracking (dev; 7 clean sequences for clean_666, full_666, zoo) | `run_e1_tracking` `E1_tracking.yaml` (`--set model=... sequences=...`, `results/E1/README.md`) | yes, then cache | 76 to 83 s detection + 4 to 6 s tracker per run |
| E1 greedy vs Hungarian check | `run_e1_matching_check` `E1_matching_check.yaml` | no | – |
| E5 timing | `run_e5_timing` `E5_timing.yaml` | yes (detection is what is timed, no cache) | 92 s (`total_s`) |
| E2 tracker ablation (13 variants) | `run_e2_tracker_ablation` `E2_tracker_ablation.yaml` | no | ≈ 16 min (queue) |
| E3 threshold sweep and sensitivity | `run_e3_threshold_effort` `E3_threshold_effort.yaml` | no | ≈ 15 min (queue) |
| E3 joint grid (24 configurations) and selection | `run_e3_joint_grid` `E3_joint_grid.yaml` | no | ≈ 20 min: 24 runs started 13:01:24 to 13:21:17, about 50 s each |
| E4 detection on val (5 models) | `run_e1_detection` `E4_detection.yaml --set model=<m>` | yes | 65 to 299 s detection + 59 to 115 s evaluation per model; ≈ 21 min (queue) for all five |
| E4 tracking, 7 clean sequences (5 models) | `run_e1_tracking` `E4_tracking.yaml --set model=<m>` | yes, then cache | 71 to 326 s detection per model; ≈ 19 min (queue) |
| E4 nondeterminism | `run_e4_nondeterminism` `E4_nondeterminism.yaml` | yes | – |
| E4 threshold sweep (5 models, `run_models` of the config, one file per model) | `run_e4_threshold_sweep` `E4_threshold_sweep.yaml` | no | ≈ 10 to 13 min per model (queue) |
| **test run** (frozen plan, once) | `run_final_test` `frozen_test_config.yaml --final --frozen-from 20261206-130834_e3_grid_thr0.6_mh3_ma5_a780e2` | yes for the test sequences not in the cache | – |
| post-hoc analysis of the test run | `run_posthoc_test` `frozen_test_config.yaml --final-run 20261206-145141_final_test_d6bcdd` | no | – |
| E6 nuScenes conversion | `run_convert_nuscenes` | no | – |
| E6 nuScenes detection, **one model per process** | `run_e6_nuscenes_detection` `E6_nuscenes_detection.yaml --set run_models=[<m>]` | yes | detection 86 to 443 s per model (`timing.detection`; 0 s where read from the cache) |
| E7 nuScenes tracking and effort | `run_e7_nuscenes_tracking` `E7_nuscenes_tracking.yaml` | no (E6 cache) | – |
| E8 stage 1 smoothing | `run_e8_smoothing` `E8_smoothing.yaml` | no (E1 and E6 caches) | 16 min (file times of the run) |

Notes:
* The exact configuration of every run, `--set` overrides included, is stored in its result file
  (`config`); rerun from that. Example: the E1 seed-1 runs added `models.clean_1` (the clean_1 entry of
  `E6_nuscenes_detection.yaml`) and `model=clean_1` to `E1_detection.yaml` / `E1_tracking.yaml`.
* One model per process wherever detectors change (E6 note, `docs/known_issues.md`: global OpenPCDet
  `cfg`); never two GPU jobs at once.
* E2, E3, E4 sweep, E7, E8 fail without the caches of E1, E4 tracking and E6 (nothing is detected
  there). The test run refuses unless the plan is `frozen`, and refuses a second run once
  `results/TEST/*_final_test_*.json` exists: rerunning it in a fresh `results/` is a reproduction of
  the single evaluation, not a new use of the test split.
* E8 stage 2 was not run (ADR 0036). Selections were made by rules committed before the runs (E3: ADR
  0034, E8: ADR 0036); reproducing does not redo any choice.

## 5. Every table and figure: notebook or script and result files

Paths relative to `results/`. Tables are written by `experiments.lib.nbstyle.write_table`, figures by
`save_pdf` (notebooks) or `scripts/make_thesis_figures.py`.

### Tables (`tables/*.tex`)

| table | written by | result files |
|---|---|---|
| `e1_val_official_r40` | `10_detectors` | `E1/20261205-160657_detection_val_clean_666_d23a49`, `E1/20261206-051327_detection_val_clean_1_77d6e6` |
| `e1_val_testpy_vs_wrapper` | `10_detectors` | the two E1 files above, `E0/20261029-021254_val_clean_666_1b274f`, `E0/20261206-050422_val_clean_1_c3236b` |
| `e1_val_repo_ap40` | `10_detectors` | the two E1 val files above |
| `e4_val` | `10_detectors` | `E4/*_detection_val_*` (5 models: `120531_..._clean_666_f4a6b8`, `120845_..._zoo_614a30`, `115033_..._second_837426`, `115441_..._pv_rcnn_ba6d01`, `120101_..._voxel_rcnn_car_d255d4`; all `20261206-`) |
| `e4_clean7_tracking` | `10_detectors` | `E4/*_tracking_*` (5 models, `20261206-121145` to `-122722`) and `E4/*_threshold_sweep_*` (point 0.5) |
| `e4_threshold_oracle` | `10_detectors` | `E4/*_threshold_sweep_*` (`20261206-135335_..._clean_666_ef155c`, `140622_..._zoo_402086`, `141704_..._second_e82b61`, `142846_..._pv_rcnn_c9ec10`, `143904_..._voxel_rcnn_car_7127e9`) |
| `e1_dev_clear_mot` | `20_tracking` | `E1/20261205-160436_tracking_clean_666_3115f2`, `E1/20261206-051141_tracking_clean_1_0cd3de` |
| `e1_dev_per_sequence` | `20_tracking` | `E1/20261205-160436_tracking_clean_666_3115f2` |
| `e1_clean7_reference` | `20_tracking` | `E1/20261205-161505_tracking_clean_666_9f0223`, `E1/20261205-161251_tracking_full_666_026284`, `E1/20261205-161102_tracking_zoo_2e2f4d` |
| `e2_effort_models` | `30_effort` | the 13 `E2/*_e2_*` runs of grid `20261206-123053_e2_grid_5b349c` (`20261206-123056_e2_default_a0e231` to `20261206-124455_e2_motion_model=static_adb40c`) |
| `e3_threshold_effort_models` | `30_effort` | the 9 `E3/*_e3_thr*` runs of sweep `20261206-124641_e3_sweep_5c7be0` (`20261206-124644` to `-125608`) |
| `e3_effort_sensitivity` | `30_effort` | `E3/20261206-125752_e3_effort_sensitivity_v1_06fa56`, `..._v2_b34977`, `..._v2.1_07fe90` |
| `e3_joint_grid` | `30_effort` | `E3/20261206-135205_e3_joint_grid_selection_f47803` (its 24 grid runs `20261206-130124` to `-132117` are checked) |
| `e3_joint_grid_stability` | `30_effort` | `E3/20261206-135205_e3_joint_grid_selection_f47803` |
| `test_vs_dev` | `30_effort` and `99_results_overview` (same content) | `TEST/20261206-145141_final_test_d6bcdd` |
| `posthoc_test_per_sequence`, `posthoc_test_aggregates`, `posthoc_test_per_class` | `99_results_overview` | `TEST/20261206-160807_posthoc_analysis_7067e8` |
| `e0_leakage_gap` | `99_results_overview` | `E0/20261029-021254_val_clean_666_1b274f`, `E0/20261029-021601_val_full_666_7136c1`, `E0/20261205-143423_tracking_clean_666_61dde3`, `E0/20261205-143257_tracking_full_666_78db33`, `E0/20261205-153837_tracking_clean_666_4a0b80`, `E0/20261205-153652_tracking_full_666_58b787` |
| `seed_spread` | `99_results_overview` | the clean_666 files of `e0_leakage_gap`, `E0/20261206-050422_val_clean_1_c3236b`, `E0/20261206-050720_tracking_clean_1_28ae45`, `E0/20261206-050922_tracking_clean_1_4ef157`, `E1/20261205-160436_tracking_clean_666_3115f2`, `E1/20261206-051141_tracking_clean_1_0cd3de` |
| `e5_warm_per_frame` | `99_results_overview` | `E5/20261205-162355_timing_clean_666_aea19d` |

### Figures (`figures/*.pdf`, notebooks)

| figure | written by | result files |
|---|---|---|
| `e1_car_ap40_distance` | `10_detectors` | the two E1 val files of `e1_val_official_r40` |
| `e4_threshold_sweep` | `10_detectors` | the five `E4/*_threshold_sweep_*` files |
| `e1_dev_mota_per_sequence` | `20_tracking` | the two E1 dev files of `e1_dev_clear_mot` |
| `e3_threshold_effort_models` | `30_effort` | the E3 sweep `20261206-124641_e3_sweep_5c7be0` |
| `e3_effort_vs_tau_fix`, `e3_joint_grid` | `30_effort` | `E3/20261206-135205_e3_joint_grid_selection_f47803` |
| `test_effort_vs_tau_fix` | `30_effort` | `TEST/20261206-145141_final_test_d6bcdd` |
| `e0_leakage_vs_seed_car` | `99_results_overview` | the nine E0 files of `e0_leakage_gap` and `seed_spread` |
| `e5_warm_steps` | `99_results_overview` | `E5/20261205-162355_timing_clean_666_aea19d` |
| `posthoc_test_a_vs_c` | `99_results_overview` | `TEST/20261206-160807_posthoc_analysis_7067e8` |

### Thesis figures (`figures/thesis/*.pdf`, `scripts/make_thesis_figures.py`)

Polish versions of the ten figures above (same names, same result files) and three new ones:
`e6_car_bev_ap40_distance` (the six `E6/*_e6_nuscenes_detection_*` files), `e7_car_distance_effort_mota`
(`E7/20261208-230846_e7_nuscenes_tracking_3d1580`), `e8_effort_vs_tau_fix_smoothing`
(`E8/20261209-194121_e8_smoothing_stage1_65ff48`). `figures/thesis/README.md`, written by the script,
describes each figure and lists exactly the files it read.
