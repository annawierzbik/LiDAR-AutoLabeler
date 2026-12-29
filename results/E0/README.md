# E0 result files

One JSON per run (experiments/README.md). Caches (`cache/`) are not committed. Two groups:

* **Before the rebuild** (2026-10-28 ... 2026-11-08, code `ab07700` with uncommitted changes, main
  checkout): detector wrapper without a point crop (FOV `none`; the crop did not exist yet), detections
  cached without metadata. Kept as the "old" column of the E0 audit; notebooks use them only where they
  say so explicitly.
* **Experiments worktree** (2026-12-05, tags `experiments-v2` / `-v2.1` / `-v2.2`, clean tree):
  written in `C:\Users\aniaw\LiDAR-AutoLabeler-exp\results\E0\` and copied here unchanged.

## Runs of 2026-12-05

| file | tag | what it is |
|---|---|---|
| `20261205-141503_metric_crosscheck_5d22ae.json` | v2 | step 1: cross-check on v2 with `tracking_dev.detector_fov=none`, to reproduce the old run (all 294 numeric values equal to `20261028-170718_metric_crosscheck_7a2cdb.json`) |
| `attribution/20261205-141520_metric_crosscheck_647288.json` | v2 **with the pre-fix IoU cache patched in memory** | step 1 attribution of fix 0a956c6 (`repo_eval._PAIRS` keyed by `id()`); the recorded commit is the tag, but the code that ran was not; identical to the two runs above |
| `20261205-142405_metric_crosscheck_fdf506.json` | v2.1 | same as `5d22ae` after the metadata change; identical values |
| `20261205-143050_tracking_zoo_107d5f.json` | v2.1 | step 2: zoo, 14 excluded sequences, FOV camera |
| `20261205-143257_tracking_full_666_78db33.json` | v2.1 | step 2: full_666, 14 excluded sequences, FOV camera |
| `20261205-143423_tracking_clean_666_61dde3.json` | v2.1 | step 2: clean_666, 14 excluded sequences, FOV camera |
| `20261205-143555_tracking_zoo_c62091.json` | v2.1 | **MISTAKEN RUN, not part of the plan**: meant to be clean_666 on v2 all, but the second `--set` replaced the first (`--set` takes several values after one flag), so it is **zoo** on all 21 v2 sequences. The values are valid for zoo; do not use it as the clean_666 v2-all run |
| `20261205-143825_metric_crosscheck_52f00d.json` | v2.1 | step 2: cross-check with `tracking_dev.detector_fov=auto` (camera); only the `tracking_dev` part differs from the runs above |
| `20261205-144231_tracking_clean_666_daa199.json` | v2.1 | step 2: clean_666, all 21 v2 sequences, FOV camera (the intended run) |
| `20261205-153652_tracking_full_666_58b787.json` | v2.2 | leakage control: full_666 on the 7 sequences seen by neither model (0001 0004 0007 0008 0015 0019 0020), FOV camera |
| `20261205-153837_tracking_clean_666_4a0b80.json` | v2.2 | leakage control: clean_666 on the same 7 sequences |

All tracking runs: raw detections >= 0.1, tracker and detection AP at 0.5, match IoU 0.3, default
tracker, models trained with seed 666 (the only seed trained); `seed: 0` in the files is the seed of the
evaluation run.

## Second training seed of clean_666 (seed 1), 2026-12-05/06, tag `experiments-v2.5`

| file | what it is |
|---|---|
| `20261206-031014_train_seed1_be308c.json` | training of `pointpillar_train_clean` with seed 1, **resumed part only: epochs 21-80** (`wall_s` 6844 s) |
| `20261206-050422_val_clean_1_c3236b.json` | `tools/test.py` on KITTI object val, final weights of seed 1 |
| `20261206-050720_tracking_clean_1_28ae45.json` | seed 1 on the 14 excluded sequences, FOV camera (same settings as `61dde3`) |
| `20261206-050922_tracking_clean_1_4ef157.json` | seed 1 on the 7 clean sequences, FOV camera (same settings as `4a0b80`) |

**Missing time of epochs 1-20.** The first part of the seed-1 training (start 2026-12-05 16:25:57) was
stopped on request after checkpoint 20 was written, so its launcher never wrote a result JSON. Its
time is therefore not in any file here. The OpenPCDet log outside the repository
(`OpenPCDet/output/kitti_models_clean/pointpillar_train_clean/seed1/train_20261205-162603.log`)
shows 38 min 30 s of training for epochs 1-20 (16:26:03 to 17:04:34). The total training time of
seed 1 is therefore about 38.5 min + 114.1 min = ~152.6 min, split over two processes; it is not
comparable with the single uninterrupted seed-666 training. The training config hash was the same
before and after the resume (`32a10ac97f0518ce`), and `seed: 1` is recorded in the file.

## ADR 0043: recomputed 2026-12-28/29 (`experiments-v2.15`)

Scans and labels are now paired by the frame number from the file name; KITTI 0001 has no scans
177-180, so its labels were shifted by 4 frames from frame 177 on. Recomputed on CPU from the cache, code
`a73f8e9`, new run ids, the files above stay as they were. Only 0001 changes. Old -> new for every value:
`results/ADR0043/` (README, compare.json).

| new run | replaces |
|---|---|
| `20261228-175015_tracking_clean_666_2c8d2e.json` | `4a0b80` (7 clean; MOTA 49.94 -> 56.42 %) |
| `20261228-175041_tracking_full_666_b0c1a7.json` | `58b787` (7 clean; MOTA 52.53 -> 58.99 %) |
| `20261228-175105_tracking_clean_1_d40617.json` | `4ef157` (7 clean; MOTA 49.01 -> 55.53 %) |

Not recomputed: `daa199` and `c62091` (all 21 sequences; the 14 overlapping ones have only caches without
metadata, ADR 0028), `44bea1`. The 14-sequence runs contain no 0001 and are unaffected.
