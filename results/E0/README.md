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
