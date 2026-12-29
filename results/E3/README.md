# E3 result files

Tag `experiments-v2.5`, dev split, clean_666, FOV camera, default tracker. One JSON per score
threshold (0.1 ... 0.9) and one for the sensitivity of the effort model to tau_match / tau_fix. The
sweep CSV is not committed. Protocol: ADR 0031.

These files use the **effort model v1**, in which a missed track costs one operation whatever its
length. Under that model the minimum-effort rule picked threshold 0.9 (MOTA 24.40); this is an
artefact of the model, not a recommended operating point. A recomputation with the later effort
model is in separate files.

## Recomputation with the effort models v1, v2 and v2.1 (`experiments-v2.8`)

* `20261206-1246*` ... `20261206-1256*`: score thresholds 0.1 ... 0.9 (sweep id
  `20261206-124641_e3_sweep_5c7be0`), default tracker, each with v1, v2 and v2.1. Minimum effort:
  v1 at 0.9 (0.3829, the v1 artefact), v2 at 0.7 (0.7855), v2.1 at 0.7 (0.7001).
* `*_e3_effort_sensitivity_{v1,v2,v2.1}_*`: tau_match / tau_fix sensitivity at each model's
  operating point (0.9 for v1, 0.7 for v2 and v2.1). The manual baseline of v2 / v2.1 is recomputed
  for every tau_fix (5907 / 5945 / 6071 key boxes for tau_fix shifted by -0.1 / 0 / +0.1).

## Joint grid (`experiments-v2.8`, ADR 0034)

* `*_e3_grid_thr<t>_mh<h>_ma<a>_*` (24 files): score threshold {0.5, 0.6, 0.7, 0.8} x min_hits
  {3, 5} x max_age {2, 3, 5}, default association, dev, effort v1 / v2 / v2.1.
* `20261206-135205_e3_joint_grid_selection_f47803.json`: rule (from `E3_joint_grid.yaml`, committed
  before the run), chosen configuration, all rows, stability (other tolerances, leave one dev
  sequence out, tau_fix +-0.1) and the curve of assisted cost and manual baseline over tau_fix.
  The grid CSV is not committed.
* Chosen: threshold 0.6, min_hits 3, max_age 5: effort v2.1 0.7028 (minimum 0.6984 at 0.7 / 3 / 5;
  12 of 24 configurations within 2%), MOTA 50.77, IDS 43. Proposed in
  `experiments/configs/frozen_test_config.yaml` (status proposed).

## ADR 0043: recomputed 2026-12-28/29 (`experiments-v2.15`)

Scans and labels are now paired by the frame number from the file name; KITTI 0001 has no scans
177-180, so its labels were shifted by 4 frames from frame 177 on. Recomputed on CPU from the cache, code
`a73f8e9`, new run ids, the files above stay as they were. Only 0001 changes. Old -> new for every value:
`results/ADR0043/` (README, compare.json).

* Threshold sweep `20261228-181231_e3_sweep_5e5d4c` (replaces `5c7be0`); minima unchanged (v1 0.9, v2 and v2.1 0.7, MOTA 0.5).
* Sensitivity `4a8877` (v1), `653604` (v2), `413c94` (v2.1), replace `06fa56`, `b34977`, `07fe90`.
* Joint grid `20261228-192725_e3_joint_grid_selection_4debfa` (replaces `f47803`): the rule chooses the same
  **0.6 / 3 / 5** (`20261228-183746_e3_grid_thr0.6_mh3_ma5_ecbfb4`; MOTA 50.77 -> 57.07 %, v2.1 0.7028 -> 0.6599);
  leave-one-sequence-out unchanged; tolerance 0.03: 0.5/5/5 -> 0.5/5/3. Configuration and test unchanged.
