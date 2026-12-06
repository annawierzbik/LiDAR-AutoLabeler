# TEST: the single evaluation of the test split (final numbers)

Written in `C:\Users\aniaw\LiDAR-AutoLabeler-exp\results\TEST\` and copied here unchanged; the
per-sequence CSV is committed because it is the per-sequence table of the plan. These numbers are
final: nothing in them is changed or re-run.

| | |
|---|---|
| run id | `20261206-145141_final_test_d6bcdd` |
| code | `experiments-v2.10` = `e8482a2`, not dirty |
| command | `python -m experiments.run_final_test --config experiments/configs/frozen_test_config.yaml --final --frozen-from 20261206-130834_e3_grid_thr0.6_mh3_ma5_a780e2` |
| plan | `experiments/configs/frozen_test_config.yaml`, status frozen, committed and tagged before the run |
| split | test of `splits/kitti_tracking_dev_test_v2.json` (10 sequences, 19347 GT objects) |
| cuDNN | benchmark on, deterministic off (start and end of the run) |

The plan, and only it: (a) clean_666, score threshold 0.6, min_hits 3, max_age 5, the configuration
chosen on dev by the joint grid rule (ADR 0034); (b) the same with clean_1 (seed spread); (c) the
default configuration 0.5 / 3 / 3 with clean_666 as reference; (d) the tau_fix curve of (a). Every
run is also scored on dev from the cache with the same code; for (a) and (c) these dev numbers are
identical to the grid runs they were frozen from (`dev_matches_dev_run: true`).

| run | split | MOTA | IDS | FRAG | effort v1 | v2 | v2.1 |
|---|---|---|---|---|---|---|---|
| a | test | 48.33 | 80 | 872 | 0.4741 | 0.7471 | 0.6745 |
| a | dev | 50.77 | 43 | 633 | 0.4066 | 0.8079 | 0.7028 |
| b | test | 48.67 | 89 | 903 | 0.4666 | 0.7693 | 0.6803 |
| b | dev | 51.06 | 45 | 684 | 0.4106 | 0.8437 | 0.7201 |
| c | test | 50.43 | 110 | 791 | 0.4326 | 0.7882 | 0.6900 |
| c | dev | 51.52 | 78 | 567 | 0.4037 | 0.8577 | 0.7285 |

**Sequence 0019** is in the test split and is one of the 7 clean sequences, so clean_666 (and the E4
detectors) had already been evaluated on it as a reference with the default configuration (E1, E4).
Nothing was chosen on it. It holds 7323 of the 19347 test GT objects (38 %).

**Detections.** clean_666 on 0019 came from the E1 detection cache written for that reference run
(same model, weights and crop). The other 9 test sequences of clean_666 and all 10 of clean_1 were
detected in this run (GPU) and cached. Detections from different processes can differ in the 6th-7th
digit (cuDNN benchmark; `results/E1/README.md`); on the dev sequence 0001 such a difference changed
no tracking or effort count.

Post-hoc analyses of these numbers (not pre-registered, not used for any choice) are in separate
files tagged `posthoc_analysis`.
