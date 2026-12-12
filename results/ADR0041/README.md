# ADR 0041: hints checked against E10

`check_e10.json`, written by

    python -m scripts.check_hints_e10 --out results/ADR0041/check_e10.json \
           --e1-cache <experiment worktree>/results/E1/cache/clean_666/fov_camera/0001.json

on 2026-12-12 (code of `feature/missed-object-hints` on top of 4e43d7a, not yet committed then:
`git_dirty` true). KITTI tracking training/0001 (dev, 443 frames), model `pointpillars_clean`
(= clean_666, the E10 system), threshold 0.6, tracker min_hits 3 / max_age 5, camera crop,
`hint_min_score` 0.4. The E1 cache file was read only after its metadata matched this repository's
model files and crop (`load_cached_detections` with `cache_meta`: config hash 1325212f227d204d,
checkpoint hash 8a36afd446665503).

| | hints | frames with another count | largest box difference | largest score difference |
|---|---|---|---|---|
| 1. application filter on the E1 cache vs E10 `candidate_a` (s_min 0.4) | 832 / 832 | none | 0 (identical) | 0 |
| 2. detection job, fresh process, cuDNN defaults (as the application runs) | 831 | 7 (56, 92, 135, 274, 281, 309, 350) | 6.24 (another detection) | 5.9e-3 |
| 2'. the same job with `cudnn.benchmark = True` (diagnosis) | 832 | none | 1.84e-4 | 6.0e-5 |

Hints of (1): 545 Car, 236 Pedestrian, 51 Cyclist in 375 of 443 frames.

**Result.** (1) passes: the application's hint function equals E10 source A exactly.
(2) fails the ADR's criterion (same counts, differences <= 1e-4). The job's hint logic is not the
cause; cuDNN is. The E1 cache was made with `cudnn.benchmark = True`, as all experiment runs
(`experiments/lib/seeds.py`), and the application's detector leaves cuDNN at PyTorch's defaults. E4
measured the same effect on 0001 (other cuDNN kernels: score differences up to 0.006 and another raw
box count in 24 of 443 frames). With benchmark on in the job's process (2'), the counts, frames and
classes agree and the scores are within 6e-5; the boxes differ by up to 1.84e-4, the 6th-7th
significant digit E4 saw between processes, slightly above the absolute 1e-4 of the ADR.

In one process, the network run at 0.4 and at 0.6 (and at 0.1) gives the same detections >= the higher
bound bit for bit (gpu test `test_proposals_of_a_run_at_the_hint_bound_equal_a_run_at_the_threshold`
and the diagnosis on frames 0, 56, 92, 135, 274, 281, 309, 350), so the single pass of ADR 0041 does
not change the proposals. Accepted by the user on 2026-12-12 as described, with no change to the
application; see `docs/known_issues.md`.
