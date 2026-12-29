# E1 result files

Written in `C:\Users\aniaw\LiDAR-AutoLabeler-exp\results\E1\` and copied here unchanged. Caches
(`cache/`) and the per-sequence CSVs are not committed (the CSVs repeat `metrics.per_sequence`).
Each `<run_id>.start.json` is the start record of the run (git, OpenPCDet git, config, nvidia-smi).
Protocol: ADR 0029. Main model: clean_666, FOV camera (experiments/README.md, "Model choice").

| file | tag | what it is |
|---|---|---|
| `20261205-154751_tracking_clean_666_d7fa3e.json` | v2.3 | sanity check, sequence 0001 only |
| `20261205-160201_tracking_clean_666_de05c5.json` | v2.4 | control on 0001 after the tracker options; identical to `d7fa3e`. `dirty: true` only because of untracked `results/E1/` (fixed in v2.4.1) |
| `20261205-160418_tracking_clean_666_0d01cc.json` | v2.4.1 | same control on 0001; identical to `d7fa3e` |
| `20261205-160436_tracking_clean_666_3115f2.json` | v2.4.1 | **E1 tracking, full dev split** (main result) |
| `20261205-160623_matching_check_b0a783.json` | v2.4.1 | greedy vs Hungarian CLEAR MOT on dev: 0.0 pp, 0 frames differ |
| `20261205-160657_detection_val_clean_666_d23a49.json` | v2.4.1 | E1 detection on KITTI object val (official R40, repo AP40, distance bins) |
| `20261205-161102_tracking_zoo_2e2f4d.json` | v2.4.1 | reference: zoo on the 7 clean sequences |
| `20261205-161251_tracking_full_666_026284.json` | v2.4.1 | reference: full_666 on the 7 clean sequences |
| `20261205-161505_tracking_clean_666_9f0223.json` | v2.5 | clean_666 on the 7 clean sequences (rerun: the queue call lacked `--set`; tracking code unchanged between v2.4.1 and v2.5) |
| `20261206-051141_tracking_clean_1_0cd3de.json` | v2.5 | seed 1 of clean_666, full dev split |
| `20261206-051327_detection_val_clean_1_77d6e6.json` | v2.5 | seed 1 of clean_666, detection on val |

## Detection nondeterminism (E0 vs E1 on the 7 clean sequences)

clean_666 on the 7 clean sequences gave 14899 matches (MOTA 49.94) in one run and 14901 (MOTA
49.95) in another: 2 matches, 0.01 pp. The runs set `torch.backends.cudnn.benchmark = True`
(`experiments/lib/seeds.set_seeds`, default `deterministic=False`). With benchmark on, cuDNN times
several convolution algorithms when a process first sees an input shape and keeps the fastest; the
choice can differ between processes (timing noise, GPU state), and different algorithms round
differently. That is the likely cause of the 2-match difference. Measured in E4
(`results/E4/20261206-135243_nondeterminism_clean_666_50f109.json`, sequence 0001, 443 frames):
two benchmark runs in one process and the E4 cache from an earlier process were identical bit for
bit, so this check did not reproduce a difference between processes. A later process (the dev-only
smoke test of `run_final_test.py` at `dee6c85`, 0001 detected again with clean_666 and clean_1) did:
every one of the 443 frames differed from the E1 and E4 caches in the float values (e.g. score
0.9520682 vs 0.9520695, coordinates in the 6th-7th digit), the box count was equal in every frame,
and on 0001 CLEAR MOT, AP40 and the effort v2.1 cost at 0.6 / 3 / 5 and 0.5 / 3 / 3 were identical.
Switching the algorithms
(deterministic cuDNN instead of benchmark) changed every frame slightly (largest score difference
0.006), the number of raw boxes in 24 of 443 frames (10630 vs 10622), and after tracking at 0.5 one
false positive (1003 vs 1004; MOTA 13.07 vs 13.03 %, matches unchanged at 1371). From
`experiments-v2.10` on, every result file records the cuDNN flags set at the start
(`seeds.cudnn_benchmark`, `seeds.cudnn_deterministic`) and those in force at the end
(`environment.cudnn_at_finish`).

## ADR 0043: recomputed 2026-12-28/29 (`experiments-v2.15`)

Scans and labels are now paired by the frame number from the file name; KITTI 0001 has no scans
177-180, so its labels were shifted by 4 frames from frame 177 on. Recomputed on CPU from the cache, code
`a73f8e9`, new run ids, the files above stay as they were. Only 0001 changes. Old -> new for every value:
`results/ADR0043/` (README, compare.json).

| new run | replaces |
|---|---|
| `20261228-175133_tracking_clean_666_a38636.json` | `3115f2` (dev; MOTA 51.52 -> 58.23 %) |
| `20261228-175202_tracking_clean_1_1356fb.json` | `0cd3de` (dev; MOTA 51.99 -> 58.74 %) |
| `20261228-175327_tracking_clean_666_ddcc02.json` | `9f0223` (7 clean) |
| `20261228-175258_tracking_full_666_97b5e9.json` | `026284` (7 clean) |
| `20261228-175230_tracking_zoo_7d0495.json` | `2e2f4d` (7 clean) |
| `20261228-175357_matching_check_eb358b.json` | `b0a783` (greedy = Hungarian again, 58.23 %) |

Not recomputed: the 0001-only sanity runs `d7fa3e`, `de05c5`, `0d01cc`.
