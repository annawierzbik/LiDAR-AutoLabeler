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
