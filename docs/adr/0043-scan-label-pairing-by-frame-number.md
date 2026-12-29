# 0043 Pairing LiDAR scans with KITTI labels by frame number

Status: **accepted** (user request of 2026-12-28, after the note `results/notes/README.md`, section 2).
The fix, the tests and this ADR come first; the recomputation runs on the committed fix, as new runs with
new ids, and old result files are not overwritten.

## Context
KITTI tracking labels (`label_02/<seq>.txt`) are numbered by frame. The scans are files
`velodyne/<seq>/<frame>.bin`, and a sequence can lack some of them: **0001 has no scans 177-180**. It is
the only one of the 21 training sequences with a gap, which was checked file by file.

`SequenceLoader` indexes the scans by position. The evaluations looked up the labels of scan `i` with
`labels.get(i)`, so from index 177 on, 0001's scan of frame `i+4` was scored against the labels of
frame `i`. That covers 266 of its 443 frames. The note measured the effect on the cached E1 detections:
MOTA 13.07 % with the pairing by position (E1 reproduced exactly) against 64.34 % by frame number.

## Decision

### 1. One rule: the labels of a scan are those of its frame number
* `ingestion.sequence.frame_numbers(velodyne_dir)` returns the frame number (file name) of every scan,
  in the order of `SequenceLoader`. `SequenceLoader.frame_ids` returns the same list for a loader.
* Detections, tracks and caches stay indexed by position, as they are now. Index `i` belongs to the
  labels of `frame_numbers(...)[i]`.
* The tracker is not changed. It still sees the 4 missing frames of 0001 as one step, as the
  application does for any folder with a gap. Labels of frames without a scan are not scored.

### 2. Places with the pairing by position (all changed)
Found by a search for `labels.get(` and `load_frame_gt(` over the repository:

| file | what it pairs |
|---|---|
| `evaluation/runner.py` (`evaluate_sequence`) | application evaluation CLI: GT of every scored frame |
| `experiments/lib/tracking_eval.py` (`evaluate_sequence`) | E0, E1, E2, E3, E4 tracking and detection AP on tracking sequences, final test |
| `experiments/lib/variants.py` (`gt_frames`) | effort models v1 / v2 / v2.1 (E2, E3, E4 sweep, E8, final test) |
| `experiments/run_e8_smoothing.py` (`kitti_mot`) | E8 CLEAR MOT of the smoothed tracks |
| `experiments/run_e10_hints.py` | E10 GT and DontCare boxes per frame |
| `experiments/run_metric_crosscheck.py` (`tracking_dev`) | E0 metric cross-check on tracking sequences |
| `scripts/select_study_fragments.py` | user-study fragment selection (ADR 0042), GT per window frame |
| `scripts/setup_user_study.py` (`fragment_points`) | user-study fragment folders: scan of KITTI frame `start + i` taken by position; now by frame number, `StudyError` if the frame has no scan |

Checked and left unchanged:

* `scripts/analyze_user_study.py` (`fragment_gt`) already looks the labels up by frame number
  (`start + i`).
* `experiments/run_notes_dev_sequences.py` scores both pairings on purpose. It now spells out the
  pairing by position itself instead of calling `evaluate_sequence`, and its output is unchanged.
* `experiments/run_e6_nuscenes_detection.py` looks the labels up by the frame number from the scene
  info.
* `experiments/run_e7_nuscenes_tracking.py` stops if the frames of a scene are not 0..n-1.
* The converted nuScenes data (`data/processed/`) have no gaps.
* `experiments/run_e9_prepare.py` looks the labels up by `fr["frame"]`.

### 3. Application: loading and export (checked, no change needed)
* **Loading a KITTI sequence.** `SequenceLoader._load_frame` takes `frame_id = int(file name)` and
  the labels `labels_by_frame[frame_id]`. The calibration is per sequence. The pairing was correct
  here; only the evaluation code above bypassed it.
* **Export, KITTI tracking format.** `export/session_export.sequence_info` takes the frame names from
  the scan files of the session's frames (`frame_files(velodyne)[offset + i].stem`), or from the blob
  store's `frame_names`. `render_kitti_tracking` writes those numbers. A sequence with a gap is
  exported with its real frame numbers (178 is never written for 0001). The positional fallback
  `offset + i` is used only when there are no files.
* **Folders.** `FolderSequence` uses the file name as `frame_id` when it is numeric; folders have no
  labels.

### 4. Tests
`tests/test_evaluation/test_frame_pairing.py`. The synthetic KITTI sequence has scans 0, 1, 2, 5, 6,
7 and labels for frames 0-7: a Car in every frame, and a Cyclist only in frames 3 and 4, which have no
scan.

* `SequenceLoader.frame_ids` and `frame_numbers` give the frame numbers, and `loader[3]` is frame 5
  with its labels.
* `experiments/lib/tracking_eval.evaluate_sequence` and `evaluation/runner.evaluate_sequence` give
  6 GT, 0 FN, 0 FP. The runner is also checked on a frame range, 3..6.
* `variants.gt_frames` has no Cyclist in any scored frame.
* `run_e8_smoothing.kitti_mot` gives 6 GT, 0 FN, 0 FP.
* `setup_user_study.fragment_points` takes frame 5 from `000005.bin` and refuses frame 3.

Five of the six tests fail on the code before this ADR. The loader test passes there too.

### 5. Recomputation (CPU, detection caches only)
In the experiments worktree at the fix commit, with the committed configs and the same overrides as
the original runs. Every run gets a new id and the old files stay. Every result that scores 0001 is
recomputed:

* **E0**: the 7 clean sequences (clean_666, full_666, clean_1). (The run on all 21 sequences was planned
  here too; it cannot be recomputed from the cache, see below.)
* **E1**: dev (clean_666, clean_1), the 7 clean sequences (clean_666, zoo, full_666) and the matching check on dev.
* **E2**: the 13 tracker settings of `experiments-v2.8`.
* **E3**: the threshold sweep, the effort sensitivity (v1, v2, v2.1), the joint grid with its selection, stability and tau_fix curve.
* **E4**: the 7 clean sequences (5 models) and the threshold sweeps (5 models).
* **E8**: stage 1.
* **E10**: dev.

Not recomputed:

* The test split and the user-study fragments: no test sequence has a gap.
* Results that do not score 0001: E0 on the 14 overlapping sequences, the E0 metric cross-check
  (its `tracking_dev` part uses 0008, 0019 and 0020), and E5, which measures timing only.

Results that score 0001 but were deliberately not rerun are listed with their reasons in
"Recomputation results" below.

### 6. E3 selection rule
The rule of `E3_joint_grid.yaml` is applied, unchanged, to the recomputed grid. The outcome is
reported below. The application defaults (ADR 0037: 0.6 / 3 / 5), the frozen test plan and the tests
are not changed by this ADR, whatever the outcome.

## Recomputation results
All runs: CPU, detections from the cache (cache metadata checked before the start, no detector was
loaded), `dirty: false`. E0-E4 at `a73f8e9`. E8 and E10 at `941673e`, which adds only
`experiments/configs/E8_smoothing_adr0043.yaml`: E8 stage 1 refuses `--set` overrides by design, so the
new config is `E8_smoothing.yaml` with `e3_dev_run` pointing at the recomputed grid runs (the check
"variant none reproduces the E3 grid run" needs that). E10 dev: `--set reference_e3_run=` the new
0.6 / 3 / 5 grid run. 139 result files (`.json`, `.start.json`), dated 2026-12-28/29, new ids, nothing
overwritten. Old -> new for every value: `results/ADR0043/` (`compare.json`, 74 pairs; README with
the tables).

* **Only 0001 changes.** 14 077 of 79 727 numeric values changed; no per-sequence value outside 0001
  changed in any of the 74 pairs. For example E0 clean_666 on the 7 clean sequences: MOTA of 0001
  13.07 -> 64.34 %, pooled 49.94 -> 56.42 %; E1 dev clean_666 51.52 -> 58.23 %.
* **E3 rule: the same configuration.** The rule chooses **0.6 / 3 / 5** on the recomputed grid
  (`20261228-183746_e3_grid_thr0.6_mh3_ma5_ecbfb4`: MOTA 50.77 -> 57.07 %, effort v2.1 0.7028 ->
  0.6599; the minimum is still 0.7 / 3 / 5, 0.6984 -> 0.6554, tolerance 1.02 x 0.6554 = 0.6685).
  Leave-one-sequence-out: 0.6 / 3 / 5 in all 11 cases, as before. Stability by tolerance: only 0.03
  changes (0.5 / 5 / 5 -> 0.5 / 5 / 3). Configuration, frozen test plan and tests are not changed.
* E3 threshold sweep: minima unchanged (v1 0.9; v2 and v2.1 0.7; highest MOTA 0.5). E2: order by
  effort v2.1 changes only in the middle. E4 oracle thresholds (descriptive): SECOND, Car, MOTA 0.5 ->
  0.4 and effort v2.1 0.8 -> 0.7; the rest unchanged.
* **E8: the outcome of the selection rule (ADR 0036) changes.** Before the fix no variant qualified;
  now `median_size` (0.6451 <= 0.98 x 0.6599 = 0.6467) and `rts_median_size` (0.6359; at tau_fix -0.1
  0.4916 <= 0.4921) qualify and the rule would choose `rts_median_size`. E8 was closed after stage 1
  on 2026-12-10 on the result before the fix.
  **Decision of the user (2026-12-29): E8 stays closed.** After the fix the rule would choose
  `rts_median_size` with a margin of 0.0005 (criterion 2, tau_fix -0.1: 0.4916 against 0.4921). The
  decision of 2026-12-10 is not changed: no test run, no change in the system (feature freeze).
  Direction for further work: offline smoothing of the tracks (`rts_median_size`, `median_size`) is a
  candidate for a later version; it would need a new frozen plan with a margin larger than the
  dev noise (e.g. checked across both seeds and leave-one-sequence-out), the second use of the test
  split or fresh data, and the effort measured with users rather than only with the v2.1 model.
* E10 dev: the selection is unchanged (A, s_min 0.4 at budget 1); missed objects 8835 -> 8156,
  coverage of A s0.4 30.04 -> 33.41 %. The E10 test run has no 0001.
* `tables/test_vs_dev.tex` (decision of the user, 2026-12-29): the dev rows come from runs recomputed
  after the fix, the test rows are unchanged: a `20261228-183746_e3_grid_thr0.6_mh3_ma5_ecbfb4`, c
  `20261228-183045_e3_grid_thr0.5_mh3_ma3_4d733c` and b `20261229-160140_e3_grid_thr0.6_mh3_ma5_5ea79a`
  (`run_e3_joint_grid` with `model=clean_1` and the grid reduced to 0.6 / 3 / 5, CPU, E1 cache of
  clean_1; code `941673e`, which differs from `fe99def` only in `run_adr0043_compare.py` and
  `scripts/make_thesis_figures.py`, neither used by the grid). Tag `experiments-v2.16`.
* `figures/thesis/test_effort_vs_tau_fix.pdf` (user request, 2026-12-29): the dev line comes from
  `20261229-165003_e3_joint_grid_selection_791efb` (E3 grid reduced to 0.6 / 3 / 5 clean_666 with the
  tau_fix curve of the test plan, code `5a6cbaa`; its grid run `9955e1` is identical to `ecbfb4`, the
  point at shift 0 is checked against `ecbfb4` in the script); the test line is unchanged. No new tag.
* E0 `daa199` / `c62091`: not recomputed, the description below suffices (decision of the user, 2026-12-29).
* `tables/` and `figures/thesis/` regenerated (notebooks 10, 20, 30, 99 executed and saved; run ids in
  the notebooks and in `scripts/make_thesis_figures.py` point at the new runs; the E8 figure reads a
  pinned run id instead of the only file in `results/E8`). 12 tables changed, 462 cells.
* E4: `run_e4_threshold_sweep` sweeps all models in one call, so the recomputation queue (one call per
  model) produced five identical sets; one set (2026-12-28 19:30-20:22) is in the repo.

Scores 0001, not recomputed:

| result | reason |
|---|---|
| E0 `daa199` (clean_666) and `c62091` (zoo), all 21 sequences; `44bea1` (before the rebuild) | the 14 overlapping sequences have only caches without metadata (v2.1 era), which ADR 0028 forbids to reuse: needs the GPU. The 0001 part equals the new 7-clean run |
| E1 `d7fa3e`, `de05c5`, `0d01cc` | 0001-only sanity runs, superseded by the dev runs |
| E2/E3 of 2026-12-05 (`35db7a0`) | already superseded in `experiments-v2.8` |
| E4 nondeterminism `50f109` | measures detection on the GPU |
| TEST `d6bcdd`, its dev part | the only test run; the test numbers are unaffected (no test sequence has a gap), its own dev numbers are from before the fix; `tables/test_vs_dev.tex` takes dev from the recomputed runs. Notebooks 30 and 99 say so |

## Consequences
* Every evaluation of KITTI tracking pairs by frame number; a new evaluation has to use
  `frame_numbers` / `SequenceLoader.frame_ids`.
* Old result files stay as they were. The new runs carry the fix commit, `tables/` and
  `figures/thesis/` are regenerated from them, and the code with the results is tagged
  `experiments-v2.15`.
