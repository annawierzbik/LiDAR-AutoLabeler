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

* **E0**: the 7 clean sequences (clean_666, full_666, clean_1) and all 21 v2 sequences (clean_666).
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
(filled in after the runs)

## Consequences
* Every evaluation of KITTI tracking pairs by frame number; a new evaluation has to use
  `frame_numbers` / `SequenceLoader.frame_ids`.
* Old result files stay as they were. The new runs carry the fix commit, `tables/` and
  `figures/thesis/` are regenerated from them, and the code with the results is tagged
  `experiments-v2.15`.
