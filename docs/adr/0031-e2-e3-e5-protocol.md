# 0031 E2, E3 and E5 protocol

Status: accepted

## Decision
- **E2 and E3 run on cached detections** of E1 (clean_666, camera crop, v2 dev): the tracker and the
  threshold change, the detector output does not. `experiments/lib/variants.py` reads the E1 cache
  (strict, ADR 0028) and fails when it is missing. CPU only.
- **E2 grid**: one factor at a time against the default tracker (ADR 0030 options); a value equal to
  the default is not repeated, so the grid is 13 combinations; one JSON per combination plus one CSV.
  Metrics as in E1 and the effort counts. Dev only (`tuned: true` in `split_access`).
- **E3 sweep**: score thresholds 0.1 ... 0.9, default tracker. Precision/recall per class at the
  threshold, CLEAR MOT, effort counts; one JSON per threshold plus one CSV. **Operating point** =
  the threshold with the lowest pooled effort ratio on dev (ties: higher MOTA, then lower
  threshold); this rule is fixed in the config before the run. Sensitivity of the effort at the
  operating point: tau_match {0.25, 0.5} x tau_fix shifted by {-0.1, 0, +0.1}; invalid pairs are
  listed as skipped.
- **Effort inputs**: GT = Car, Pedestrian, Cyclist of `load_frame_gt` with their track ids;
  predictions = confirmed tracks inside the camera FOV. Tracks on ignore classes (Van, Truck, ...)
  count as false tracks (one delete each): an annotator labelling the three classes deletes them.
- **E5 timing**: one warm process over the dev sequences, per frame read / detect (followed by
  `torch.cuda.synchronize`) / track / export (`to_kitti` + `kitti_line`, no file write); the first
  10 frames reported apart; cold start = 3 fresh processes timing imports, detector construction and
  the first frame; peak GPU memory. Nothing cached. Run alone on the GPU.

## Consequences
- Code version `experiments-v2.5`. Tests: `tests/test_experiments/test_e2_e3.py`.
