# 0028 Strict detection cache in the experiments

Status: accepted

## Context
`experiments/lib/tracking_eval.py` cached each model's detections per sequence in
`results/<E>/cache/<model>/[fov_<crop>/]<seq>.json` and reused any file found at that path. The
path held the model key and the FOV crop, but not the checkpoint, the detector config or the score
threshold: a model retrained under the same key, or a run with another raw threshold, would have
reused old detections without a word. The system's own cache (`verification/cache.py`, cache format 2)
already stores these settings, but it still reuses files without metadata for the split
"training" and the crop "none", which is right for the application (hours of old detections) and
wrong for results that go into the thesis.

## Decision
- Every experiment cache file is written with `meta` from `verification.cache.make_meta`: detector
  config hash (the YAML and its `_BASE_CONFIG_` files), checkpoint fingerprint (sha256 of the first
  MiB + size), score threshold, resolved FOV crop, KITTI split, plus paths and git commit for
  information.
- A file is reused only when all compared settings are equal and it covers the whole sequence.
  Otherwise the detections are recomputed and written to `<seq>_c<key>.json` next to the old file,
  which is kept; each reason is printed (`cache: ...`).
- Files without metadata are never reused here, whatever the crop. This drops the caches of the
  runs of 2026-10-28/29 and of the first camera-crop runs of 2026-12-05 for new runs; their results
  stay valid (the fix changes which file is read, not how detections are evaluated) and are not
  recomputed.
- A missing checkpoint is an error: the cache cannot be checked against it.
- The policy of `verification/cache.py` for the application is unchanged.

## Consequences
- Code version `experiments-v2.2`. The first run of each model after it computes its detections again
  (about 1-2 min per model on the 14 sequences on the RTX 4070).
- Tests: `tests/test_experiments/test_detection_cache.py` (same settings reused; changed checkpoint,
  threshold, FOV crop or config not reused; files without metadata not reused; old file kept; detector
  built only when needed).
