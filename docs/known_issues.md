# Known issues

Issues found and documented but deliberately not fixed. Each entry: what happens, when, impact, workaround.

## `detection.detector.Detector` loaded every model config into OpenPCDet's global `cfg` (fixed, ADR 0040)

* **What it was:** `Detector.__init__` merged each model YAML into `pcdet.config.cfg`, the
  process-wide config object of OpenPCDet; keys of an earlier model that the next YAML did not set
  stayed there, and checkpoints were loaded with `strict=False` (only a "loaded n/m" log line).
* **Seen (E6, 2026-12-07):** Voxel R-CNN created after PV-RCNN in one process was built with PV-RCNN's
  PFE keys, loaded 257 of 457 parameters and failed at inference. E6 / E9 were then run one model per
  process; their results come from separate processes (`results/E6/README.md`).
* **Fixed by ADR 0040** (`docs/adr/0040-detector-selection.md`, no change in OpenPCDet): every
  `Detector` reads its YAML into its own `EasyDict` (`detection.detector.model_config`), the global
  config is never written, and `load_checkpoint_strict` raises `CheckpointMismatch` unless every model
  parameter is loaded. Proven by the GPU tests in `tests/test_detection/test_detector_registry.py`:
  PointPillars -> Voxel R-CNN -> PointPillars in one process equals each model in its own process
  (within 1e-4), the old bug reproduced is refused (257 of 457), and clean PointPillars detections are
  unchanged by the fix (reference recorded before it). The one-model-per-process guard of
  `experiments/run_e6_nuscenes_detection.py` was removed afterwards; the experiment configs still say
  how their runs were made.
