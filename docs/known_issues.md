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

## The `--gpu` smoke test expected a box on every frame (fixed with ADR 0040)

* **What it was:** `tests/smoke/test_stack.py` (written with `scripts/smoke_stack.py --gpu` on
  2026-11-17, default score threshold 0.5) expected the export to report "6 frames with" boxes.
  ADR 0037 (2026-12-09) raised the default threshold to 0.6 and the `--gpu` run was not repeated.
* **Seen (2026-12-11):** `--gpu` failed with "5 frames with 9 boxes ... Left out: 1 frames without
  boxes", the same on `main` and on the ADR 0040 branch; two later smoke tests failed only because
  the first one stopped before recording its sequence.
* **Cause:** an uploaded folder has no calibration, so `fov=auto` is the azimuth crop (39.75°); with
  it the cyclist of KITTI 0000 frame 5 scores 0.586 (0.767 with the camera crop of the KITTI loader),
  below 0.6. Reproduced locally without Docker; no code defect.
* **Fix:** the test counts the frames with boxes from the session state (`/api/v1/tabs/<sid>/state`)
  and expects that number in the export text, plus "Left out: n frames without boxes" when some
  frames have none; it holds for the fake and the real detector. The metrics test behind it, never
  reached with `--gpu` since, expected 3 scraped workers; with `--gpu` the real `worker-gpu` is
  scraped too (4). `smoke_stack.py --gpu` sets `LAL_SMOKE_GPU=1` and the test expects 4 then.

## The application's detections differ slightly from the experiment caches (cuDNN settings, ADR 0041)

* **What it is:** the experiment runs (E1-E10) set `torch.backends.cudnn.benchmark = True`
  (`experiments/lib/seeds.py`); the application's detector (`detection.detector.Detector`, API jobs,
  GPU worker) leaves cuDNN at PyTorch's defaults. Other cuDNN kernels change scores in the 3rd digit.
* **Seen (2026-12-12, the E10 check of ADR 0041, `results/ADR0041/`):** on KITTI 0001 with
  `pointpillars_clean` the detection job gives 831 hints against 832 of E10, another count in 7 of 443
  frames, scores different by up to 5.9e-3; the hint function on the E1 cache is identical to E10.
  With benchmark on in the job's process: the same counts, boxes within 1.84e-4, scores within 6e-5.
  E4 measured the same effect (deterministic cuDNN: up to 0.006, 24 frames with another raw count).
* **Consequence:** numbers from the application (proposals, hints) match the experiments up to this
  effect, not bit for bit; detections near the score threshold (0.6) or the hint bound (0.4) can
  appear in one and not the other.
* **Decision:** accepted as is (user, 2026-12-12); the application's cuDNN settings are unchanged.
  Changing them would change the detection and needs its own ADR.

