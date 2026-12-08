# Known issues

Issues found and documented but deliberately not fixed. Each entry: what happens, when, impact, workaround.

## `detection.detector.Detector` loads every model config into OpenPCDet's global `cfg`

* **What:** `Detector.__init__` (`detection/detector.py`) calls `cfg_from_yaml_file(str(cfg_file), cfg)`
  on `pcdet.config.cfg`, the process-wide config object of OpenPCDet, and then reads `cfg.MODEL`,
  `cfg.DATA_CONFIG` and `cfg.CLASS_NAMES` from it. `cfg_from_yaml_file` merges the YAML into the
  existing object; keys of an earlier model that the next YAML does not set stay there.
* **When:** a second `Detector` with a **different** model config is created in the same Python process.
  Creating the same config again is harmless (the same keys are overwritten with the same values).
* **Seen (E6, 2026-12-07):** with PV-RCNN created before Voxel R-CNN in one process, Voxel R-CNN was
  built with PV-RCNN's point feature encoding (PFE) keys: the checkpoint loaded only 257 of 457
  parameters and inference failed with `RuntimeError: Given groups=1, weight of size [19, 22, 1, 1],
  expected input ... 22 channels, but got 19` (shortened). A model whose architecture happens to accept
  the stale keys would not fail; it would run with a wrong config and no error, which is the more
  dangerous case (check the "loaded n/n" line of the OpenPCDet log).
* **Impact:** the application (`pipeline/detect_track.py`, `scripts/detect_frame.py`) builds one
  detector with the default config per process and is not affected. Experiment scripts that loop over
  models are.
* **Workaround in use:** one model per process. `experiments/run_e6_nuscenes_detection.py` refuses more
  than one model (`--set run_models=[<name>]`); the E6 caches of models that had run after another
  model in the first, failed attempt were deleted and recomputed (`results/E6/README.md`).
* **Not fixed** because detection code is frozen until the experiments are finished. A fix would give
  each `Detector` its own config object (e.g. a fresh `EasyDict` passed to `cfg_from_yaml_file`, with
  OpenPCDet code that reads the global `cfg` at build time checked) and a test that builds two
  different models in one process.
