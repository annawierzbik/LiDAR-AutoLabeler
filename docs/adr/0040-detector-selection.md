# 0040 Detector selection in the application

Status: **accepted** (user request of 2026-12-11; review of 2026-12-11, decisions at the end).
Written before any code. Branch `feature/detector-selection`; merged into `main` only with all tests
green (including `gpu`).

## Context
* The application runs one detector: `detection.paths.DEFAULT_CFG` / `DEFAULT_CKPT` (OpenPCDet zoo
  PointPillars, `checkpoints/pointpillar_7728.pth`), or what `LAL_WORKER_DETECTOR_CONFIG` /
  `LAL_WORKER_DETECTOR_CHECKPOINT` name. A GPU worker loads it once (ADR 0015); a job for another
  model fails with `DetectorMismatch`.
* `detection.detector.Detector` merges every model YAML into OpenPCDet's process-wide `cfg`
  (`docs/known_issues.md`): a second, different model in one process inherits stale keys. In E6
  Voxel R-CNN built after PV-RCNN loaded 257 of 457 parameters and failed; a model that happens to
  accept the stale keys would run wrongly without an error. `load_params_from_file` loads with
  `strict=False` and only logs the count.
* Six models have weights on this machine and were evaluated (E1, E4, E6, E9).

## Decision

### 1. Model registry
`detection/registry.yaml` (data) and `detection/registry.py` (no torch import). One entry per model
(display names in English, the language of the whole UI):

| id | display name (UI) | cfg | weights | classes |
|---|---|---|---|---|
| `pointpillars` (**default**) | PointPillars (KITTI, OpenPCDet zoo) | `OpenPCDet/tools/cfgs/kitti_models/pointpillar.yaml` | `checkpoints/pointpillar_7728.pth` | Car, Pedestrian, Cyclist |
| `pointpillars_clean` | PointPillars (KITTI, clean training split) | `OpenPCDet/tools/cfgs/kitti_models_clean/pointpillar_train_clean.yaml` | `OpenPCDet/output/kitti_models_clean/pointpillar_train_clean/seed666/pointpillar_train_clean_seed666.pth` | Car, Pedestrian, Cyclist |
| `second` | SECOND (KITTI, OpenPCDet zoo) | `OpenPCDet/tools/cfgs/kitti_models/second.yaml` | `checkpoints/model_zoo/second.pth` | Car, Pedestrian, Cyclist |
| `pv_rcnn` | PV-RCNN (KITTI, OpenPCDet zoo) | `OpenPCDet/tools/cfgs/kitti_models/pv_rcnn.yaml` | `checkpoints/model_zoo/pv_rcnn.pth` | Car, Pedestrian, Cyclist |
| `voxel_rcnn_car` | Voxel R-CNN (KITTI, OpenPCDet zoo) - **cars only** | `OpenPCDet/tools/cfgs/kitti_models/voxel_rcnn_car.yaml` | `checkpoints/model_zoo/voxel_rcnn_car.pth` | Car |
| `pointpillars_nuscenes` | PointPillars fine-tuned on nuScenes | `OpenPCDet/tools/cfgs/kitti_models_clean/pointpillar_train_clean.yaml` | `OpenPCDet/output/kitti_models_e9/pointpillar_e9_all/seed666/pointpillar_e9_all_seed666.pth` | Car, Pedestrian, Cyclist |

Each entry also has a short description (training data, source: E-number / ADR) and the
**recorded** `detector_config_hash` and `checkpoint_hash` (`verification.cache` methods). The
recorded hashes are the model's identity where the weights are absent (API, cpu workers, the
migration) and a check where they are present.

* **Available** = cfg and weights exist and their hashes equal the recorded ones; otherwise
  unavailable with a reason (`weights missing`, `weights differ from the registry`). An
  unavailable model never raises at import or start-up; the application starts with any subset
  (also none, then only manual mode works, as today without a GPU).
* Paths are relative to the repository root (`/app` in the images). In the Docker deployment only
  `LAL_MODELS_DIR` is mounted (at `checkpoints/`) and OpenPCDet is upstream plus the project patch,
  so the two entries outside `checkpoints/` (clean and nuScenes PointPillars, whose cfg and weights
  come from the experiments) are reported unavailable there unless those files are provided.
* Settings: `LAL_WORKER_DETECTOR_CONFIG`, `LAL_WORKER_DETECTOR_CHECKPOINT` and
  `LAL_WORKER_SCORE_THRESHOLD` are **removed** (the registry is the only source of models and
  thresholds). If any of them is still set, the settings refuse to load and the worker (and any
  other process) exits with a readable error that names the variable, says it is no longer read and
  what replaces it (the registry file and its entry fields, `LAL_DEFAULT_DETECTOR`), and tells to
  remove it from the `.env` / environment; a silent ignore would run another model or threshold
  than intended. Added: `LAL_DETECTOR_REGISTRY` (path, default the file above),
  `LAL_DEFAULT_DETECTOR` (default `pointpillars`), `LAL_DETECTOR_IDLE_SECONDS` (default 600).
  `LAL_WORKER_DETECTOR_FACTORY` (tests: FakeDetector) stays. `.env.example`, `docker-compose.yml`,
  the README and the smoke tests (`tests/smoke`) are updated.
* **Thresholds per model**: each entry has `score_threshold` (the system threshold: detections at or
  above it go to the tracker) and `hint_min_score` (the lower bound of the hints of ADR 0041).
  Values: **0.6 and 0.4 for every model**. Only PointPillars has a threshold chosen on data: 0.6 in
  E3 (ADR 0037, clean PointPillars on KITTI dev; the zoo model shares it), and 0.4 for hints in E10
  (ADR 0039, the same model). For the other models (SECOND, PV-RCNN, Voxel R-CNN, nuScenes
  PointPillars) the values are taken over unchanged; E4 showed that the score distributions differ
  between detectors (most for PV-RCNN), so choosing their thresholds on independent data is
  further work, not done here. The threshold is part of the cache metadata, so changing an entry's
  value never reuses an old cache entry.

**Default stays the zoo PointPillars.** `pointpillars_clean` (clean_666) exists for the
experiments: it was trained on `train_clean` (2255 frames: the KITTI 3D `train` split without the
frames of raw drives shared with the tracking sequences, E0 leakage control, ADR 0029) so that the
tracking evaluation has no leakage. For a user of the application leakage does not matter (they
annotate their own data, not the KITTI evaluation), and the zoo model was trained on more data (the
whole `train` split, 3712 frames, OpenPCDet's default `kitti_dataset.yaml`). Fine-tuned nuScenes PointPillars is offered, not default: it was evaluated only on the 10
nuScenes mini scenes (E9), and nothing was chosen there.

### 2. Global config fix (`detection/detector.py`, no change in OpenPCDet)
* Every `Detector` reads its YAML into its **own** `EasyDict` (with `ROOT_DIR` and `LOCAL_RANK`
  copied from `pcdet.config.cfg`); the global `cfg` is not written. Checked: no module under
  `OpenPCDet/pcdet` imports the global `cfg` (only `pcdet/config.py` defines it).
* **Strict checkpoint loading**: the detector loads the state through OpenPCDet's
  `_load_state_dict(..., strict=False)` and raises `CheckpointMismatch` (naming the counts and the
  first missing keys) unless every model parameter was loaded (`loaded == len(model.state_dict())`).
  All six models load n / n alone today (zoo and clean 127 / 127, SECOND 163 / 163, PV-RCNN
  367 / 367, Voxel R-CNN 257 / 257, nuScenes 127 / 127; measured 2026-12-11, one per process).
* `docs/known_issues.md`: the entry becomes "fixed by ADR 0040" with the tests that prove it. The
  one-model-per-process guard of the experiment scripts (`run_e6_nuscenes_detection.py`) is removed
  only after the GPU tests below pass, in a separate commit.

### 3. GPU worker: one model at a time, lazy, switching
* A job names its model (registry id). The worker process holds at most one detector. Same model as
  loaded: reused, no reload. Another model: drop the old one (`del`, `gc.collect()`,
  `torch.cuda.empty_cache()`), then build the new one on the job's first frame request (lazy).
* **Idle release**: after `LAL_DETECTOR_IDLE_SECONDS` (default 600 s) without a detection job the
  worker drops the model and empties the CUDA cache; a daemon thread checks under the same lock as
  the jobs, so it never releases during a job.
* `DetectorMismatch` is removed. A job whose model is unavailable on that worker fails with a
  user-facing message (`model <id> is not available on this worker: <reason>`).
* **Fingerprints**: every GPU worker publishes, for every model available to it, Redis key
  `lal:detector-fingerprint:<id>` = `{detector_config_hash, checkpoint_hash, score_threshold}` with the TTL and the
  heartbeat of ADR 0015 (one key per model, so several workers form a union). A cpu-queue opening
  judges the cache with the fingerprint of **its** model, so it can use any available model's cache,
  not only the loaded one. Thread mode: the same per-model fingerprints in the process.
* Thread mode (`LAL_JOB_QUEUE=thread`) keeps a detector per job, released afterwards, now built
  from the job's registry entry.
* Scheduling is unchanged (one gpu queue, no model affinity). Alternating models costs a switch per
  job; measured below it is under a second, small next to a sequence's detection.

**Switch time** (preliminary, current code, RTX 4070, one model per process, KITTI 0000 frames;
load = build + checkpoint, first = first inference, release = del + gc + empty_cache; second and
third load in the process, i.e. what a warm worker pays):

| model | load [s] | first inference [s] | later inference [s/frame] | release [s] | allocated [MiB] |
|---|---|---|---|---|---|
| pointpillars | 0.04-0.05 | 0.03 | 0.020 | 0.10-0.11 | 52 |
| pointpillars_clean | 0.05-0.07 | 0.03 | 0.019 | 0.11-0.12 | 52 |
| second | 0.06 | 0.19 | 0.027 | 0.14 | 36 |
| pv_rcnn | 0.17-0.19 | 0.24 | 0.079 | 0.11-0.12 | 76 |
| voxel_rcnn_car | 0.12 | 0.20 | 0.034 | 0.11-0.13 | 42 |
| pointpillars_nuscenes | 0.05 | 0.03 | 0.018 | 0.10 | 52 |

The first model of a process costs more: imports 6.3-7.4 s, first build 0.11-0.26 s, first
inference 0.31-0.78 s (CUDA kernels). So a switch on a warm worker is about 0.2 to 0.6 s (release
of the old model + build + first inference). The final in-process numbers (old model -> new model,
with the fix) are measured again after the implementation and replace this table.

### 4. Sessions and jobs: model is part of the identity
* The opening payload has `model` (registry id; assisted only). Session key:
  `<file key>[_f<a>-<b>]_<mode>` for manual (unchanged), `..._assisted_<model id>` for assisted
  (all assisted sessions, also the default model, so that a later change of the default does not
  change what a key means). Two sessions of the same sequence with different models coexist.
  Choosing another model opens another session, as choosing another mode does today; an existing
  session is never recomputed.
* `sessions.model` (String(64), NULL for manual) and `jobs.model` (String(64), NULL where not
  applicable) columns; the session document also stores `model`. The job dedupe key covers the
  model through the payload.
* **Migration 0006** (Alembic, upgrade and downgrade):
  * upgrade: add the columns; for each assisted session, the model that generated it: the registry
    entry whose recorded hashes equal the session's `detector` record (`detector_config_hash`,
    `checkpoint_hash`, written from the cache metadata since the session builder records it). A copy
    of the recorded hashes is frozen inside the migration (a migration must not depend on a later
    registry). A session with no record or with hashes of no entry gets `unknown`. Keys are renamed
    `..._assisted` -> `..._assisted_<model>`; the foreign keys of `session_frames`,
    `session_history`, `session_events` get `ON UPDATE CASCADE` for this, and `jobs.session_key`
    is updated too. `jobs.model` is filled from the job's session where it has one.
  * downgrade: keys back to `..._assisted`, columns dropped. If two sessions would get the same key
    (the same sequence with two models), the downgrade stops with the list of keys and changes
    nothing (data would otherwise be lost).
  * The file session store (desktop / CLI, no Alembic) keeps working: an old file
    `..._assisted.json` is resumed under the new key only when its recorded detector is the
    requested model (the existing legacy-key path of `prepare`).
* `unknown` is only for sessions whose model cannot be recovered. They stay listed, open and edit
  normally (from the sessions list); the UI shows "unknown model". A new opening never produces
  `unknown`, and an `unknown` session is never recomputed.

### 5. API
* `GET /api/v1/models` (any logged-in user): `[{id, name, description, classes, default,
  available, reason}]`. Availability as the server can see it: thread mode from the files; Celery
  mode from the published fingerprints (a model is available if a GPU worker published it within
  the TTL); when no GPU worker published anything, the models are reported `available: null`
  (unknown). Such a model can still be chosen: a sequence whose detection is cached opens at once
  (cpu queue); one that needs detection queues its job on the gpu queue, which waits until a GPU
  worker starts.
* `POST /api/v1/tabs` accepts `model` (optional; missing = `LAL_DEFAULT_DETECTOR`; given with
  manual mode = 400, it would be ignored). Unknown id: **400** `unknown_model`; known but not
  available: **409** `model_unavailable` with the reason.
* Sessions list and tab state include `model` and its display name.

### 6. UI
* Home page: a "Detector" select next to the mode, shown only for assisted mode; options from
  `/models`, unavailable ones disabled with the reason, Voxel R-CNN labelled "cars only"; the choice
  is remembered like the mode. The sessions list shows the model ("unknown model" for `unknown`).
* Availability unknown (`available: null`): the select shows "status unknown, GPU worker
  unavailable" and the opening is allowed (it can use the cache). While the opening's detection job
  waits in the gpu queue with no GPU worker, the progress view says so explicitly ("waiting for a GPU
  worker: the detection job is queued and starts when a GPU worker is running").
* Annotation page header: `Frame n of N, assisted mode, <model name>`.
* Admin panel: a read-only table of the registry (id, name, classes, available, reason, the start of
  the checkpoint hash).
* The desktop interface (`verification/app.py`) and the CLI keep the default model.

## Tests
* Unit: registry loading, availability (missing file, hash mismatch), default, unknown id; session
  keys with a model; dedupe key differs by model; strict loading helper (a state dict with missing
  keys raises).
* Integration (FakeDetector as two "models" with different fingerprints): the worker reuses the
  same model, switches to another (the old one released), releases after idle; per-model
  fingerprints published and read; cache entries are per model (an opening with model B does not
  use model A's cache, but uses B's without a GPU); `GET /models`, 400 / 409.
* Migration: upgrade on a database with manual, assisted (matched hashes) and assisted (no record)
  sessions with frames, history, events and jobs; downgrade back; the refused downgrade on a
  collision.
* e2e (Playwright, real stack, fake detector): choose a model on the home page; two sessions of
  the same sequence with different models; model in the annotation header and in the sessions list.
* GPU (`-m gpu`):
  * PointPillars -> Voxel R-CNN -> PointPillars in one process gives the same detections as each in
    its own process: same box count and labels per frame, box parameters and scores equal within
    1e-4 (E4: different processes differ in the 6th-7th digit; the same process is bit-identical);
  * strict loading: a Voxel R-CNN built from a config with PV-RCNN's keys merged in (the old bug,
    reproduced in the test) raises `CheckpointMismatch` (257 of 457);
  * clean PointPillars detections on a few KITTI frames equal before and after the fix (reference
    written from the current code before the change, committed as a small JSON).
* At the end the full suite, including `gpu`, `postgres` and `e2e`.

## Consequences
* A detection job can wait up to about a second longer when the worker switches models.
* Cache entries, sessions and jobs of different models never mix.
* Removing `LAL_WORKER_DETECTOR_CONFIG/CHECKPOINT` and `LAL_WORKER_SCORE_THRESHOLD` changes the deployment settings (ADR 0005 / 0015
  updated by reference; `tests/smoke/docker-compose.smoke.yml` and the e2e worker use the factory
  and the registry instead).

## Review decisions (2026-12-11)
1. Display names in the language of the rest of the UI (English): "PointPillars fine-tuned on
   nuScenes".
2. Model id in every assisted session key; Alembic migration in both directions; existing sessions
   get the model that generated them; a migration test.
3. `unknown` only for sessions whose model cannot be recovered; they open and edit normally; the UI
   shows "unknown model".
4. Idle release after 600 s, as a setting (`LAL_DETECTOR_IDLE_SECONDS`).
5. `LAL_WORKER_DETECTOR_CONFIG` / `_CHECKPOINT` removed; a set old variable stops the worker with a
   readable error and instructions; `.env.example`, compose, README and smoke tests updated.
   `LAL_WORKER_SCORE_THRESHOLD` (and ADR 0041's `LAL_HINTS_MIN_SCORE`) removed the same way: the
   registry is the only source of thresholds.
6. `available: null` when no GPU worker published: the UI shows "status unknown, GPU worker
   unavailable", allows the opening (cache), and says explicitly when the detection job waits in
   the queue.
7. Score threshold and hint lower bound are registry fields per model, 0.6 and 0.4 for all, with the
   note that only PointPillars has a threshold chosen on data (E3 / E10).
