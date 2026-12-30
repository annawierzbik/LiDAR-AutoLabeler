# 0045 Code cleanup without functional changes

Status: proposed (branch `cleanup`)

## Context
A code review after `experiments-v2.17` asked for cleanup that changes neither behaviour nor results:
a flaky end-to-end test, the user-study code mixed into `scripts/` and `tests/`, `zip()` calls that
would silently truncate, dead code, a synchronous database call inside an `async` endpoint, lint
rules beyond ruff's defaults, and comments and docstrings that repeat the code or hold knowledge that
belongs in the ADRs.

## Decision
1. **Flaky `test_rehearsal_of_one_participant`.** The cause was in the test, not in the
   application. Its helper `wait_until(check)` retried only when `check()` raised; the checks are
   comparisons (`lambda: ...["sequence"] == 1`), so a `False` returned at once and nothing was waited
   for. In task 2 the test then pressed `g` and `r` while the server was still applying `hint_accept`
   (in the server log about 0.6 s passed between the start of `hint_accept` and its save). `hint_dismiss`
   loaded the same revision and stored first, so `hint_accept` got 409 `revision_conflict`
   (optimistic saving, ADR 0011/0013) and its box was missing from the export (9 instead of 10
   boxes). This was found by logging the loaded and saved revision of every action on the server.
   `wait_until` now treats a `False` result as "not yet" and fails after its timeout. The same helper
   in `tests/e2e/test_annotate_ui.py` had the same flaw and got the same fix (its 23 tests pass). The
   application is unchanged. The test passes 10 times in a row.
   Observed, not changed: the page sends actions without waiting for the previous answer, so two
   changes on different frames within a fraction of a second end in a 409 for the slower one (a
   toast, the frame reloaded, that change lost). Changing that would change the web client and needs
   its own decision.
2. **User study in `study/`.** `scripts/{setup,analyze}_user_study.py`, `scripts/select_study_fragments.py`,
   `docker-compose.study.yml`, `docs/user_study/` and the tests (`tests/test_user_study/`,
   `tests/user_study_data.py`, `tests/e2e/test_user_study_rehearsal.py`) moved to `study/` (modules
   `study.*`, `study/docs/`, `study/tests/`, `study/README.md` with the status "przygotowane,
   nieprzeprowadzone" and how to run it). `study/tests/conftest.py` imports the fixtures of `tests/` it
   uses. The images include `study/` without its tests (`.dockerignore`), because setup and dump run in
   the API container. References updated in `README.md`, ADR 0042, ADR 0043, `scripts/smoke_stack.py`.
3. **`zip(..., strict=True)`** at all 37 calls of the application, the experiments and the study code
   (`detection`, `evaluation`, `tracking`, `pipeline`, `verification/hints`, `infra/worker_detector`,
   `experiments/`, `study/`); in every one the sequences must have equal length (boxes and their
   scores, frames and their detections, masks of the same list, linear_sum_assignment rows and
   columns). No call relies on truncation, so none is left without `strict`. `export/` has no `zip()`.
4. **Dead code removed** (checked with `git grep` over the whole repository, HTML / JS and tests
   included): `AuthStore.count_admins`, `PgSessionStore.history_length`,
   `AnnotationSession.history_dicts`, `ReviewController.next_frame` / `prev_frame` /
   `progress_text` (and its test). `scripts/import_sessions.py` and `scripts/assign_session_owner.py`
   moved to `scripts/legacy/` (`python -m scripts.legacy.<name>`) with a README of one sentence each.
5. **`upload_sequence`** stores the sequence with `run_in_threadpool(svc.sequences.add, ...)`; it was
   the only synchronous database call left in an `async def` (the other blocking steps already ran in
   the thread pool).
6. **`hashlib.sha1(..., usedforsecurity=False)`** in `infra/tasks.py`, `ingestion/folder.py`,
   `pipeline/hints_cache.py` and `verification/cache.py`: the digests are cache and dedupe keys, not
   security; the values are unchanged (same function, only the flag).
7. **`AnnotationSession.history_steps(stack)`** (a copy of the undo or redo steps) replaces
   `session._undo` / `session._redo` in `infra/pg_sessions.py` and the tests. Unused handler
   arguments: `GET /models` declares `dependencies=[Depends(current_user)]` instead of unused `user` and
   `svc`; `_model` no longer takes `svc`; the exception handlers name their unused argument `_request` /
   `_exc` (Starlette passes them positionally). Celery signal receivers keep `sender` (passed by
   keyword) with a `noqa`.
8. **Ruff** selects B, SIM, ARG, S and PLW0603 besides its defaults (`pyproject.toml`). The application
   code passes them: `contextlib.suppress` for three try / except / pass, unused callback arguments
   named `_x`, and justified `noqa` for two lazy singletons (`global`), the Celery receivers, the
   healthcheck URL and `git` from PATH. Per-file exceptions, each with its reason in `pyproject.toml`:
   `infra/worker_detector.py` PLW0603 (one model per process in module globals, ADR 0040), migrations
   S608 (SQL from the migration's own constants), and the rules that do not fit tests (S101 and
   others), experiments, scripts, the study and the benchmark tools.
9. **`openpcdet_windows_fixes.patch` moved to `deploy/`** (`deploy/Dockerfile.gpu`, `.dockerignore`,
   `experiments/lib/envinfo.py`, `docs/REPRODUCE.md`, `experiments/README.md`, ADR 0019). `README.md`
   starts with a quick start and a map "Praca dyplomowa ↔ repozytorium": the tag
   `experiments-v2.17` and, per experiment (E0–E10, the test run, ADR 0043), the result folder, the
   scripts and configurations, and the notebooks or figures.
10. **Comments and docstrings** in the application code (`common`, `ingestion`, `detection`,
    `tracking`, `verification`, `export`, `pipeline`, `infra`, `api`, `web`, `evaluation`):
    * 66 separator lines removed (48 `# ----` / `# ====` in Python, 18 `// ----` in the pages);
    * 36 module docstrings longer than about six lines shortened to 2–4 sentences with the ADR
      reference: 402 lines → 104 (298 lines fewer). Their full previous text was moved verbatim into
      the ADR the module names ("Implementation notes (moved from module docstrings, ADR 0045)" in
      ADRs 0001, 0002, 0003, 0004, 0005, 0009, 0011, 0015, 0016, 0017, 0018, 0019, 0020, 0023, 0030,
      0040, 0041) or, for ten modules without an ADR of their own, into the appendix below;
    * 5 docstrings that only repeat a name removed (`Frame`, `Frame.num_points`,
      `Calibration.from_file`, `UnknownModel`, `UnknownAction`); docstrings of API routes stay, because
      FastAPI publishes them in the OpenAPI document, and every docstring stating a contract (shapes,
      units, frames, exceptions, side effects) stays;
    * 8 comments that repeat the code removed and 1 shortened (the step comments of `Tracker.update`,
      `# clear`, `# take one job at a time`, `# minimise total distance`); every "why" comment and ADR
      reference stays. The comment `# 3. bookkeeping` in `TrackingEvaluator.update` stays: the source
      of that method is hashed by `tests/test_experiments/test_hungarian_eval.py` (the experiments keep
      a copy of it), and `evaluation/` changes only where this ADR says so.
    * No executable code changed: the AST of every application module with docstrings removed is
      identical before and after (checked for all 69 modules).

## Not changed
`evaluation/` (beyond `strict` and module docstrings), `tracking/` (beyond `strict` and comments), the
effort models, configurations and `results/`.

## Checks
* `ruff check .`: all checks pass (rules of decision 8).
* Default suite: 629 passed. `-m "(postgres or worker or e2e or s3) and not gpu and not smoke"`:
  169 passed, 1 skipped; the 10 SeaweedFS cases first errored because the compatibility container was
  started wrongly, and with `docker compose -f docker-compose.db.yml -f
  tests/s3compat/docker-compose.s3compat.yml up -d` `-m s3` gives 21 passed.
* `study/tests/test_rehearsal.py`: 10 runs in a row, 10 passed.
* E3 grid from cache on this branch (`experiments/configs/E3_joint_grid.yaml`): chosen
  `thr0.6_mh3_ma5` (score 0.6, min_hits 3, max_age 5), MOTA 57.07, IDS 46, effort v2.1 0.6599; the
  selection file has the same content as `results/E3/20261228-192725_e3_joint_grid_selection_4debfa.json`
  (same configuration) apart from run ids, environment and commit.
* `scripts/run_result_notebooks.py` and `scripts/make_thesis_figures.py`: `tables/*.tex`,
  `figures/*.pdf` and `figures/thesis/*.pdf` byte-identical to `main`.

## Consequences
* Paths changed: `study/…`, `scripts/legacy/…`, `deploy/openpcdet_windows_fixes.patch`; ADRs written
  before this one keep the old paths in their text where they describe the past.
* New lint findings fail CI in the application code; exceptions need a reason next to them.
* Knowledge that was in module docstrings is now in the ADRs; a module docstring says what the module
  is for and where to read more.

## Appendix: module notes moved from docstrings

Module docstrings were shortened to what the module is responsible for (decision 10). Their full
previous text is kept here for modules whose topic has no ADR of its own; the others are in the
"Implementation notes" section of the ADR the module names.

### `common/boxes.py`

```text
3D bounding box shared by detection, tracking, verification and export.

Convention (identical to OpenPCDet's LiDAR boxes, KITTI Velodyne frame):
    x forward, y left, z up
    (x, y, z)      geometric CENTER of the box
    (dx, dy, dz)   length (along heading), width, height
    heading        yaw around +z in radians, 0 = pointing along +x
```

### `detection/detector.py`

```text
OpenPCDet detectors (PointPillars by default) wrapped behind a minimal interface.

    detector = Detector()
    boxes = detector.predict(frame)      # List[BoundingBox3D] in LiDAR frame

IMPORTANT: ``torch`` must be imported before the compiled pcdet ops (Windows DLL
loading), which is why it is the first third-party import below.
```

### `detection/fov.py`

```text
Crop the point cloud to the region the detector was trained on, before inference.

OpenPCDet's KITTI models are trained with FOV_POINTS_ONLY: only points that project into the left
camera image (KittiDataset.get_fov_flag) are used. The Detector wrapper otherwise feeds the whole
x >= 0 half-space of POINT_CLOUD_RANGE, i.e. regions the model never saw in training.

Modes:
    "none"     no crop (behaviour before the crop existed)
    "camera"   keep points in front of the camera that project into the image; same rule as
               get_fov_flag (0 <= u < width, 0 <= v < height, rect depth >= 0); needs calibration
    "azimuth"  calibration-free: keep points with |atan2(y, x)| <= theta (LiDAR frame)
    "auto"     "camera" when the frame has a calibration, "azimuth" otherwise
```

### `evaluation/detection_metrics.py`

```text
Detection metrics: AP (KITTI-style, 40 recall points) and precision/recall.

Usage:
    ev = DetectionEvaluator()
    for each frame:
        ev.update(gt_boxes, ignore_boxes, detected_boxes)
    ev.summary(score_threshold=0.5)

Simplification vs. the official KITTI benchmark: no difficulty filtering
(easy/moderate/hard), all labeled objects count. Numbers are therefore lower than
published ones and should only be compared with each other (before/after fine-tuning).
```

### `evaluation/tracking_metrics.py`

```text
Tracking metrics (CLEAR MOT): MOTA, MOTP, ID switches, fragmentation, MT/ML.

Usage:
    ev = TrackingEvaluator()
    for each frame, in order:
        ev.update(gt_boxes, ignore_boxes, tracked_boxes)   # tracked boxes carry track_id
    ev.summary()

Matching follows CLEAR MOT: a GT object stays matched to the track it had in the
previous frame while their IoU stays above the threshold; remaining pairs are matched
greedily by IoU. A change of the matched track id for one GT object is an ID switch.
```

### `export/formats.py`

```text
Render verified boxes as label files.

Two formats, both produced as text in memory (``{relative path: text}``); nothing is written here:

    lidar   one file per frame, ``labels/<frame>.txt``, one box per line:
                x y z dx dy dz heading Class
            in the LiDAR frame of the BoundingBox3D convention (the layout of OpenPCDet's custom
            dataset). Needs no calibration, so it works for any folder of .bin frames.
    kitti   KITTI tracking labels, one file for the sequence, ``label_02/<sequence>.txt``:
                frame track_id type truncated occluded alpha x1 y1 x2 y2 h w l x y z rotation_y
            in the rectified camera frame (location = bottom centre of the box). Needs the
            calibration of a KITTI sequence.

Which frames are written: by default only frames that were fully reviewed (no box waiting for a
decision) and have at least one final box. A frame with boxes still to review would otherwise be
exported with missing objects, which silently teaches a detector that those objects are background.
```

### `ingestion/calibration.py`

```text
KITTI calibration: transforms between LiDAR (Velodyne), camera and image.

Frames:
    LiDAR   x forward, y left,  z up      (what the detector outputs)
    camera  x right,   y down,  z forward (what KITTI labels use)

    X_cam = R_rect @ Tr_velo_cam @ X_velo          (homogeneous coordinates)
    uv    = P2 @ X_cam                             (pixels of the left color camera)
```

### `pipeline/session_builder.py`

```text
Load (resume) or create the annotation session of a sequence: the web server's session builder.

A KITTI sequence (--data-root/--split/--sequence) or any folder of .bin frames (--folder).
Boxes come from the detection + tracking cache in results/ (pipeline.detect_track); when there is
no usable cache, detection + tracking run first. Sessions live in results/sessions/ and are resumed
automatically (fresh=True starts over). In manual mode no detector runs.
```

### `verification/cache.py`

```text
Settings stored with cached detection/tracking results, so a cache made with other settings is
never reused silently.

A cache file (results/<name>.json, results/<name>_f<start>-<stop>.json, results/<seq>_detections.json)
gets a "meta" entry when it is written. A reader compares it with the current settings:
    same settings      the file is reused;
    other settings     a warning lists what differs and the results are recomputed; the old file
                       is kept and the new one gets the configuration key in its name
                       (<stem>_c<key>.json, see `output_path`);
    no "meta" (files written before cache format 2)
                       still reused with a warning printed once per file, but only for the KITTI
                       split "training" (or a folder) and FOV crop "none": they were made before the
                       split was recorded and before the crop existed.
Compared: cache format, detector config (the YAML and its _BASE_CONFIG_ files), checkpoint
fingerprint, score threshold, point-cloud FOV crop, tracker parameters and the KITTI split. The paths
and the git commit are stored for information only (a new commit must not throw away hours of
detections). A checkpoint missing on disk is reported as such; with allow_missing_weights a cache
that matches in everything else is still used.
```

### `verification/interpolation.py`

```text
Filling gaps in a track by interpolating between its key boxes (no session/GUI code here).

A *key box* is a box someone actually placed: detected by the system, accepted, edited or drawn by
the human. The frames between two key boxes of the same track that have no box get an
interpolated one, as long as the hole is at most MAX_GAP frames long (same as the tracker's
max_age: for longer holes a straight line is a guess, so the human decides).
```
