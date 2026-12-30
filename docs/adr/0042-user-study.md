# 0042 User study: protocol, fragments, accounts, analysis

Status: **przygotowane, nieprzeprowadzone (badanie odwołane 2026-12-21)** (decision of the user of
2026-12-29). Originally accepted on 2026-12-12 (user request; review decisions of 2026-12-13, section
"Review decisions"), branch `feature/user-study`. The setup, analysis, rehearsal and study stack stay in
the repository as prepared; no session with participants took place and the tag `study-v1` is not created.
The code, the stack file, the documents and the tests are in `study/` (`study/README.md`, moved there
by ADR 0045).
Builds on ADR 0040 (model registry), ADR 0041 (hints), ADR 0013 (event log, active time) and the
effort model v2.1 (ADR 0034).

## Context
The experiments (E1-E10) predict the annotator's effort from operation counts (effort model v2.1);
nobody has yet measured people with the tool. The study measures five participants with the
application as it is, in manual and in assisted mode, on KITTI fragments with ground truth, and
sets the measured time ratio next to the predicted one. Descriptive only: five people, no
significance tests.

## Decision

### 1. Protocol
* 5 participants U1-U5, one session of about 45 min each, moderated: training on fragment S
  (10 min: both modes, the keys, hints, export), then two tasks, one in **manual** mode and one in
  **assisted** mode (the study model, threshold 0.6, hints on), each on another fragment (F1, F2).
  The fragments are short enough to be finished (section 3: 30-40 manual key boxes each). **15 min
  per task is a safety limit, not the expected end**: the participant ends the task when they
  consider the fragment done; the moderator stops them at 15 min (stopwatch; the application has no
  time limit) and notes it in the protocol. After each task the participant exports (LiDAR format,
  default options) and fills in the SUS questionnaire for that mode (paper or form; the moderator
  types it into the SUS CSV, section 6).
* Order of modes and fragments rotated (`study/docs/assignments.csv`):

  | participant | task 1 | task 2 |
  |---|---|---|
  | U1 | manual F1 | assisted F2 |
  | U2 | assisted F1 | manual F2 |
  | U3 | manual F2 | assisted F1 |
  | U4 | assisted F2 | manual F1 |
  | U5 | manual F1 | assisted F2 (as U1) |

  With five people the design is not balanced: 3 of 5 start with manual, and manual F1 / assisted
  F2 occur 3 times against 2. The analysis reports per participant, so this is visible, not
  corrected.
* Each participant uses a fresh browser profile (the home page remembers the last model and mode in
  the browser).
* The moderator's script, the checklist and the log of deviations and post-tag fixes are in
  `study/docs/protocol.md`.

### 2. Study model: `pointpillars_clean` (not the default `pointpillars`)
The default model (OpenPCDet zoo, trained on the whole KITTI 3D train split) was trained on frames
from the raw drives of 9 of the 10 KITTI test sequences (`splits/tracking_overlap_report.json`:
10-240 frames per sequence; only 0019 has none). Windows free of those frames exist only in 0000
(one cyclist), 0009 (almost empty) and 0019 (7 objects per frame), so two comparable task fragments
from different sequences cannot be chosen without leakage, and leakage would inflate the benefit of
assisted mode. `pointpillars_clean` (= clean_666, trained on `train_clean`, no frame from the raw
drive of any tracking sequence, ADR 0029) is the system of E1-E10: its thresholds 0.6 (E3, ADR 0037)
and 0.4 for hints (E10, ADR 0039) were chosen for it, and the predicted v2.1 ratios below are
computed with it. Decided by the user on 2026-12-12.

The study stack runs with `LAL_DEFAULT_DETECTOR=pointpillars_clean` (section 9), so the home page
preselects it. **The model selector is not hidden** (no UI change): a participant could pick another
model. The analysis checks every assisted task session: its model (the session key
`..._assisted_<model>` and `sessions.model`, which the session's event log belongs to) must be
`pointpillars_clean`; otherwise the session is marked as a **deviation** (column `deviation`), and
assisted sessions of the task fragment with another model are listed as deviations too. The setup
script names the model explicitly when it precomputes.

### 3. Fragments
From the **test** sequences of split v2 (`0000 0002 0003 0009 0010 0011 0014 0017 0018 0019`: GT
present, never used to choose any parameter). `study/select_study_fragments.py` computes the
statistics of every window (start step 5; lengths 20-25) under the study's conditions (section 4:
points cropped to the camera FOV, detector on a folder without calibration = azimuth crop 39.75 deg,
`pointpillars_clean` at 0.4 with PyTorch's default cuDNN as the application runs it, tracker 0.6 /
min_hits 3 / max_age 5 restarted at the window start, the tool's initial gap filling, GT =
`load_frame_gt` classes Car / Pedestrian / Cyclist) and writes them with the choice to
`results/ADR0042/fragment_selection.json` and `study/docs/fragments.json`.

**Criterion** (fixed before any participant, applied to all windows):
* *typical window*: |mean GT objects per frame of the window - median GT objects per frame of its
  sequence| <= 0.5 (neither the easiest nor the hardest part of the sequence);
* **F1, F2**: 20-25 frames, typical, at least one Car and one Pedestrian track, **30-40 manual key
  boxes** (v2.1 `n_manual_keys`: what drawing the fragment from scratch takes, so a manual task can
  be finished; user decision of 2026-12-13); of all pairs from two different sequences the one with
  the smallest
  D = |b1 - b2| / ((b1 + b2) / 2) + |p1 - p2| + |r1 - r2|
  (b GT boxes, p Pedestrian share of the GT boxes, r predicted v2.1 effort ratio); ties: lower
  sequence, then lower start, then shorter. F1 is the one from the lower sequence;
* **S**: 20 frames, typical, from a third sequence, at least 3 Car tracks and 1 Pedestrian track;
  the window closest to its sequence median, then lower sequence and start.

**Values** (D = 0.185; next best pair 0.225; 67 windows qualify as task fragments, all in 0002 and
0014):

| | sequence | frames | GT boxes | per frame (seq. median) | Car / Ped / Cyc boxes | Ped share | tracks Car / Ped / all | predicted v2.1 ratio | manual keys (v2.1) | expected hints per frame |
|---|---|---|---|---|---|---|---|---|---|---|
| S | 0010 | 165-184 (20) | 35 | 1.75 (2) | 29 / 6 / 0 | 0.171 | 3 / 1 / 4 | 0.462 | 13 | 0.35 |
| F1 | 0002 | 65-84 (20) | 112 | 5.60 (6) | 79 / 20 / 13 | 0.179 | 8 / 1 / 10 | 0.821 | 39 | 2.15 |
| F2 | 0014 | 55-76 (22) | 99 | 4.50 (5) | 87 / 12 / 0 | 0.121 | 7 / 2 / 9 | 0.825 | 40 | 2.00 |

S is the only window meeting its condition ("several cars" = 3 Car tracks) and is the same as in the
first draft. F1 has one cyclist track, F2 none; F2's Pedestrian share is lower (0.12 against 0.18),
the largest remaining difference of the pair. The v2.1 ratio is the predicted assisted effort as a
fraction of drawing the fragment from scratch (manual key boxes).

### 4. Fragment data
* Each fragment is written as a folder of `.bin` frames `<data dir>/user_study/<S|F1|F2>/`
  (`000000.bin` ...; below the data root of the stack, `LAL_DATA_ROOT` / `LAL_DATA_DIR`; never
  committed), with the points **cropped to the camera FOV** of the source sequence
  (`Calibration.in_image_fov`). KITTI GT exists only there; without the crop a manual annotator
  would see and label objects behind the car that GT does not have. The folder has no calibration,
  so the application's detector applies its azimuth crop as for any folder. Next to the frames,
  `fragment.json` names the source (sequence, first frame, length, model); the application reads only
  `.bin` files.
* `study/docs/fragments.json` (committed): per fragment the source sequence, first frame,
  length, the selection values above and the model. GT is read from KITTI `label_02` with the frame
  offset; nothing of the dataset is copied into the repository.

### 5. Setup script `study/setup_user_study.py`
Subcommands:
* `fragments --data-dir <dir>` (needs KITTI under `data/raw`, no database): writes the three
  fragment folders (section 4) as `fragments.json` describes them; refuses to overwrite a folder
  whose frames differ.
* `setup [--model pointpillars_clean]` (with the settings of the stack: inside the API container,
  or locally): creates accounts U1-U5 (role annotator; random passwords printed once, never written
  to a file); **registers the three folders once per participant** (owner = Uk, as the register API
  does; review decision 1), so each participant sees exactly S, F1, F2; all registrations of a
  folder share the folder and so the same detection and hint cache (the cache key is the folder,
  not the row). Then precomputes the detections and hints of the study model for S, F1 and F2
  through the application's job queue (`detect_track` with the model; `detect_hints` if only the
  hints are missing), waits for the jobs and checks that the proposal and hint entries an opening
  looks for exist, so no opening waits for the GPU. Idempotent: existing accounts (password kept),
  registrations and cache entries are reused, never duplicated; `--new-passwords` sets and prints
  new passwords for existing accounts.
* `assignments`: writes `study/docs/assignments.csv` (participant, task, mode, fragment, model)
  as in section 1 (committed).
* `reset U3`: deletes every session (frames, history, events) and tab of that participant; keeps
  the account, the registrations and the caches. Refuses unknown participants and a participant with
  an opening job still queued or running.

### 6. Analysis script `study/analyze_user_study.py`
Two steps, so the analysis runs where the KITTI labels are and the raw study data is kept:
* `dump --out <file>` (with the settings of the stack, e.g. in the API container): the users U1-U5,
  their registrations, every session of theirs (metadata, final frames with the dismissed-hint
  records, the whole event log), their export jobs (options, state, revision) and the hint entries of
  the fragments for the study model, as one JSON file (participant data: kept outside the repository).
* `analyze --dump <file>`: reads the dump, `fragments.json`, `assignments.csv`, the SUS CSV and the
  KITTI labels and calibration of the source sequences. Per participant and task (S is excluded):
  * **Time**: active time = `AnnotationSession.active_seconds()` (gaps <= 30 s, ADR 0013) over the
    task session's events; also wall time first to last event.
  * **Actions** by type from the event log (accept, reject, add, edit, copy, undo, redo,
    hint_accept, hint_dismiss, hint_goto, view, playback ...), as counts.
  * **Quality of the export** against the fragment's GT: the export is rebuilt from the stored
    session with the export code (`export.formats.select_frames` and the session's final boxes, as
    `export.export_session` renders them; exported zips expire after `LAL_EXPORT_TTL_HOURS`), with
    the options of the participant's last finished export job of that session (defaults if none).
    Export boxes in the camera FOV (`filter_to_camera_fov`, as the experiments), GT as
    `load_frame_gt`. **Recall and precision at IoU 0.5, BEV and 3D**: per frame, one-to-one, same
    class, greedy by IoU; export boxes overlapping a KITTI ignore region (Van, Truck, Tram,
    Person_sitting, Misc; IoU >= 0.3) are not false positives. **MOTA and IDS** with
    `evaluation.tracking_metrics.TrackingEvaluator` unchanged (3D match IoU **0.3**, as all
    experiments; review decision 5), on the exported boxes with the session's track ids.
  * **Main measure: the whole fragment** (review decision 4): frames the export does not contain
    count their GT as misses. **Auxiliary** (fixed here, before the study): *frames reached* = 1 +
    the highest session frame with a human decision in the final state (a box accepted, edited,
    drawn or rejected by the participant, an accepted or dismissed hint), 0 without any; and the same
    recall / precision / MOTA / IDS on frames 0 .. reached - 1 only.
  * **Hints** (assisted): every hint of the fragment, classified at the end of the session as
    accepted (covered by a box of source `hint` that is not rejected), dismissed (a dismissed
    record), covered (hidden by another box) or ignored (still visible); plus the hint events.
  * **Deviations**: an assisted task session with another model than the study model (section 2),
    a missing task session, an extra session of a task fragment.
  * **SUS**: from the SUS CSV (`study/docs/sus.csv`, `participant,mode,q1..q10`, answers 1-5;
    template `study/docs/sus_template.csv`), Brooke's score ((odd - 1) + (5 - even)) * 2.5,
    0-100.
  * **Prediction**: the fragment's predicted v2.1 ratio (section 3).

**Outputs**: `tables/user_study.csv` and `tables/user_study.tex` (one row per participant and task,
plus the median per mode), `tables/user_study_ratio.csv` / `.tex` (per participant: active time
assisted / manual next to the predicted v2.1 ratio of the assisted fragment, and the median), and
`figures/user_study/time_ratio.pdf` in the style of `figures/thesis/` (`make_thesis_figures`' style:
vector PDF, DejaVu Sans, Polish labels): measured ratio per participant and its median against the
prediction. No significance tests. Note: each participant's ratio compares two different fragments
(F1 vs F2); the rotation, not the ratio itself, balances that.

### 7. Rehearsal (e2e test) and unit tests
One test runs the whole scenario of one participant on the e2e stack (real API, Celery worker,
PostgreSQL, browser; fake detection and synthetic fragments with a synthetic KITTI-format GT, as CI
has no KITTI data): `setup` on the stack, login as U1, S in both modes, F1 manual and F2 assisted
with a hint accepted and one dismissed, export of each; then `dump` and `analyze` with an example
SUS CSV compute every measure (no empty cell in U1's rows) and `reset U1` leaves U1 without
sessions (`study/tests/test_rehearsal.py`). Unit tests (`study/tests/`): SUS
scoring, the recall / precision matcher, frames reached, the hint classification, the boxes of the
export, the fragment criterion, the assignment table, the fragment folders, and against PostgreSQL
`setup` (idempotent), reset scope, `dump` and `analyze` with the deviation check.

### 8. Freeze: tag `study-v1`
After the full test suite is green: commit and push, **no tag** yet. The tag `study-v1` is set only
after the user's confirmation (UI corrections are collected before it). **After the tag only fixes
of critical bugs are allowed; each one is described in the study protocol
(`study/docs/protocol.md`: date, participant affected, what changed, why).**

### 9. Where the study runs: `study/docker-compose.study.yml`
The Docker deployment (ADR 0019) with an override for the study (review decision 2): the GPU worker
gets the config and the weights of `pointpillars_clean` **mounted read-only** at the registry's
paths (the image clones upstream OpenPCDet, which has no `tools/cfgs/kitti_models_clean/`, and only
`checkpoints/` is mounted by default); every app service gets `LAL_DEFAULT_DETECTOR=pointpillars_clean`
and `LAL_ASSISTED_MODE=true`. Nothing in the main repository's OpenPCDet changes; the registry's
recorded hashes decide whether the mounted files are the right ones (ADR 0040). The images are
rebuilt from the current `main` (the stack running on this machine predates ADR 0040).
A separate compose project keeps the study's database and buckets apart from production:

```sh
git checkout main && git pull                      # the code at the tag study-v1 once it is set
python -m study.setup_user_study fragments --data-dir <study data dir>
export LAL_DATA_DIR=<study data dir> LAL_HTTPS_PORT=<free port> LAL_HTTP_PORT=<free port>
docker compose -p lal-study -f docker-compose.yml -f study/docker-compose.study.yml --profile gpu up -d --build
docker compose -p lal-study -f docker-compose.yml -f study/docker-compose.study.yml run --rm api \
    python -m scripts.create_user moderator --role admin
docker compose -p lal-study -f docker-compose.yml -f study/docker-compose.study.yml run --rm api \
    python -m study.setup_user_study setup          # prints the passwords of U1-U5 once
# after the sessions:
docker compose -p lal-study -f docker-compose.yml -f study/docker-compose.study.yml run --rm -T api \
    python -m study.analyze_user_study dump --out - > <outside the repository>/user_study_dump.json
python -m study.analyze_user_study analyze --dump <outside the repository>/user_study_dump.json
```

The production stack on this machine uses ports 8080 / 8443, so the study needs other ports; its
GPU worker should be stopped while the study runs (one GPU job at a time).

`python scripts/smoke_stack.py --study` checks this deployment end to end: a throw-away stack with the
override (real GPU worker, fragments written from KITTI), `setup_user_study setup` and `dump` in the
API container. On 2026-12-13 (images rebuilt from this branch) it passed: the GPU worker had
`pointpillars_clean` from the mounted files, precomputed S, F1 and F2, and gave 7, 43 and 44 hints,
exactly the expected hints of section 3 (0.35 x 20, 2.15 x 20, 2.00 x 22).

## Review decisions (2026-12-13)
1. Sequence ownership: the administrator registers the three folders once per participant; the cache
   is shared (section 5).
2. Deployment: `study/docker-compose.study.yml` with the clean config and weights mounted read-only, images
   rebuilt from the current `main`, instructions in section 9.
3. The model selector stays; the analysis checks the model of the assisted sessions and marks
   deviations (section 2).
4. Main measure over the whole fragment, unannotated frames are misses; auxiliary: frames reached and
   the quality on them, both defined in section 6 before the study.
5. MOTA / IDS at 3D IoU 0.3 (as the experiments), recall / precision at 0.5.
Also: F1 and F2 shortened to 20-25 frames with 30-40 manual key boxes (S unchanged); 15 min per task
as a safety limit.

## Consequences
* New: three scripts, `study/docs/` (fragments, assignments, SUS template, protocol),
  `study/docker-compose.study.yml`, tables and a figure, one e2e test and unit tests; the application's code
  does not change.
* The study's numbers are tied to `pointpillars_clean`, to the code at `study-v1`, and to cuDNN at
  PyTorch's defaults (`docs/known_issues.md`, ADR 0041).
* The fragments are short (20-22 frames): a finished manual task makes the time ratio meaningful, at
  the price of fewer objects per participant than the first draft (about 100 GT boxes per task).
