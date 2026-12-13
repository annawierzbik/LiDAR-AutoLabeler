# User study protocol (ADR 0042)

The moderator's script and the log of the study. Design, fragments, measures and the freeze rule are in
`docs/adr/0042-user-study.md`; this file is what is done and what happened.

## Files
| file | what |
|---|---|
| `fragments.json` | the fragments S, F1, F2 (source sequence, frames, selection values); written by `scripts/select_study_fragments.py` |
| `assignments.csv` | participant, task, mode, fragment, model (the rotation of ADR 0042, section 1) |
| `sus_template.csv` | empty SUS answers; copy to `sus.csv` and type the answers in (1-5 per item) |
| `protocol.md` | this file: script, checklist, log of sessions, deviations and post-tag fixes |

## Before the study (once)
1. The code at the tag `study-v1` (set only after the user's confirmation; ADR 0042, section 8).
2. Fragment folders: `python -m scripts.setup_user_study fragments --data-dir <study data dir>`.
3. The study stack (ADR 0042, section 9): `docker compose -p lal-study -f docker-compose.yml -f docker-compose.study.yml --profile gpu up -d --build`
   with `LAL_DATA_DIR` = the study data dir and free ports (production uses 8080 / 8443); production's GPU
   worker stopped.
4. A moderator account (`scripts.create_user moderator --role admin`), then
   `python -m scripts.setup_user_study setup` in the API container: write the printed passwords of U1-U5 on
   the participants' cards (they are not stored anywhere else).
5. Check as U1 in a private window: the home page lists S (szkolenie), F1, F2; the model preselected is
   "PointPillars (KITTI, clean training split)"; S opens at once in assisted mode (no "waiting for a GPU
   worker"), hints are shown. Then `python -m scripts.setup_user_study reset U1`.

## One session (about 45 min)
Fresh browser profile (private window) per participant. The moderator does not help with the task
itself; questions about the keys are answered from the "Keyboard and mouse" panel of the annotation page.

| step | time | what |
|---|---|---|
| 1 | 2 min | Welcome, consent, what is measured (time and actions are logged; no personal data in the log). |
| 2 | 10 min | Training on **S** in both modes: frame navigation, add / edit / copy boxes, interpolation, accept / reject (box and track), undo, hints (G, A, R, H), export. |
| 3 | <= 15 min | **Task 1** (mode and fragment from `assignments.csv`): "Label every car, pedestrian and cyclist in this fragment as you would for a training set; tell me when you are done." Start the stopwatch at the first key press; stop at "done" or at 15 min. |
| 4 | 1 min | Export (LiDAR format, default options) of task 1. |
| 5 | 2 min | SUS for the mode of task 1. |
| 6 | <= 15 min | **Task 2**, as task 1. |
| 7 | 1 min | Export of task 2. |
| 8 | 2 min | SUS for the mode of task 2; short free comments (noted below). |

15 min is a safety limit, not the expected end: the fragments (30-40 manual key boxes) are meant to be
finished. A stop at 15 min is noted in the log.

## SUS
Ten items, answers 1 (strongly disagree) to 5 (strongly agree); score ((odd - 1) + (5 - even)) * 2.5,
0-100 (Brooke 1996). Items of the original:
1. I think that I would like to use this system frequently.
2. I found the system unnecessarily complex.
3. I thought the system was easy to use.
4. I think that I would need the support of a technical person to be able to use this system.
5. I found the various functions in this system were well integrated.
6. I thought there was too much inconsistency in this system.
7. I would imagine that most people would learn to use this system very quickly.
8. I found the system very cumbersome to use.
9. I felt very confident using the system.
10. I needed to learn a lot of things before I could get going with this system.

The version given to the participants (language, translation used) is recorded here before the first
session: _to be filled in_.

## After the sessions
1. `docker compose -p lal-study -f docker-compose.yml -f docker-compose.study.yml run --rm -T api python -m scripts.analyze_user_study dump --out - > <outside the repository>/user_study_dump.json`
2. `docs/user_study/sus.csv` from `sus_template.csv` with the answers.
3. `python -m scripts.analyze_user_study analyze --dump <outside the repository>/user_study_dump.json`
   writes `tables/user_study.*`, `tables/user_study_ratio.*`, `figures/user_study/time_ratio.pdf`.
4. A session that has to be repeated (e.g. a crash before task 1): `python -m scripts.setup_user_study reset Uk`,
   noted in the log below.

## Log of the sessions
| participant | date | task 1 end (done / 15 min) | task 2 end (done / 15 min) | notes |
|---|---|---|---|---|
| U1 | | | | |
| U2 | | | | |
| U3 | | | | |
| U4 | | | | |
| U5 | | | | |

## Deviations from the protocol
(Wrong mode or model, a reset, an interruption, help given ... The analysis also marks deviations it
can see in the data: column `deviation` of `tables/user_study.csv`.)

| date | participant | what happened | consequence |
|---|---|---|---|

## Fixes after the tag `study-v1`
After the tag only fixes of critical bugs are allowed (ADR 0042, section 8). Each one is described here.

| date | participants affected | what changed (commit) | why |
|---|---|---|---|
