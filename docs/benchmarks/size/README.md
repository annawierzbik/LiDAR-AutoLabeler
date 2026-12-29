# Size of the code and number of test cases

State after ADR 0040-0043, commit `fe99def` (2026-12-29). `count_lines.py` writes `sizes.json`.

## Lines

Method (`count_lines.py`): git-tracked files only. "lines" = physical lines; "code" = lines with code,
without blank lines, comment-only lines and Python docstrings (Python via `tokenize`, JavaScript with
// and /* */ comments stripped). Application = the packages below; the SQL migrations in `migrations/`
are not counted (`infra/migrate.py`, which applies them, is). Own JavaScript = `web/static/*.js` and the
inline `<script>` blocks of `web/static/*.html`, without `web/static/vendor/` (three.js, Swagger UI).

| part | files | lines | code |
|---|---|---|---|
| common | 3 | 220 | 150 |
| ingestion | 5 | 389 | 231 |
| detection | 5 | 475 | 311 |
| tracking | 3 | 298 | 206 |
| verification | 8 | 1200 | 819 |
| export | 3 | 291 | 209 |
| pipeline | 4 | 622 | 397 |
| infra | 22 | 3383 | 2295 |
| api | 8 | 1211 | 845 |
| evaluation | 6 | 491 | 370 |
| **application (Python)** | **67** | **8580** | **5833** |
| own JavaScript in `web/static` (client.js + inline scripts of 5 pages) | 6 | 1060 | 940 |
| tests (`tests/**/*.py`) | 116 | 12112 | 8916 |

## Test cases by level

`pytest --collect-only -m <level>` (parametrised cases counted separately). The levels are disjoint: a
test with two markers is counted once, at the level that needs more (one `gpu` + `worker` test is GPU;
one `s3` + `postgres` test is S3).

| level | markers | cases |
|---|---|---|
| unit | default (`not gpu, e2e, postgres, worker, s3, smoke`) | 630 |
| integration | `postgres` or `worker` | 131 |
| S3 | `s3` | 21 |
| end-to-end (browser) | `e2e` | 28 |
| deployment (stack through nginx, `scripts/smoke_stack.py`) | `smoke` | 12 |
| GPU | `gpu` | 10 |
| **total** | | **832** |
