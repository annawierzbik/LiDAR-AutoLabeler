# E2 result files

Tag `experiments-v2.5`, dev split, clean_666, FOV camera. One JSON per tracker setting (one parameter
changed from the default at a time); the grid CSV is not committed. Protocol: ADR 0031; tracker
options: ADR 0030. The `effort` values in these files use the effort model v1 (ADR 0031); a
recomputation with the later effort model is in separate files.

## Recomputation with the effort models v1, v2 and v2.1 (`experiments-v2.8`)

Files `20261206-1230*` ... `20261206-1244*` (grid id `20261206-123053_e2_grid_5b349c`): the same 13
tracker settings on dev at threshold 0.5, each with `pooled_effort` (v1, ADR 0031),
`pooled_effort_v2` (ADR 0032) and `pooled_effort_v21` (ADR 0034). Tracking numbers are identical
to the v2.5 files. Default: MOTA 51.52, IDS 78, effort v1 0.4037, v2 0.8577, v2.1 0.7285.
