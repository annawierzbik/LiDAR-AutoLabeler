# E3 result files

Tag `experiments-v2.5`, dev split, clean_666, FOV camera, default tracker. One JSON per score
threshold (0.1 ... 0.9) and one for the sensitivity of the effort model to tau_match / tau_fix. The
sweep CSV is not committed. Protocol: ADR 0031.

These files use the **effort model v1**, in which a missed track costs one operation whatever its
length. Under that model the minimum-effort rule picked threshold 0.9 (MOTA 24.40); this is an
artefact of the model, not a recommended operating point. A recomputation with the later effort
model is in separate files.
