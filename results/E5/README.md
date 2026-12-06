# E5 result files

| file | tag | what it is |
|---|---|---|
| `20261205-162355_timing_clean_666_aea19d.json` | v2.5 | end-to-end timing on the dev split: warm per-frame read / detect / track / export, cold start in 3 subprocesses, peak GPU memory |

The peak allocated GPU memory (8505 MiB) is not yet explained; see the notes in the notebook before
quoting it.
