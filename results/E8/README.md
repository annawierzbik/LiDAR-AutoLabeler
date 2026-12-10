# E8 stage 1: offline track smoothing (dev only)

ADR 0036. Code `0ca03e8` (not dirty; protocol and selection rule committed before the run), CPU only,
`python -m experiments.run_e8_smoothing --config experiments/configs/E8_smoothing.yaml`.
Result `20261209-194121_e8_smoothing_stage1_65ff48.json`. Nothing on the test split.

**E8 is closed after stage 1** (ADR 0036, decision of 2026-12-10): stage 2 (effort model v2.2) is not
run, because fixes are only 703 to 776 of 4049 to 4178 operations (configuration a), so re-smoothing
between corrected boxes has little potential.

Variants: `none` (tracker output), `rts` (RTS smoother on x, y, z, heading with the tracker's
constant-velocity Kalman model), `median_size` (constant per-track box size = median of the matched
detections), `rts_median_size` (both). Variant `none` reproduces the E3 grid runs exactly (checked by the
script for a and c).

## KITTI dev (11 sequences, clean_666): MOTA [%], IDS, effort v2.1 ratio at tau_fix -0.1 / default / +0.1

Parts of v2.1 at the default tau_fix: fix = boxes below tau_fix, keys = key boxes, del = false tracks,
rej = rejected tracks.

| config | variant | MOTA | IDS | v2.1 -0.1 | v2.1 default | v2.1 +0.1 | fix | keys | del | rej |
|---|---|---|---|---|---|---|---|---|---|---|
| a | none | 50.77 | 43 | 0.5419 | 0.7028 | 0.9776 | 776 | 3177 | 133 | 77 |
| a | rts | 51.20 | 44 | 0.5451 | 0.6915 | 0.9631 | 715 | 3161 | 141 | 80 |
| a | median_size | 50.79 | 43 | 0.5397 | 0.6895 | 0.9615 | 714 | 3158 | 134 | 75 |
| a | rts_median_size | 51.21 | 44 | 0.5427 | 0.6811 | 0.9438 | 703 | 3114 | 140 | 75 |
| c | none | 51.52 | 78 | 0.5463 | 0.7285 | 1.0053 | 872 | 3092 | 239 | 100 |
| c | rts | 52.18 | 77 | 0.5514 | 0.7226 | 0.9924 | 798 | 3119 | 239 | 110 |
| c | median_size | 51.60 | 78 | 0.5404 | 0.7108 | 0.9908 | 824 | 3037 | 239 | 98 |
| c | rts_median_size | 52.16 | 77 | 0.5461 | 0.7066 | 0.9738 | 765 | 3063 | 237 | 106 |

## Selection rule (ADR 0036): no variant qualifies, nothing is proposed for the test
Threshold for (1): 0.98 x 0.7028 = 0.6887.
* `rts_median_size`: (1) yes, 0.6811; (2) **no**, at tau_fix -0.1 0.5427 > 0.5419; (3) yes.
* `median_size`: (1) **no**, 0.6895 > 0.6887; (2) yes; (3) yes.
* `rts`: (1) **no**, 0.6915; (2) **no**, at -0.1 0.5451 > 0.5419; (3) yes.

## nuScenes mini (descriptive; front wedge, keyframes; effort not comparable with KITTI, ADR 0035)
Effort v2.1 ratio at the default tau_fix, all classes (MOTA [%]):

| model | config | none | rts | median_size | rts_median_size |
|---|---|---|---|---|---|
| clean_666 | a | 1.0135 (6.93) | 1.0146 (7.21) | 1.0108 (7.07) | 1.0140 (7.29) |
| clean_666 | c | 1.0259 (5.42) | 1.0318 (5.60) | 1.0259 (5.53) | 1.0318 (5.81) |
| SECOND | a | 0.9843 (12.17) | 0.9887 (12.49) | 0.9838 (12.17) | 0.9908 (12.49) |
| SECOND | c | 1.0005 (12.71) | 1.0049 (12.53) | 1.0011 (12.71) | 1.0032 (12.46) |

Car only, tau_fix +-0.1 and the parts per variant: in the result file.
