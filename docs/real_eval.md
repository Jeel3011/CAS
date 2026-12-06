# Real-data evaluation (phone recordings, 2026-12-06)

Ground truth: tape survey `data/marker_gt_room.yaml` (marker size 14.4 cm). Camera reference = pose implied by a surveyed check marker (M1, M2, M5, M6) seen within 3 m. M0 is the anchor; M3/M4 are excluded from scoring (survey error).

## Runs

| Exp | Run | What | Duration | Detection rate | Longest gap | Check frames |
|---|---|---|---|---|---|---|
| E1 | `E1_L2` | Simple path (L-shape), markers 0→4 | 29.0 s | 87% | 2.4 s | 296 |
| E2+E3 | `E3_loop` | Marker loss (20 s) + closed loop 0→6→0 | 69.1 s | 64% | 19.4 s | 649 |
| E4 | `E4_repeat` | Repeat run, relocalized against the E3 map | 41.0 s | 66% | 12.4 s | 114 |
| E5 | `E5_hard` | Difficult: fast walk (≈2× speed, motion blur) | 25.9 s | 44% | 8.5 s | 80 |

## Trajectory error at check frames (position RMSE / median heading error)

| Exp | VIO-only | EKF-SLAM | Pose graph |
|---|---|---|---|
| E1 | 2.25 m / 6.3° | 0.37 m / 3.6° | 0.35 m / 3.1° |
| E2+E3 | 10.94 m / 7.0° | 0.84 m / 4.3° | 1.57 m / 6.5° |
| E4 | 5.05 m / 21.7° | 2.23 m / 5.9° | 2.25 m / 3.4° |
| E5 | 6.34 m / 9.7° | 3.53 m / 31.3° | 1.24 m / 22.7° |

## Drift and marker loss

Error at the first surveyed-marker frame after the longest marker-free segment (EKF value is before its marker update / relocalization). Loop update = EKF marker residual before → after the loop-closure update (after any relocalization reset).

| Exp | Marker-free segment | VIO at re-acq. | EKF at re-acq. | Pose graph at re-acq. | Loop update (EKF) | VIO endpoint drift | VIO drift rate |
|---|---|---|---|---|---|---|---|
| E1 | 11.5–13.9 s | 0.68 m | 0.63 m | 0.48 m | – | 5.67 m | 11.7 m/min |
| E2+E3 | 47.0–66.4 s | 19.05 m | 8.50 m | 0.16 m | 0.064 → 0.009 m | 16.07 m | 14.0 m/min |
| E4 | 23.2–35.6 s | 7.73 m | 10.36 m | 1.58 m | – | 5.15 m | 7.5 m/min |
| E5 | 15.3–23.8 s | 6.69 m | 10.82 m | 1.11 m | 0.059 → 0.009 m | 12.43 m | 28.8 m/min |

## Marker map vs. survey (check markers)

| Exp | EKF pos RMSE | EKF rot RMSE | Pose-graph pos RMSE | Pose-graph rot RMSE | Markers |
|---|---|---|---|---|---|
| E1 | 0.27 m | 3.7° | 0.30 m | 3.6° | M1, M2 |
| E2+E3 | 0.85 m | 6.9° | 1.69 m | 7.8° | M1, M2, M5, M6 |
| E5 | 5.16 m | 44.4° | 1.62 m | 17.6° | M1, M2, M5, M6 |

## Robustness and runtime

| Exp | EKF resets / min | Marker updates accepted | Front-end fps | EKF fps | Pose-graph runtime |
|---|---|---|---|---|---|
| E1 | 0.0 | 99% | 74 | 941 | 4.6 s |
| E2+E3 | 30.4 | 81% | 75 | 787 | 15.1 s |
| E4 | 23.4 | 82% | 78 | 933 | 4.5 s |
| E5 | 55.6 | 39% | 57 | 479 | 4.4 s |

## Relocalization (E4)

- Map loaded from `results/E3_loop_gt/landmark_map.yaml` (built in the E3 run). First marker fix at t = 0.00 s.
- EKF position vs. the pose implied by the loaded map (all marker frames, n = 661): median 0.076 m; first 3 s: 0.147 m.
- The error vs. the *survey* (table above) includes the E3 map's own error, because the run is expressed in that map.
- Same video without the stored map (bootstrap frame, 150 mm assumed size): start–end inconsistency 15.2 m.
