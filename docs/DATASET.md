# Dataset: real phone recordings (Group 21, 6–7 Dec 2026)

## Contents
There are four recorded experiments in a tape-surveyed hostel room, plus the camera calibration and the room survey.

**Representative run** (submitted as `CAS_dataset_E3_loop.zip`): **`E3_loop`**. It covers E2 (marker loss) and E3 (closed loop).

The videos are not in git: `data/raw/*/` is ignored, and the E3 video alone is 133 MB.

| Run folder | Experiment | Duration | Frames | Notes |
|---|---|---|---|---|
| `data/raw/E1_L2` | E1 simple path (L-shape, markers 0→4) | 29 s | 870 | offset 9.9 s (automatic, confirmed by the rotation scan) |
| `data/raw/E3_loop` | E2 marker loss + E3 closed loop (0→6, 19.4 s with no marker, back to 0) | 69 s | 2070 | offset 6.02 s (rotation scan; the automatic 10.12 s was wrong) |
| `data/raw/E4_repeat` | E4 repeat run (starts at marker 3; relocalized in the E3 map) | 41 s | 1231 | offset 12.0 s (file-name rule; scan agrees within 0.2 s) |
| `data/raw/E5_hard` | E5 difficult: the loop at about twice walking speed | 26 s | 777 | offset 6.0 s (file-name rule; the scan is flat under fast motion) |
| `data/raw/E1_L` | rejected first L-walk (filmed 0.5 m from the wall, markers in 45% of frames) | – | – | kept for reference only |

The original phone files are in `recording/` (stock-camera MP4 plus a Sensor Logger ZIP per walk) and `recording/chess/` (calibration videos).

## Files in each run folder
| File | Content |
|---|---|
| `video.mp4` | 1920×1080, 29.96 fps, landscape, stabilisation off (Android CPH2717 stock camera) |
| `timestamps.csv` | `frame_idx, t_ns`: per-frame presentation time on the IMU clock (video start + offset) |
| `imu.csv` | `time_ns, gx, gy, gz, ax, ay, az`: gyroscope in rad/s and total acceleration in m/s² (Sensor Logger, ≈79 Hz) |
| `meta.yaml` | source, notes, phone orientation (`cam_imu: landscape_left`), video size and fps, `video_offset_s` and how it was obtained, IMU rate |
| `marker_gt.yaml` | the room survey (a copy of `data/marker_gt_room.yaml`) |

## Calibration and survey
- `data/calibration/intrinsics.yaml`: K, 5-coefficient distortion, RMS 0.75 px. Fitted from 245 views of an 8×5-corner board with 28 mm squares.
- `data/marker_gt_room.yaml`: the marker centres and facing directions.
  - World frame: X into the room, Y along the marker-0 wall, Z up.
  - The marker black square measures 0.144 m.
  - M3/M4 are excluded from scoring (survey reading error, documented in `docs/SYSTEM_DESIGN.md` §12.1).

## Reproduce
```bash
python scripts/run_pipeline.py --run data/raw/E3_loop --out results/E3_loop_gt
python scripts/run_pipeline.py --run data/raw/E4_repeat --map results/E3_loop_gt/landmark_map.yaml --out results/E4_reloc_gt
python scripts/run_pipeline.py --run data/raw/E1_L2 --out results/E1_L2_gt
python scripts/run_pipeline.py --run data/raw/E5_hard --out results/E5_hard
python scripts/evaluate_real.py
```
