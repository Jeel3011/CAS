# Demo guide — next 48 hours

The software side is done and tested on synthetic data with exact ground truth (`python -m pytest tests/` → 15 passing). What remains is **real data**, then rehearsal. If the real recordings go badly, the synthetic suite is still a complete, quantitative demo.

## Day 1 — record real data (≈ 3 h with three people)

### Morning: room + calibration (Kanu)
1. Print the markers: `python scripts/generate_aruco_markers.py --count 8 --size-mm 150 --out data/markers.pdf`. Print at **100%** and check that the black square measures 150 mm. If it doesn't, pass the measured size with `--marker-size-mm` later.
2. Stick 6–8 markers on the walls at 1.2–1.7 m height. Leave **one wall without markers** (this is the marker-loss experiment). Put marker **0** where you will start.
3. Measure each marker centre from a room corner and write `marker_gt.yaml` (convention in [ANDROID_RECORDING.md §7](ANDROID_RECORDING.md)). Take a photo of the room for the report.
4. **Camera calibration:** lock the camera app to the resolution and orientation you will use for every walk (landscape, 1920×1080, 30 fps). Film the 9×6 chessboard for 30 s from many angles, then run:
   `python scripts/calibrate_camera.py --video chess.mp4 --frames data/calibration/frames --every 10 --pattern 9x6 --square-mm 25 --out data/calibration/intrinsics.yaml`.
   The RMS should be **< 1 px**. Print the board at 100% and measure the square size.

### Afternoon: recordings (Jeel walks, Meet runs the laptop)
Use the same phone orientation as the calibration. Each run follows this protocol: face a marker → stand still 2 s → 2–3 sharp twists → still 1 s → walk → finish facing a marker → still 1 s.

| Run | Path | Purpose |
|---|---|---|
| `run_01_simple` | straight/L along the marker walls | E1 simple |
| `run_02_loop` | full loop round the room, back to marker 0 | E2 marker loss (blank wall) + E3 closed loop |
| `run_03_repeat` | start somewhere else, walk part of the loop | E4 relocalization against run_02's map |
| `run_04_hard` | fast walk / lights dimmed / oblique views | E5 difficult |

After each run, import and check it **immediately**, so a bad run can be redone while the room is still set up:
```bash
python -m src.acquisition.normalize_sensor_logger --in <export.zip> --video <VID.mp4> --out data/raw/run_02_loop
cp marker_gt.yaml data/raw/run_02_loop/
python -m src.acquisition.dataset --inspect data/raw/run_02_loop     # overlap ≈ 100 %, IMU ≈ 100 Hz
python scripts/run_pipeline.py --run data/raw/run_02_loop
```
Check the printed `video_offset_s` (the correlation r should be > 0.5), `Cam–IMU: estimated ... reliable`, the detection rate, and `results/run_02_loop/trajectory_comparison.png`.

Then run the relocalization and full experiment table:
```bash
python scripts/run_pipeline.py --run data/raw/run_03_repeat --map results/run_02_loop/landmark_map.yaml
python scripts/run_experiments.py --real data/raw/run_01_simple --real data/raw/run_02_loop --real data/raw/run_04_hard
```

### If something goes wrong
| Symptom | Fix |
|---|---|
| `auto-calibration unreliable` | Pass `--cam-imu landscape_left` (or `_right` / `portrait`); try each and keep the one with the smallest start→end gap on the loop |
| Offset correlation r < 0.3 | Redo the twists, or set `--offset-s` by hand (compare the twist frame in the video with the gyro spike in the app's Dataset page) |
| Markers rarely detected | Walk closer (< 3 m), slower turns, more light; check the marker size |
| Trajectory explodes after a long gap | Expected for VIO without markers; show it as the VIO-only baseline. For the main result, add markers to that wall |
| Video not opening | Re-export as H.264 MP4 (HEVC on some phones) |

## Day 2 — results, report, rehearsal
1. Put `results/experiments.md` (synthetic + real) into the report. Use these figures: `trajectory_comparison.png`, `error_vs_time.png`, `ekf_uncertainty.png`.
2. Rehearse the live demo below twice and time it.

## Live demo script (≈ 8 min)
1. **Problem and architecture (1 min):** README diagram; the phone records, the laptop estimates.
2. **Live acquisition (1 min):** `python scripts/live_capture.py --source 0` (or the app's Capture tab). Hold a printed marker up to the camera: the ID, pose axes and distance appear. With `--map results/run_02_loop/landmark_map.yaml` it prints the camera position in the room map, which is relocalization live.
3. **App walkthrough (`streamlit run app/streamlit_app.py`, 4 min):**
   - *Dataset:* sensor status (IMU rate, overlap, stationary start), IMU plots, frames.
   - *Process:* run `run_02_loop` (≈ 10–60 s) with the progress bar.
   - *Results → Trajectory & map:* four methods vs the surveyed markers.
   - *Replay:* scrub through the walk; detected markers sit left and the growing trajectory right.
   - *Metrics / Diagnostics:* loop-closure event, calibration (time offset, R_BC), uncertainty plot.
4. **Synthetic ground-truth experiment (1 min):** *Experiments* page. Show how the ATE drops through ArUco-only → VIO → EKF-SLAM → pose graph.
5. **Limitations (1 min):** see below.

## Questions to expect — short answers
- **Why do markers help if VIO already works?** VIO drift is unbounded: position σ grows without markers (`ekf_uncertainty.png`). A marker measures the pose directly, which makes position and yaw observable, so σ collapses when one is seen. Re-seeing an old marker is a loop closure.
- **Filter vs smoother?** The EKF fixes only the *current* state at a loop closure. The pose graph re-optimises all past poses, so the whole loop is straightened (closed-loop ATE 0.15 → 0.07 m).
- **How is metric scale observed?** Monocular VO only gives the direction of motion. Scale comes from the accelerometer (VIO) and from the known marker size.
- **Why not the 5-point essential matrix for VO?** On wall-dominated views, sideways translation and yaw rotation are nearly indistinguishable (bas-relief ambiguity). We measured a 7° median and 85° worst-case direction error. With the gyro rotation fixed, the 2-point solution has a 0.1° median error.
- **Time sync?** It runs at two levels: a coarse cross-correlation of image motion with gyro speed, then fine matching of keyframe rotation angles (≈ 10 ms on synthetic data).
- **Camera–IMU extrinsic?** The rotation is estimated from data (Kabsch on rotation vectors) and snapped to the phone's axis permutation. The lever arm (~5 cm) is neglected, which adds a small error during fast rotations.
- **What did you implement vs reuse?** See the README table: OpenCV for detection, PnP and KLT; SciPy for the solver. The estimator, the measurement models, the pose-graph design, calibration, sync, evaluation and the UI are ours.

## Known limitations (say them before they're asked)
- The VO is loosely coupled (2-view direction constraints), so velocity drifts in long marker-free stretches. Multi-view (MSCKF-style) constraints would fix that.
- With a single anchor the loop correction is spread along the whole loop. More surveyed markers bound the error (A1: 0.022 m).
- Motion blur corrupts marker corners. In E5 the filter is no better than VIO, and the robust pose graph recovers most of the gap.
- Wall markers are assumed vertical. Rolling shutter is not modelled.
